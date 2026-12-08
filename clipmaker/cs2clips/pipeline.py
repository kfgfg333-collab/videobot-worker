from __future__ import annotations

import datetime as dt
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import audio as audio_mod
from . import chat as chat_mod
from . import director
from . import facecam
from . import pace as pace_mod
from . import spec as spec_mod
from . import llm as llm_mod
from . import music as music_mod
from . import speakers as speakers_mod
from . import subtitles
from . import tts as tts_mod
from .bounds import choose_bounds
from .config import Config
from .detect import Candidate, find_candidates, heat_profile
from .ingest import StreamInfo, download_audio, download_section, timecode_url
from .llm import ClipPlan, plan_clips
from .render import layout, render
from .state import State
from .transcribe import (
    Segment,
    detect_language,
    transcribe_song,
    load_model,
    Word,
    ngrams,
    promo_score,
    speech_quality,
    transcribe_window,
    unload_model,
    usable_speech,
)
from .util import (
    cleanup_dir,
    hhmmss,
    log,
    media_duration,
    probe,
    slug,
    warn,
    write_json,
)

# Небольшой запас при скачивании фрагмента: рез по ключевому кадру может уйти
# на доли секунды. В рендере этот запас срезается, и время 0 клипа = cand.start.
MARGIN = 10 / 30  # целое число кадров: иначе склейки уезжают на кадр
_MUSIC_LOCK = threading.Lock()
VOICE_DELAY = 0.25


def _work_dir(cfg: Config, stream: StreamInfo) -> Path:
    # На сервере одно видео могут прислать двое одновременно — у каждого запуска своя папка
    uniq = f"_{os.getpid()}" if os.environ.get("CS2CLIPS_UNIQUE") else ""
    path = cfg.work / f"{stream.slug}{uniq}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _transcribe_candidates(
    cfg: Config,
    stream: StreamInfo,
    audio_path: Path,
    candidates: list[Candidate],
    work: Path,
    range_start: float = 0.0,
    range_end: float | None = None,
) -> tuple[dict[int, list[Segment]], dict[int, tuple[Path, float]]]:
    transcripts: dict[int, list[Segment]] = {}
    wav_paths: dict[int, tuple[Path, float]] = {}
    upper = stream.duration if range_end is None else min(stream.duration, range_end)
    if cfg.language == "auto":
        cfg.language = _guess_language(cfg, audio_path, candidates, range_start, work)
    for num, cand in enumerate(candidates, 1):
        log(f"этап: слушаю речь, место {num} из {len(candidates)}")
        lo = max(range_start, cand.peak - cfg.context_before)
        hi = min(upper, cand.peak + cfg.context_after)
        wav = work / f"cand_{cand.index:02d}.wav"
        try:
            audio_mod.cut_wav(audio_path, lo - range_start, hi - range_start, wav)
            segments = transcribe_window(cfg, wav, offset=lo)
            wav_paths[cand.index] = (wav, lo)
        except Exception as exc:
            warn(
                f"фрагмент {cand.index}: распознавание не удалось ({type(exc).__name__}: {exc})"
            )
            segments = []
            try:
                wav.unlink()
            except OSError:
                pass
        transcripts[cand.index] = segments
    return transcripts, wav_paths


def _guess_language(cfg: Config, audio_path: Path, candidates: list[Candidate], base: float, work: Path) -> str:
    """Язык видео — по трём местам, большинством: по одному шумному месту Whisper ошибается."""
    votes: dict[str, float] = {}
    for cand in candidates[:: max(1, len(candidates) // 3)][:3]:
        wav = work / "lang.wav"
        try:
            audio_mod.cut_wav(audio_path, cand.peak - base - 10, cand.peak - base + 25, wav)
            lang, prob = detect_language(cfg, wav)
            votes[lang] = votes.get(lang, 0.0) + prob
        except Exception as exc:  # noqa: BLE001
            warn(f"язык не определился: {type(exc).__name__}")
        finally:
            wav.unlink(missing_ok=True)
    lang = max(votes, key=votes.get) if votes else "ru"
    log(f"язык видео: {lang}")
    return lang


def _transcribe_all(cfg: Config, audio_path: Path, speech, span: float, base: float, peaks: list[Candidate],
                    work: Path) -> list[Segment]:
    """Распознаёт всё видео кусками около трёх минут, резы — в самых тихих местах. Куски без речи пропускаем."""
    if cfg.language == "auto":
        cfg.language = _guess_language(cfg, audio_path, peaks, base, work)
    cuts, t = [0.0], 0.0
    while span - t > 200:
        lo, hi = int(t + 150), int(t + 190)
        t = float(lo + int(speech[lo:hi].argmin())) if hi <= len(speech) else t + 175
        cuts.append(t)
    cuts.append(span)
    parts = [(a, b) for a, b in zip(cuts, cuts[1:])
             if float((speech[int(a):int(b)] > 0.5).mean() if int(b) > int(a) else 0) >= 0.05]
    done = [0]

    def one(part: tuple[float, float]) -> list[Segment]:
        a, b = part
        wav = work / f"all_{int(a):05d}.wav"
        try:
            audio_mod.cut_wav(audio_path, a, b, wav)
            return transcribe_window(cfg, wav, offset=base + a)
        except Exception as exc:  # noqa: BLE001
            warn(f"кусок {a:.0f}–{b:.0f}: распознавание не удалось ({type(exc).__name__}: {exc})")
            return []
        finally:
            wav.unlink(missing_ok=True)
            done[0] += 1
            log(f"этап: слушаю речь, {done[0] * 100 // len(parts)}%")

    load_model(cfg)
    # Видеокарта ждёт процессор: два куска сразу загружают её плотнее
    with ThreadPoolExecutor(max(1, int(os.environ.get("CS2CLIPS_WHISPER_WORKERS", "1")))) as ex:
        out = [s for segs in ex.map(one, parts) for s in segs]
    out.sort(key=lambda s: s.start)
    log(f"распознано всё видео: {len(out)} фраз")
    return out


def _merge_moments(cfg: Config, found, peaks: list[Candidate], features, duration: float) -> list[Candidate]:
    """Моменты по смыслу — главные, громкие места — в добавку."""
    limit = max(10, cfg.count_per_stream * 3)
    out: list[Candidate] = []
    for a, b, strength, why in [m for m in found if m[2] >= 5][: limit]:
        top = features.peak_times(a, b)
        near = [p for p in peaks if a - 20 <= p.peak <= b + 20]
        out.append(Candidate(start=a, end=min(b, a + cfg.max_len), peak=top[0] if top else (a + b) / 2, score=strength / 10,
                             audio_score=max([p.audio_score for p in near], default=0.2),
                             chat_score=max([p.chat_score for p in near], default=0.0),
                             heat=max([p.heat for p in near], default=0.0), by_text=True, why=why))
    room = max(4, limit - len(out))
    for p in sorted(peaks, key=lambda c: -c.score):
        if room <= 0:
            break
        if all(not (c.start - 15 <= p.peak <= c.end + 15) for c in out):
            out.append(p)
            room -= 1
    out.sort(key=lambda c: c.start)
    return out


def _norm_words(text: str) -> list[str]:
    """Слова для нечёткого сравнения: без регистра и знаков, «ё» как «е», окончания отрезаны (первые 5 букв)."""
    return [w[:5] for w in re.findall(r"[a-zа-я0-9]+", text.lower().replace("ё", "е")) if len(w) > 1]


def find_quote(cfg: Config, full: list[Segment], quote: str) -> tuple[float, float] | None:
    """Где в видео сказано то, что клиент помнит примерно: (начало, конец) фразы или None."""
    import difflib

    filler = {"где", "когда", "типа", "вроде", "говор", "сказа", "сказ", "говит", "момен", "кусок", "место", "что-т",
              "что", "то", "там", "тот", "этот", "про", "как", "приме", "помню", "помни", "кажет", "он", "она", "они",
              "ну", "вот", "был", "была", "было", "где-т", "фразу", "фраза", "слова"}
    q = [w for w in _norm_words(quote) if w not in filler] or _norm_words(quote)
    if not q:
        return None
    words = [(w.start, w.end, n) for s in full for w in (s.words or []) for n in _norm_words(w.text)[:1]]
    if not words:
        return None
    qset, n = set(q), len(q)
    win = max(4, int(n * 1.6) + 2)
    scored: list[tuple[float, int]] = []
    for i in range(0, max(1, len(words) - win + 1)):
        chunk = [w[2] for w in words[i:i + win]]
        hit = len(qset & set(chunk)) / len(qset)
        if hit < 0.34:
            continue
        order = difflib.SequenceMatcher(None, q, chunk).ratio()
        scored.append((hit * 0.7 + order * 0.3, i))
    if not scored:
        return None
    scored.sort(reverse=True)
    top: list[tuple[float, int]] = []
    for sc, i in scored:
        if all(abs(i - j) > win for _, j in top):
            top.append((sc, i))
        if len(top) >= 5:
            break
    best = top[0][1]
    if len(top) > 1 and llm_mod.available(cfg):
        # Клиент пересказывает своими словами: из нескольких похожих мест выбирает модель по смыслу
        def ctx(i: int) -> str:
            a, b = words[i][0] - 8, words[min(len(words) - 1, i + win)][1] + 8
            return " ".join(s.text.strip() for s in full if s.end >= a and s.start <= b)[:500]
        variants = "\n".join(f"{k + 1}. {ctx(i)}" for k, (_, i) in enumerate(top))
        data = llm_mod._ask(cfg, f"Клиент помнит из видео фразу (примерно, не дословно): «{quote}».\n"
                                 f"Какой отрывок — это тот самый момент?\n{variants}\nОтветь JSON {{\"n\": номер}}.",
                            schema={"type": "object", "required": ["n"], "properties": {"n": {"type": "integer"}}},
                            temperature=0.0, num_predict=20)
        try:
            k = int((data or {}).get("n")) - 1
            if 0 <= k < len(top):
                best = top[k][1]
        except (TypeError, ValueError):
            pass
    elif top[0][0] < 0.5:
        return None
    hits = [w for w in words[best:best + win] if w[2] in qset] or words[best:best + win]
    return hits[0][0], hits[-1][1]


def _client_candidates(cfg: Config, full: list[Segment] | None, features, base: float, span: float) -> list[Candidate]:
    """Моменты, которые назвал клиент, — обязательные кандидаты."""
    out: list[Candidate] = []
    for m in cfg.moments or ():
        if "at" in m:
            t = float(m["at"])
            if not (base <= t <= base + span):
                warn(f"таймкод {hhmmss(t)} за пределами видео — пропускаю")
                continue
            out.append(Candidate(start=max(base, t - 20), end=min(base + span, t + 25), peak=t, score=10.0,
                                 audio_score=0.5, chat_score=0.0, why="момент, который назвал клиент", forced=True))
        elif m.get("quote"):
            if not full:
                warn("фразу клиента искать не в чем: нет полной расшифровки")
                continue
            got = find_quote(cfg, full, m["quote"])
            if got is None:
                warn(f"фраза «{m['quote'][:60]}» в видео не найдена")
                continue
            a, b = got
            log(f"фраза клиента найдена на {hhmmss(a)}")
            out.append(Candidate(start=max(base, a - 4), end=b + 4, peak=(a + b) / 2, score=10.0, audio_score=0.5,
                                 chat_score=0.0, by_text=True, why="фраза, которую назвал клиент", forced=True))
    return out


def _slice_transcripts(cfg: Config, full: list[Segment], candidates: list[Candidate], audio_path: Path, base: float, upper: float, work: Path):
    import copy

    transcripts: dict[int, list[Segment]] = {}
    wavs: dict[int, tuple[Path, float]] = {}
    for cand in candidates:
        lo = max(base, min(cand.start, cand.peak) - cfg.context_before)
        hi = min(upper, max(cand.end, cand.peak) + cfg.context_after * 0.6)
        segs = [copy.deepcopy(s) for s in full if s.start >= lo and s.end <= hi]
        transcripts[cand.index] = segs
        if not segs:
            continue
        wav = work / f"cand_{cand.index:02d}.wav"
        try:
            audio_mod.cut_wav(audio_path, lo - base, hi - base, wav)
            wavs[cand.index] = (wav, lo)
        except Exception as exc:  # noqa: BLE001
            warn(f"фрагмент {cand.index}: звук не вырезался ({type(exc).__name__})")
    return transcripts, wavs


def _alternate_framing(recipes: list[dict]) -> None:
    """«Пару клипов так, пару иначе»: при framing_alt клипы по очереди получают первую и вторую раскладку."""
    for i, r in enumerate(recipes):
        style = r.get("style") or {}
        alt = style.get("framing_alt")
        if alt:
            r["style"] = {**style, "framing": alt if i % 2 else style.get("framing", "auto")}


def visual_recipes(cfg: Config, stream: StreamInfo, features, heat, base: float, span: float, audio_path: Path, work: Path,
                   style: dict | None) -> list[dict]:
    """Музыка, танец, спорт, игра без слов: берём места, где громче и интереснее зрителям. Паузы не режем, музыку не подмешиваем."""
    import numpy as np

    log("этап: ищу яркие места без слов")
    length = min(24.0, span * 0.8) if cfg.max_len >= 60 else max(8.0, min(cfg.max_len * 0.97, span * 0.8))
    length = max(length, min(cfg.min_len, 24.0)) if cfg.max_len < 60 else length
    sec = np.arange(0, max(1, int(span)))
    z = np.interp(base + sec + 0.5, features.times, features.z)
    h = np.zeros_like(z)
    if heat is not None and len(heat):
        h[: min(len(h), len(heat))] = heat[: len(h)]
        h = (h - h.min()) / max(1e-6, float(h.max() - h.min()))
    z = (z - z.min()) / max(1e-6, float(z.max() - z.min()))
    n = int(length)
    total = np.convolve(z + 1.6 * h, np.ones(n) / n, "valid") if len(z) > n else np.array([1.0])
    # Таймкоды клиента — первыми (момент начинается чуть раньше названной секунды)
    picked: list[int] = [int(max(0, min(len(total) - 1, m["at"] - base - length / 3)))
                         for m in (cfg.moments or ()) if "at" in m and base <= m["at"] <= base + span]
    for i in np.argsort(total)[::-1]:
        if all(abs(int(i) - p) >= n + 1 for p in picked):
            picked.append(int(i))
        if len(picked) >= cfg.count_per_stream * 2:
            break
    cands: list[Candidate] = []
    for k, i in enumerate(picked):
        # Начинаем с резкого вступления рядом (удар, припев), а не с середины такта
        lo, hi = base + max(0, i - 2), base + i + 2
        mask = (features.times >= lo) & (features.times <= hi)
        rise = np.diff(features.db[mask])
        start = float(features.times[mask][int(rise.argmax())]) if rise.size else base + i
        start = max(base, min(start, base + span - length))
        cands.append(Candidate(start=round(start, 2), end=round(start + length, 2), peak=round(start + length / 2, 2),
                               score=float(total[i]), audio_score=float(z[i:i + n].mean()), chat_score=0.0, speech=0.0, index=k))
    lyrics: dict[int, list[Segment]] = {}
    for c in cands[: cfg.count_per_stream]:
        wav = work / f"song_{c.index}.wav"
        try:
            audio_mod.cut_wav(audio_path, c.start - base, c.end - base, wav)
            lyrics[c.index] = transcribe_song(cfg, wav, offset=c.start)
        except Exception as exc:  # noqa: BLE001 — без слов тоже хорошо
            warn(f"слова не распознаны ({type(exc).__name__})")
        finally:
            wav.unlink(missing_ok=True)
    unload_model()
    names = llm_mod.name_visual(cfg, stream.title, stream.channel_name or stream.channel,
                                [" ".join(s.text for s in lyrics.get(c.index, []))[:300] for c in cands])
    out = []
    for c, name in zip(cands, names):
        plan = ClipPlan(candidate=c, rank=5 + c.score, mood="hype", hook=name["hook"], title=name["title"],
                        description=name["description"], tags=name["tags"], summary=stream.title)
        r = make_recipe(cfg, stream, plan, lyrics, features, "visual")
        r["style"] = {"pace": "off", "music": False, **{k: v for k, v in (style or {}).items() if k not in ("music", "music_mood")}}
        r["known"] = [c.start, c.end]
        r["no_speech"] = True
        out.append(r)
    return out


def _fill_length(cfg: Config, segs: list[Segment], start: float, end: float) -> tuple[float, float]:
    """Пауз много — после вырезки клип стал бы короче минимума. Добираем соседние фразы, сначала до момента, потом после."""
    if cfg.pace == "off":
        return start, end
    segs = sorted((s for s in segs if s.words), key=lambda s: s.start)

    def kept(a: float, b: float) -> float:
        return pace_mod.build(_relative_words(segs, a, b), b - a, cfg.pace).duration

    before = [s.start for s in segs if s.start < start - 0.3][::-1]
    after = [s.end for s in segs if s.end > end + 0.3]
    while kept(start, end) < cfg.min_len and (before or after):
        if before and (len(before) >= len(after) or not after):
            nxt = (before.pop(0) - 0.1, end)
        else:
            nxt = (start, after.pop(0) + 0.2)
        if nxt[1] - nxt[0] > min(180.0, cfg.max_len * 2):
            break
        start, end = nxt
    return round(max(0.0, start), 2), round(end, 2)


def _save_transcripts(
    work: Path,
    candidates: list[Candidate],
    transcripts: dict[int, list[Segment]],
) -> None:
    write_json(
        work / "transcripts.json",
        {
            str(cand.index): {
                "start": round(cand.start, 2),
                "end": round(cand.end, 2),
                "speech": cand.speech,
                "text": " ".join(s.text for s in transcripts.get(cand.index, [])),
                "segments": [
                    {
                        "start": round(s.start, 2),
                        "end": round(s.end, 2),
                        "speaker": s.speaker,
                        "text": s.text,
                    }
                    for s in transcripts.get(cand.index, [])
                ],
                "words": [
                    {
                        "start": round(w.start, 2),
                        "end": round(w.end, 2),
                        "text": w.text,
                        "speaker": w.speaker,
                    }
                    for s in transcripts.get(cand.index, [])
                    for w in s.words
                ],
            }
            for cand in candidates
        },
    )


def _inside(segments: list[Segment], start: float, end: float) -> list[Segment]:
    """Сегменты, которые попадают в сам клип (без контекста вокруг)."""
    return [s for s in segments if s.end > start and s.start < end]


def _recurring(
    candidates: list[Candidate],
    transcripts: dict[int, list[Segment]],
    min_distance: float = 120.0,
) -> set[int]:
    """Окна, где звучит одна и та же фраза в разных частях стрима — реклама/заставка."""
    grams = {
        c.index: ngrams(_inside(transcripts.get(c.index, []), c.start, c.end))
        for c in candidates
    }

    def _outside_grams(c: Candidate, lo: float, hi: float) -> set[str]:
        segs = _inside(transcripts.get(c.index, []), c.start, c.end)
        return ngrams([x for x in segs if x.end <= lo or x.start >= hi])

    flagged: set[int] = set()
    for i, a in enumerate(candidates):
        for b in candidates[i + 1 :]:
            if abs(a.start - b.start) < min_distance:
                continue
            lo, hi = max(a.start, b.start), min(a.end, b.end)
            if lo < hi:
                # Окна перекрываются: общий кусок — та же самая речь, а не повтор.
                common = _outside_grams(a, lo, hi) & _outside_grams(b, lo, hi)
            else:
                common = grams[a.index] & grams[b.index]
            # 4 общих четвёрки слов = повтор фразы из 7+ слов. Две четвёрки давало любое расхожее
            # «ребят я не знаю я» — из-за него терялись хорошие моменты.
            if len(common) >= 4:
                flagged.update((a.index, b.index))
    return flagged


def _relative_words(segments: list[Segment], start: float, end: float) -> list[Word]:
    """Слова клипа со временем относительно его начала (start = 0 c клипа)."""
    words: list[Word] = []
    for seg in segments:
        for word in seg.words:
            if word.end <= start or word.start >= end:
                continue
            words.append(
                Word(
                    start=max(0.0, word.start - start),
                    end=max(0.0, min(end, word.end) - start),
                    text=word.text,
                    speaker=word.speaker,
                )
            )
    return words


def _dedup_overlaps(
    candidates: list[Candidate], max_overlap: float = 15.0
) -> list[Candidate]:
    """Убирает кандидатов, пересекающихся больше чем на max_overlap с более сильным."""
    kept: list[Candidate] = []
    for cand in sorted(candidates, key=lambda c: c.score, reverse=True):
        conflict = next(
            (
                other
                for other in kept
                if min(cand.end, other.end) - max(cand.start, other.start) > max_overlap
            ),
            None,
        )
        if conflict is not None:
            log(
                f"окно {cand.start:.0f}–{cand.end:.0f} c отброшено: пересекается с "
                f"{conflict.start:.0f}–{conflict.end:.0f} c"
            )
            continue
        kept.append(cand)
    kept.sort(key=lambda c: c.start)
    return kept


def process_stream(
    cfg: Config, state: State, stream: StreamInfo, used_music: set[str] | None = None, on_clip=None, on_reserve=None,
    style: dict | None = None,
) -> list[Path]:
    used_music = used_music if used_music is not None else set()
    work = _work_dir(cfg, stream)
    log(f"=== {stream.channel}: {stream.title} ({stream.duration / 60:.0f} мин) ===")

    has_range = cfg.range_start is not None or cfg.range_end is not None
    r_start = max(0.0, float(cfg.range_start or 0.0))
    r_end = (
        min(stream.duration, float(cfg.range_end))
        if cfg.range_end is not None
        else stream.duration
    )
    if r_start >= r_end:
        warn(f"некорректный отрезок: {r_start:.0f}–{r_end:.0f} с")
        return []

    # Чат качается, пока качается и разбирается звук: раньше это были минуты ожидания подряд
    side = ThreadPoolExecutor(3)
    chat_task = side.submit(
        chat_mod.load_or_fetch, cfg.state, stream.video_id, stream.url, stream.duration, start_ts=stream.start_ts
    )
    log("этап: скачиваю звук")
    try:
        audio_path = download_audio(
            stream.url,
            work,
            start=r_start if has_range else None,
            end=r_end if has_range else None,
        )
    except Exception as exc:
        side.shutdown(wait=False, cancel_futures=True)
        warn(f"аудио не скачалось: {exc}")
        return []

    side.submit(llm_mod.preload, cfg)
    log("этап: ищу яркие места")
    loud_task = side.submit(audio_mod.analyze, audio_path)

    speech_name = (
        f"speech_{int(r_start)}_{int(r_end)}.npy" if has_range else "speech.npy"
    )
    try:
        speech = audio_mod.speech_profile(audio_path, work / speech_name)
    except Exception as exc:
        warn(
            f"анализ речи не удался ({type(exc).__name__}: {exc}) — отбор только по громкости"
        )
        speech = None

    try:
        features = loud_task.result()
    except Exception as exc:
        side.shutdown(wait=False, cancel_futures=True)
        warn(f"анализ аудио не удался: {exc}")
        return []
    try:
        chat_features = chat_task.result(timeout=90)
    except Exception as exc:  # noqa: BLE001 — чат не обязателен
        warn(f"чат не загрузился ({type(exc).__name__})")
        chat_features = None
    side.shutdown(wait=False)
    ranged_chat = chat_features
    if has_range and chat_features is not None:
        lo_s = int(max(0, r_start))
        hi_s = int(min(len(chat_features.per_sec), max(lo_s + 1, r_end)))
        sub = chat_features.per_sec[lo_s:hi_s]
        ranged_chat = chat_mod.ChatFeatures(
            per_sec=sub, total=int(sub.sum()), duration=float(len(sub))
        )

    if not cfg.focus:  # под два клипа незачем разбирать двадцать мест: минуты машины и ожидания
        cfg.candidates = min(cfg.candidates, max(8, cfg.count_per_stream * 4))
    heat = heat_profile(stream.heatmap, stream.duration) if stream.heatmap else None
    if heat is not None and has_range:
        heat = heat[int(r_start):int(r_end) + 1]
    if heat is not None:
        log("учитываю места, которые чаще всего пересматривают зрители")
    candidates = find_candidates(
        cfg, features, ranged_chat, features.duration, speech, heat
    )
    if has_range:
        for cand in candidates:
            cand.start = round(cand.start + r_start, 2)
            cand.end = round(cand.end + r_start, 2)
            cand.peak = round(cand.peak + r_start, 2)
        features.times = features.times + r_start
        features.duration = features.duration + r_start

    candidates = [
        c for c in candidates if not state.used_window(stream.video_id, c.start, c.end)
    ]
    base = r_start if has_range else 0.0
    span = (r_end if has_range else stream.duration) - base
    full = None
    quotes = any(m.get("quote") for m in cfg.moments or ())
    # Целиком слушаем до 3,5 часов речи: дольше — только громкие места. Фразу клиента без полного текста не найти.
    if (os.environ.get("CS2CLIPS_FULL_SCAN") or quotes) and speech is not None and span <= 4.5 * 3600 and llm_mod.available(cfg):
        full = _transcribe_all(cfg, audio_path, speech, span, base, candidates, work)
        unload_model()
        log("этап: ищу сильные моменты по смыслу")
        candidates = _merge_moments(cfg, llm_mod.scan_moments(cfg, full), candidates, features, stream.duration)
    if cfg.moments:
        forced = _client_candidates(cfg, full, features, base, span)
        candidates = forced + [c for c in candidates if all(c.end < f.start - 5 or c.start > f.end + 5 for f in forced)]
    for position, cand in enumerate(candidates):
        cand.index = position
    if full is None:
        transcripts, wav_paths = _transcribe_candidates(
            cfg, stream, audio_path, candidates, work, range_start=base, range_end=r_end if has_range else None)
        unload_model()
    else:
        transcripts, wav_paths = _slice_transcripts(cfg, full, candidates, audio_path, base, base + span, work)
    log("этап: определяю, кто говорит")
    try:
        diar_windows = [
            (cand.index, wav_paths[cand.index][0], wav_paths[cand.index][1], transcripts[cand.index])
            for cand in candidates
            if cand.index in wav_paths and transcripts.get(cand.index)
        ]
        if diar_windows:
            transcripts.update(
                speakers_mod.diarize_stream(
                    diar_windows,
                    model_path=cfg.models / "speaker" / "voxceleb_resnet34_LM.onnx",
                    stream_url=stream.url,
                    work_dir=work,
                )
            )
    finally:
        for wav_path, _ in wav_paths.values():
            try:
                wav_path.unlink()
            except OSError:
                pass
    _save_transcripts(work, candidates, transcripts)
    log("этап: выбираю лучшие моменты")
    llm_mod.ensure_server(cfg)

    bounds_sources: dict[int, str] = {}

    def _bounds(cand: Candidate) -> None:
        if cand.by_text:  # границы уже выбраны по смыслу
            segs = transcripts.get(cand.index, [])
            cand.start, cand.end = _fill_length(cfg, segs, max(0.0, cand.start - 0.15), cand.end + 0.25)
            bounds_sources[cand.index] = "scan"
            return
        new_start, new_end, source = choose_bounds(
            cfg, cand, transcripts.get(cand.index, []), features
        )
        if cand.forced:
            # Секунда, которую назвал клиент, обязана быть в клипе: начинаем с фразы перед ней
            segs = transcripts.get(cand.index, [])
            before = [s.start for s in segs if s.start <= cand.peak - 1.0]
            if new_start > cand.peak - 1.0:
                new_start = max(before) if before and cand.peak - max(before) < 12 else cand.peak - 3.0
            if new_end < cand.peak + 4.0:
                new_end = max(new_end, new_start + cfg.min_len, cand.peak + 8.0)
        cand.start, cand.end = _fill_length(cfg, transcripts.get(cand.index, []), new_start, new_end)
        bounds_sources[cand.index] = source

    llm_workers = max(1, int(os.environ.get("CS2CLIPS_LLM_PARALLEL", "1")))
    if llm_workers > 1:
        with ThreadPoolExecutor(llm_workers) as ex:
            list(ex.map(_bounds, candidates))
    else:
        for cand in candidates:
            _bounds(cand)

    candidates = [
        c for c in candidates if c.forced or not state.used_window(stream.video_id, c.start, c.end)
    ]
    candidates = _dedup_overlaps(candidates, max_overlap=15.0)

    # Реклама, музыка и тишина дают пустой, редкий или повторяющийся текст.
    recurring = _recurring(candidates, transcripts)
    usable = []
    for cand in candidates:
        inside = _inside(transcripts.get(cand.index, []), cand.start, cand.end)
        if cand.forced:
            usable.append(cand)  # момент выбрал клиент — не спорим
        elif cand.index in recurring:
            log(
                f"окно {cand.start:.0f} c отброшено: та же фраза звучит в другом месте стрима "
                f"(реклама/заставка)"
            )
        elif promo_score(inside) >= 2:
            log(
                f"окно {cand.start:.0f} c отброшено: похоже на рекламу/донаты/объявление"
            )
        elif usable_speech(inside, span=cand.length, min_wps=cfg.min_words_per_sec):
            usable.append(cand)
        else:
            count, loop = speech_quality(inside)
            log(
                f"окно {cand.start:.0f} c отброшено: слов={count}, "
                f"цикличность={loop:.2f}, речь={cand.speech:.2f}"
            )
    if not usable:
        warn("разговора в видео нет — выбираю по энергии и интересу зрителей")
    log(f"к оценке осталось {len(usable)} из {len(candidates)} окон")

    clipped_transcripts = {
        c.index: _inside(transcripts.get(c.index, []), c.start, c.end) for c in usable
    }
    aliases = tuple(x for x in (stream.uploader, stream.channel_name) if x)
    plans = plan_clips(
        cfg,
        usable,
        clipped_transcripts,
        cfg.count_per_stream * 2,
        channel=stream.channel,
        channel_aliases=aliases,
    ) if usable else []

    made: list[Path] = []
    failed = 0
    clip_dir = work / "clips"
    clip_dir.mkdir(exist_ok=True)

    eligible: list[dict] = []
    for plan in plans:
        cand = plan.candidate
        if not cand.forced:
            if plan.rank < 3.0:
                log(f"момент {cand.start:.0f}: низкая оценка ({plan.rank:.1f}) — пропуск")
                continue
            if state.used_window(stream.video_id, cand.start, cand.end):
                continue
            said = pace_mod.build(_relative_words(transcripts.get(cand.index, []), cand.start, cand.end),
                                  cand.end - cand.start, "tight").duration
            words_n = sum(len(s.words) for s in _inside(transcripts.get(cand.index, []), cand.start, cand.end))
            if os.environ.get("CS2CLIPS_FULL_SCAN") and (words_n < 30 or said < min(14.0, cfg.min_len * 0.5)):
                log(f"момент {cand.start:.0f}: мало живой речи ({words_n} слов, {said:.0f} c) — пропуск")
                continue
        recipe = make_recipe(cfg, stream, plan, transcripts, features, bounds_sources.get(cand.index, "heuristic"))
        recipe["style"] = dict(style or {})
        recipe["forced"] = cand.forced
        eligible.append(recipe)
    eligible.sort(key=lambda r: not r.get("forced"))  # моменты клиента — первыми
    _alternate_framing(eligible)
    if not eligible:
        eligible = visual_recipes(cfg, stream, features, heat, base, span, audio_path, work, style)
        _alternate_framing(eligible)
    total = min(cfg.count_per_stream, len(eligible))
    done_lock = threading.Lock()

    def _one(item: tuple[int, dict]) -> Path | None:
        order, recipe = item
        log(f"этап: монтирую клип {order + 1} из {total}")
        log(f"клип: {recipe['start']:.0f}–{recipe['end']:.0f} c [{recipe['kind']}/{recipe['mood']}] «{recipe['hook']}»")
        try:
            path = render_recipe(cfg, recipe, clip_dir / f"src_{order:02d}", used_music)
        except Exception as exc:  # noqa: BLE001
            warn(f"клип на {recipe['start']:.0f} c не собрался: {type(exc).__name__}: {exc}")
            return None
        with done_lock:
            made.append(path)
            state.add_clip(stream.video_id, stream.channel, recipe["title"], recipe["start"], recipe["end"],
                           recipe["rank"], str(path))
            if on_clip:
                on_clip(path)
        return path

    # Клипы собираются одновременно: пока один рендерится, следующий уже скачивается. Готовый сразу отдаём.
    clip_workers = max(1, int(os.environ.get("CS2CLIPS_CLIP_PARALLEL", "1")))
    queue = list(enumerate(eligible))
    while queue and len(made) < cfg.count_per_stream:
        need = cfg.count_per_stream - len(made)
        batch, queue = queue[:need], queue[need:]
        if clip_workers > 1 and len(batch) > 1:
            with ThreadPoolExecutor(min(clip_workers, len(batch))) as ex:
                results = list(ex.map(_one, batch))
        else:
            results = [_one(item) for item in batch]
        failed += sum(r is None for r in results)

    # Запасные моменты: клиент попросит «другой» — смонтируем сразу, без нового анализа
    for order, recipe in queue[:5]:
        write_json(cfg.output / "reserve" / f"{stream.video_id}_{os.getpid()}_{order:02d}.json", recipe)
        if on_reserve:
            on_reserve(cfg.output / "reserve" / f"{stream.video_id}_{os.getpid()}_{order:02d}.json")

    cleanup_dir(clip_dir)
    # Если все клипы упали на скачивании/рендере — это сбой, а не «пустой стрим»:
    # не отмечаем, чтобы следующий запуск попробовал снова.
    if made or not failed:
        _finish(cfg, state, stream, work, audio_path, mark_done=not has_range)
    return made


def _finish(
    cfg: Config,
    state: State,
    stream: StreamInfo,
    work: Path,
    audio_path: Path,
    mark_done: bool = True,
) -> None:
    if mark_done:
        state.mark_video(stream.video_id, stream.channel, stream.title, stream.duration)
    # Аудио стрима занимает сотни мегабайт — после обработки оно не нужно.
    try:
        audio_path.unlink()
    except OSError:
        pass


def _shortest_track(info: dict) -> float:
    """Длина самой короткой из дорожек видео/звука (а не всего файла)."""
    lengths = []
    for s in info.get("streams", []):
        if s.get("codec_type") in ("video", "audio") and s.get("duration"):
            try:
                lengths.append(float(s["duration"]))
            except (TypeError, ValueError):
                pass
    if lengths:
        return min(lengths)
    return float(info.get("format", {}).get("duration") or 0.0)


CONTEXT = 45.0  # столько секунд речи вокруг клипа храним в рецепте, чтобы правки могли сдвинуть границы


def make_recipe(cfg: Config, stream: StreamInfo, plan: ClipPlan, transcripts, features, bounds_source: str) -> dict:
    """Всё, что нужно, чтобы собрать клип (и пересобрать с правками) без нового анализа видео."""
    cand = plan.candidate
    lo, hi = max(0.0, cand.start - CONTEXT), min(stream.duration, cand.end + CONTEXT)
    segs = _inside(transcripts.get(cand.index, []), lo, hi)
    known = [min(cand.start, cand.peak) - cfg.context_before, max(cand.end, cand.peak) + cfg.context_after * 0.6]
    grid = [lo + k * 0.25 for k in range(int((hi - lo) / 0.25) + 1)]
    return {
        "v": 1,
        "stream": {k: getattr(stream, k) for k in (
            "video_id", "title", "channel", "duration", "start_ts", "url", "platform", "uploader", "channel_name")},
        "start": cand.start, "end": cand.end, "peak": cand.peak, "kind": plan.kind, "mood": plan.mood,
        "hook": plan.hook, "title": plan.title, "description": plan.description, "tags": plan.tags,
        "summary": plan.summary, "reason": plan.reason, "rank": round(plan.rank, 2), "speech": cand.speech,
        "bounds_source": bounds_source,
        "known": [round(max(0.0, known[0]), 1), round(known[1], 1)],
        "segments": [[round(x.start, 2), round(x.end, 2), x.speaker, x.text,
                      [[round(w.start, 2), round(w.end, 2), w.text] for w in x.words]] for x in segs],
        "peaks": [round(p, 2) for p in features.peak_times(lo, hi)[:12]],
        "loud_from": round(lo, 2), "loud": [int(round(features.z_at(t) * 10)) for t in grid],
        "drops": [], "style": {}, "replace": [],
    }


def recipe_segments(recipe: dict) -> list[Segment]:
    return [Segment(start=a, end=b, text=t, speaker=sp, words=[Word(start=x, end=y, text=w, speaker=sp) for x, y, w in ws])
            for a, b, sp, t, ws in recipe["segments"]]


def _loud_fn(recipe: dict):
    z, base, start = recipe.get("loud") or [], recipe.get("loud_from", 0.0), recipe["start"]

    def loud(a: float, b: float) -> bool:
        lo, hi = int((start + a - base) / 0.25), int((start + b - base) / 0.25) + 1
        seg = z[max(0, lo):max(0, hi)]
        return len(seg) >= 2 and sum(v >= pace_mod.LOUD_Z * 10 for v in seg) >= max(2, len(seg) * 0.15)

    return loud


def _alive_fn(cfg: Config, recipe: dict, segment: Path, trim: float, length: float):
    """Есть ли в паузе жизнь: громкий звук или речь, которую распознаватель пропустил."""
    loud = _loud_fn(recipe)
    if cfg.pace == "tight":
        return loud
    try:
        probs, step = audio_mod.speech_probs(segment, trim, length)
    except Exception as exc:  # noqa: BLE001
        warn(f"проверка пауз без VAD ({type(exc).__name__})")
        return loud

    def alive(a: float, b: float) -> bool:
        if b - a > 2.5:  # долгая речь без единого слова — это персонажи игры или чужой язык, а не ведущий
            return loud(a, b)
        seg = probs[int(max(0.0, a) / step):int(max(0.0, b) / step) + 1]
        return loud(a, b) or float((seg > 0.6).sum()) * step >= 0.35

    return alive


def _fix_words(words: list[Word], replace: list[dict]) -> list[Word]:
    """Правки распознавания: «from» может быть и фразой из нескольких слов."""
    norm = lambda t: "".join(ch for ch in t.lower().replace("ё", "е") if ch.isalnum())  # noqa: E731
    for pair in replace:
        src = [norm(x) for x in pair["from"].split() if norm(x)]
        dst = pair["to"].split()
        if not src:
            continue
        out, i = [], 0
        while i < len(words):
            if [norm(w.text) for w in words[i:i + len(src)]] == src:
                a, b = words[i].start, words[i + len(src) - 1].end
                step = (b - a) / max(1, len(dst))
                out += [Word(start=a + k * step, end=a + (k + 1) * step, text=t, speaker=words[i].speaker) for k, t in enumerate(dst)]
                i += len(src)
            else:
                out.append(words[i])
                i += 1
        words = out
    return words


def _hook_y(cfg: Config, hook: str, hook_dur: float, lay, cam, shots, duo, subs_y: int) -> int:
    """Где поставить плашку: там, где её не закрывает ни одно лицо первых секунд (любая раскладка)."""
    from .render import _cam_crop

    h = cfg.height
    faces: list[tuple[float, float]] = []
    preferred = lay.hook_y
    if duo is not None:
        half = (h // 2) // 2 * 2
        faces = director.faces_out(duo.top, half, hook_dur) + director.faces_out(duo.bottom, h - half, hook_dur, half)
        # Где в склейке один человек, он на весь кадр — его лицо тоже не закрываем
        alone = [s for s in duo.single if any(abs(s.start - a) < 0.05 for a, _b in duo.spans)]
        faces += director.faces_out(alone, h, hook_dur)
        preferred = half
    elif shots:
        faces = director.faces_out(shots, h, hook_dur)
        preferred = director.hook_place(shots, h, subs_y, hook_dur)
    elif cam is not None:
        fy, fh = cam.face[1], cam.face[3]
        if lay.mode in ("split", "switch"):
            top_h, _cw, ch, _cx, cy = _cam_crop(cfg, cam)
            k = top_h / max(1, ch)
        else:  # вебка/камера на весь кадр
            ch = min(cam.src_h, int(round(cam.src_w * h / cfg.width)))
            cy, k = (cam.src_h - ch) / 2, h / max(1, ch)
        a, b = (fy - cy) * k, (fy + fh - cy) * k
        faces = [(a - 0.35 * (b - a), b + 0.2 * (b - a))]
    lines = max(1, len(subtitles._wrap(hook, max_chars=17, max_lines=4))) if hook else 2
    return director.safe_hook_y(h, faces, lines, subs_y, preferred, cfg.hook_size)


def render_recipe(cfg: Config, recipe: dict, workdir: Path, used_music: set[str] | None = None) -> Path:
    """Скачивает участок и собирает клип по рецепту."""
    used_music = used_music if used_music is not None else set()
    stream = StreamInfo(**recipe["stream"])
    cfg = spec_mod.apply(cfg, recipe.get("style") or {})
    c_start, c_end = float(recipe["start"]), float(recipe["end"])
    start = max(0.0, c_start - MARGIN)
    end = min(stream.duration, c_end + MARGIN)
    trim = round((c_start - start) * 30) / 30  # сколько срезать в начале, чтобы 0 c клипа = начало момента

    wanted = end - start
    # yt-dlp иногда отдаёт фрагмент, где видео оборвалось раньше звука: общая длина
    # файла нормальная, а картинка кончается на середине. Смотрим каждую дорожку.
    for attempt in (1, 2):
        segment = download_section(stream.url, start, end, workdir, max_height=cfg.quality)
        info = probe(segment)
        actual = _shortest_track(info)
        if actual >= wanted - 1.0 or attempt == 2:
            break
        warn(f"фрагмент {start:.0f}-{end:.0f}: дорожка оборвалась на {actual:.1f} из {wanted:.1f} c — скачиваю ещё раз")
    src_dur = min(c_end - c_start, actual - trim)
    if src_dur < min(cfg.min_len, c_end - c_start) * 0.6:
        raise RuntimeError(f"фрагмент скачался слишком коротким ({actual:.1f} c)")
    if actual < wanted - 1.0:
        warn(f"клип укорочен до {src_dur:.1f} c: видео во фрагменте короче звука")

    video_stream = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), {})
    src_w = int(video_stream.get("width") or 1920)
    src_h = int(video_stream.get("height") or 1080)

    # Правка ушла за пределы распознанного — дослушиваем сам фрагмент
    segments = recipe_segments(recipe)
    known = recipe.get("known") or [c_start, c_end]
    if not recipe.get("no_speech") and (c_start < known[0] - 1 or c_end > known[1] + 1):
        try:
            wav = audio_mod.cut_wav(segment, 0, actual, workdir / "extra.wav")
            heard = transcribe_window(cfg, wav, offset=start)
            unload_model()
            segments = [s for s in segments if s.start >= known[0] and s.end <= known[1]]
            segments += [s for s in heard if s.start < known[0] or s.end > known[1]]
            segments.sort(key=lambda s: s.start)
        except Exception as exc:  # noqa: BLE001
            warn(f"новый кусок не распознан ({type(exc).__name__}: {exc})")

    words = _relative_words(segments, c_start, c_start + src_dur)
    cam = None
    if cfg.framing in ("auto", "split", "cover"):
        try:
            cam = facecam.detect_facecam(segment)
        except Exception as exc:
            warn(f"поиск вебки не удался ({type(exc).__name__}: {exc})")

    shots = None
    duo = None
    scene_cuts: list[float] = []
    people_ok = (cam is None or cam.kind == "fullcam") and cfg.width <= cfg.height
    if cfg.framing == "duo" and people_ok:
        try:
            duo = director.plan_duo(segment, src_w, src_h, trim, src_dur, cfg.width, cfg.height)
            scene_cuts = [c - trim for c in director.find_cuts(segment)] if duo else []
        except Exception as exc:  # noqa: BLE001
            warn(f"раскладка «оба в кадре» не построилась ({type(exc).__name__}: {exc})")
    if duo is None and cfg.framing in ("auto", "cover", "duo") and people_ok:
        try:
            shots = director.plan(segment, src_w, src_h, words, trim, src_dur, cfg.width / cfg.height)
            scene_cuts = [c - trim for c in director.find_cuts(segment)] if shots else []
        except Exception as exc:  # noqa: BLE001 — останется кадр по центру
            warn(f"кадр по людям не построился ({type(exc).__name__}: {exc})")

    drops = [(a - c_start, b - c_start) for a, b in recipe.get("drops") or []]
    tm = pace_mod.build(words, src_dur, cfg.pace, _alive_fn(cfg, recipe, segment, trim, src_dur), drops, cfg.speed, scene_cuts)
    duration = tm.duration
    if duration < 5:
        tm = pace_mod.build(words, src_dur, "off", None, None, cfg.speed)
        duration = tm.duration
    if src_dur - duration * cfg.speed > 0.5:
        log(f"вырезано пустоты: {src_dur - duration * cfg.speed:.1f} c, осталось {duration:.1f} c")
    if duo is not None:
        moved = lambda xs: [director.Shot(tm.at(s.start), tm.at(s.end), s.cx, s.cy, s.height, s.top, s.chin) for s in xs]  # noqa: E731
        duo = director.DuoPlan(moved(duo.top), moved(duo.bottom), moved(duo.single), [(tm.at(a), tm.at(b)) for a, b in duo.spans])
    if shots:
        shots = director.align([director.Shot(tm.at(s.start), tm.at(s.end), s.cx, s.cy, s.height, s.top, s.chin) for s in shots],
                               [tm.at(a) for a, _ in tm.pieces[1:]], [tm.at(c) for c in scene_cuts]) or None
    words = tm.words(_fix_words(words, recipe.get("replace") or []))
    mute = [(max(0.0, w.start - 0.04), w.end + 0.04) for w in words if spec_mod.is_bad(w.text)] if cfg.censor else []

    voice_path: Path | None = None
    voice_dur = 0.0
    hook = recipe.get("hook") or ""
    if cfg.tts_enabled and cfg.hook_enabled and hook:
        voice_path = tts_mod.synthesize(cfg, hook, workdir / "voice.wav")
        if voice_path:
            voice_dur = media_duration(voice_path)
    if voice_dur:
        hook_dur = max(1.6, VOICE_DELAY + voice_dur + 0.35)
    else:
        hook_dur = min(cfg.hook_seconds, duration * 0.4) if cfg.hook_enabled else 0.0

    timeline: list[tuple[float, float, bool]] | None = None
    if cfg.framing == "auto" and cam is not None and cam.kind == "overlay":
        try:
            raw_tl = facecam.cam_timeline(segment, cam)
            if raw_tl:
                timeline = tm.timeline(facecam.trim_timeline(raw_tl, trim, src_dur))
        except Exception as exc:
            warn(f"таймлайн вебки не построился ({type(exc).__name__}: {exc})")

    if cam is None:
        cam_share = 0.0
    elif timeline is not None:
        cam_share = facecam.cam_share(timeline, duration)
    else:
        cam_share = 1.0

    lay = layout(cfg, src_w, src_h, cam, cam_timeline=timeline)
    lay.people = bool(shots or duo)
    subs_y = cfg.height // 2 if duo is not None else lay.subs_y  # «оба в кадре»: субтитры на стыке половин
    hook_y = _hook_y(cfg, hook, hook_dur, lay, cam, shots, duo, subs_y)
    ass_path = subtitles.build(
        cfg,
        workdir / "subs.ass",
        duration=duration,
        hook=hook if cfg.hook_enabled else "",
        hook_dur=hook_dur,
        words=words if cfg.subs_enabled else [],
        channel=stream.channel,
        hook_y=hook_y,
        subs_y=subs_y,
        mode=lay.mode,
        people=bool(shots or duo),
    )

    mood = (recipe.get("style") or {}).get("music_mood") or recipe["mood"]
    with _MUSIC_LOCK:  # клипы собираются параллельно — трек не должен повториться
        track = music_mod.pick(cfg, mood, used_music)
        if track:
            used_music.add(str(track))

    spaced: list[float] = []
    for p in sorted(recipe.get("peaks") or []):
        rel = p - c_start
        if not (0 <= rel < src_dur and tm.kept(rel)):
            continue
        t = tm.at(rel)
        if t >= 2.5 and t < duration - 1.0 and all(abs(t - o) > 4.0 for o in spaced):
            spaced.append(t)

    out_dir = cfg.output / dt.datetime.now().strftime("%Y-%m-%d") / slug(stream.channel)
    out_dir.mkdir(parents=True, exist_ok=True)
    uniq = f"_{os.getpid()}" if os.environ.get("CS2CLIPS_UNIQUE") else ""
    out_path = out_dir / f"{slug(stream.channel)}_{stream.video_id}_{int(c_start):05d}{uniq}_{slug(recipe['title'], 30)}.mp4"

    render(
        cfg,
        video=segment,
        duration=duration,
        ass=ass_path,
        voice=voice_path,
        music=track,
        peaks=spaced[:3],
        out=out_path,
        src_w=src_w,
        src_h=src_h,
        trim_start=trim,
        voice_delay=VOICE_DELAY,
        cam=cam,
        cam_timeline=timeline,
        pieces=tm.pieces,
        speed=tm.speed,
        mute=mute,
        shots=shots,
        duo=duo,
    )
    recipe = {**recipe, "segments": [[round(x.start, 2), round(x.end, 2), x.speaker, x.text,
                                      [[round(w.start, 2), round(w.end, 2), w.text] for w in x.words]] for x in segments],
              "known": [min(known[0], c_start), max(known[1], c_end)]}
    meta = {
        "video_id": stream.video_id,
        "channel": stream.channel,
        "source_title": stream.title,
        "source_url": stream.url,
        "platform": stream.platform,
        "layout": "duo" if duo is not None else "people" if shots else lay.mode,
        "cam_share": round(cam_share, 3),
        "bounds_source": recipe.get("bounds_source"),
        "start": round(c_start, 2),
        "end": round(c_start + src_dur, 2),
        "duration": round(duration, 1),
        "cut": round(src_dur - duration * cfg.speed, 1),
        "timecode": hhmmss(c_start),
        "kind": recipe["kind"],
        "mood": mood,
        "hook": hook,
        "title": recipe["title"],
        "description": recipe["description"],
        "tags": recipe["tags"],
        "score": recipe.get("rank"),
        "reason": recipe.get("reason"),
        "speech": recipe.get("speech"),
        "transcript": " ".join(s.text for s in _inside(segments, c_start, c_end)),
        "voice": bool(voice_path),
        "music": track.name if track else None,
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "recipe": recipe,
    }
    write_json(out_path.with_suffix(".json"), meta)
    out_path.with_suffix(".txt").write_text(upload_text(recipe, stream), encoding="utf-8")
    return out_path


def upload_text(recipe: dict, stream: StreamInfo) -> str:
    link = timecode_url(stream.url, stream.platform, recipe["start"])
    tags = " ".join("#" + t.replace(" ", "") for t in recipe["tags"])
    return "\n".join([recipe["title"], "", recipe["description"] or recipe["hook"], "", f"Источник: {link}", "", tags])


# ---------------------------------------------------------------- правки готового клипа
def edit_recipe(cfg: Config, recipe: dict, request: str) -> tuple[dict, dict]:
    """Просьба клиента → новый рецепт. Возвращает (рецепт, {summary, unsupported, new_moment, moment_query})."""
    segs = recipe_segments(recipe)
    inside = [s for s in segs if s.end > recipe["start"] and s.start < recipe["end"]]
    phrases = [(i, s.start, s.end, s.text) for i, s in enumerate(inside)]
    got = spec_mod.parse_edit(cfg, request, recipe, phrases)
    if spec_mod.wants_other(request) and not got["edit"].get("new_moment"):
        got["edit"] = {"new_moment": True, "moment_query": request.strip()[:200]}
        got["unsupported"] = ""
    return apply_edit(recipe, got, inside), {
        "summary": got["summary"], "unsupported": got["unsupported"],
        "new_moment": bool(got["edit"].get("new_moment")), "moment_query": got["edit"].get("moment_query", ""),
        "changed": bool(got["style"] or got["edit"]),
    }


def apply_edit(recipe: dict, got: dict, inside: list[Segment]) -> dict:
    new = {**recipe, "style": {**(recipe.get("style") or {}), **got["style"]}}
    e, dur = got["edit"], float(recipe["stream"]["duration"])
    start, end = recipe["start"], recipe["end"]
    if "start_at" in e:
        start = e["start_at"]
        if "end_at" not in e:
            end = start + (recipe["end"] - recipe["start"])
    if "end_at" in e:
        end = e["end_at"]
    start += e.get("cut_start", 0.0) - e.get("start_earlier", 0.0)
    end += e.get("end_later", 0.0) - e.get("cut_end", 0.0)
    fixed_start = any(k in e for k in ("start_at", "start_earlier", "cut_start"))
    drops = list(recipe.get("drops") or [])
    for i in e.get("drop") or []:
        if i < len(inside):
            drops.append([round(inside[i].start - 0.05, 2), round(inside[i].end + 0.05, 2)])
    if "target_len" in e:
        want, peak = e["target_len"], recipe.get("peak", (start + end) / 2)
        dropped = sum(min(b, end) - max(a, start) for a, b in drops if min(b, end) > max(a, start))
        if end - start - dropped > want:
            # Короче: сначала обрезаем по границе фразы после пика, остальное — с начала
            ends = [s.end for s in inside if s.end >= min(peak, end) and start + want * 0.75 <= s.end - dropped <= start + want]
            if ends:
                end = max(ends) + 0.15
            elif fixed_start:
                end = start + want + dropped
            else:
                over = end - start - dropped - want
                lead = [s.start for s in inside if start <= s.start <= start + over + 3 and s.start <= peak]
                start = max(lead) - 0.1 if lead else start + over
                end = min(end, start + want + dropped)
        else:
            end = start + want + dropped
    start, end = max(0.0, start), min(dur, end)
    if end - start > 180:
        end = start + 180
    if end - start >= 5:
        new["start"], new["end"] = round(start, 2), round(end, 2)
    new["drops"] = drops
    new["replace"] = list(recipe.get("replace") or []) + list(e.get("replace") or [])
    for k in ("hook", "title", "description", "tags"):
        if e.get(k):
            new[k] = e[k]
    if e.get("hook"):
        new["style"]["hook_on"] = True
    return new


def pick_reserve(cfg: Config, reserves: list[dict], query: str) -> int:
    """Какой запасной момент подходит под просьбу (без просьбы — самый сильный). -1 — ни один."""
    if not reserves:
        return -1
    if not query:
        return 0
    cards = "\n".join(f"{i}. {r.get('summary') or r['title']}" for i, r in enumerate(reserves, 1))
    data = llm_mod._ask(cfg, f"Клиент хочет момент: «{query}».\nЕсть моменты:\n{cards}\n\n"
                        "Верни JSON {\"best\": номер подходящего или 0, если ни один не подходит}.",
                        schema={"type": "object", "properties": {"best": {"type": "integer", "minimum": 0, "maximum": len(reserves)}},
                                "required": ["best"]}, system="Отвечай строго JSON.", temperature=0.0, num_predict=40)
    best = (data or {}).get("best")
    return best - 1 if isinstance(best, int) and 1 <= best <= len(reserves) else -1
