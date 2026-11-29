from __future__ import annotations

import datetime as dt
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import audio as audio_mod
from . import chat as chat_mod
from . import facecam
from . import llm as llm_mod
from . import music as music_mod
from . import speakers as speakers_mod
from . import subtitles
from . import tts as tts_mod
from .bounds import choose_bounds
from .config import Config
from .detect import Candidate, find_candidates
from .ingest import StreamInfo, download_audio, download_section, timecode_url
from .llm import ClipPlan, plan_clips
from .render import layout, render
from .state import State
from .transcribe import (
    Segment,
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
MARGIN = 0.35
_MUSIC_LOCK = threading.Lock()
VOICE_DELAY = 0.25


def _work_dir(cfg: Config, stream: StreamInfo) -> Path:
    path = cfg.work / stream.slug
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
    for cand in candidates:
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


def _peak_offsets(audio, cand: Candidate) -> list[float]:
    peaks = audio.peak_times(cand.start, cand.end)
    offsets = sorted(p - cand.start for p in peaks)
    # Разносим зум-акценты, чтобы не дёргалось каждую секунду, и не трогаем хук.
    spaced: list[float] = []
    for offset in offsets:
        if offset < 2.5:
            continue
        if all(abs(offset - other) > 4.0 for other in spaced):
            spaced.append(offset)
    return spaced[:3]


def format_upload_text(plan: ClipPlan, stream: StreamInfo) -> str:
    link = timecode_url(stream.url, stream.platform, plan.candidate.start)
    lines = [
        plan.title,
        "",
        plan.description or plan.hook,
        "",
        f"Источник: {link}",
        "",
        " ".join("#" + t.replace(" ", "") for t in plan.tags),
    ]
    return "\n".join(lines)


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
    cfg: Config, state: State, stream: StreamInfo, used_music: set[str] | None = None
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

    try:
        audio_path = download_audio(
            stream.url,
            work,
            start=r_start if has_range else None,
            end=r_end if has_range else None,
        )
    except Exception as exc:
        warn(f"аудио не скачалось: {exc}")
        return []

    try:
        features = audio_mod.analyze(audio_path)
    except Exception as exc:
        warn(f"анализ аудио не удался: {exc}")
        return []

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

    chat_features = chat_mod.load_or_fetch(
        cfg.state,
        stream.video_id,
        stream.url,
        stream.duration,
        start_ts=stream.start_ts,
    )
    ranged_chat = chat_features
    if has_range and chat_features is not None:
        lo_s = int(max(0, r_start))
        hi_s = int(min(len(chat_features.per_sec), max(lo_s + 1, r_end)))
        sub = chat_features.per_sec[lo_s:hi_s]
        ranged_chat = chat_mod.ChatFeatures(
            per_sec=sub, total=int(sub.sum()), duration=float(len(sub))
        )

    candidates = find_candidates(
        cfg, features, ranged_chat, features.duration, speech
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
    if not candidates:
        log("новых моментов нет — стрим отмечен как обработанный")
        _finish(cfg, state, stream, work, audio_path, mark_done=not has_range)
        return []
    for position, cand in enumerate(candidates):
        cand.index = position

    transcripts, wav_paths = _transcribe_candidates(
        cfg,
        stream,
        audio_path,
        candidates,
        work,
        range_start=r_start if has_range else 0.0,
        range_end=r_end if has_range else None,
    )
    unload_model()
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
    llm_mod.ensure_server(cfg)

    bounds_sources: dict[int, str] = {}

    def _bounds(cand: Candidate) -> None:
        new_start, new_end, source = choose_bounds(
            cfg, cand, transcripts.get(cand.index, []), features
        )
        cand.start = new_start
        cand.end = new_end
        bounds_sources[cand.index] = source

    llm_workers = max(1, int(os.environ.get("CS2CLIPS_LLM_PARALLEL", "1")))
    if llm_workers > 1:
        with ThreadPoolExecutor(llm_workers) as ex:
            list(ex.map(_bounds, candidates))
    else:
        for cand in candidates:
            _bounds(cand)

    candidates = [
        c for c in candidates if not state.used_window(stream.video_id, c.start, c.end)
    ]
    candidates = _dedup_overlaps(candidates, max_overlap=15.0)
    if not candidates:
        log("новых моментов после уточнения границ нет")
        _finish(cfg, state, stream, work, audio_path, mark_done=not has_range)
        return []

    # Реклама, музыка и тишина дают пустой, редкий или повторяющийся текст.
    recurring = _recurring(candidates, transcripts)
    usable = []
    for cand in candidates:
        inside = _inside(transcripts.get(cand.index, []), cand.start, cand.end)
        if cand.index in recurring:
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
        warn("ни в одном окне нет разборчивой живой речи — клипов не будет")
        _finish(cfg, state, stream, work, audio_path, mark_done=not has_range)
        return []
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
    )

    made: list[Path] = []
    failed = 0
    clip_dir = work / "clips"
    clip_dir.mkdir(exist_ok=True)

    eligible: list[tuple[int, ClipPlan]] = []
    for order, plan in enumerate(plans):
        if plan.rank < 3.0:
            log(
                f"момент {plan.candidate.start:.0f}: низкая оценка ({plan.rank:.1f}) — пропуск"
            )
            continue
        if state.used_window(stream.video_id, plan.candidate.start, plan.candidate.end):
            continue
        eligible.append((order, plan))

    def _one(item: tuple[int, ClipPlan]) -> tuple[Path | None, Exception | None]:
        order, plan = item
        cand = plan.candidate
        log(
            f"клип: {cand.start:.0f}–{cand.end:.0f} c "
            f"[{plan.kind}/{plan.mood}] «{plan.hook}»"
        )
        try:
            return _build_clip(
                cfg,
                stream,
                cand,
                plan,
                transcripts,
                features,
                order,
                clip_dir,
                used_music,
                bounds_source=bounds_sources.get(cand.index, "heuristic"),
            ), None
        except Exception as exc:  # noqa: BLE001
            return None, exc

    # Несколько клипов собираются одновременно: пока один рендерится на CPU,
    # следующий уже скачивается. Порядок по оценке сохраняется.
    clip_workers = max(1, int(os.environ.get("CS2CLIPS_CLIP_PARALLEL", "1")))
    while eligible and len(made) < cfg.count_per_stream:
        need = cfg.count_per_stream - len(made)
        batch, eligible = eligible[:need], eligible[need:]
        if clip_workers > 1 and len(batch) > 1:
            with ThreadPoolExecutor(min(clip_workers, len(batch))) as ex:
                results = list(ex.map(_one, batch))
        else:
            results = [_one(item) for item in batch]
        for (_, plan), (path, exc) in zip(batch, results):
            cand = plan.candidate
            if path is None:
                failed += 1
                warn(f"клип на {cand.start:.0f} c не собрался: {type(exc).__name__}: {exc}")
                continue
            made.append(path)
            state.add_clip(
                stream.video_id,
                stream.channel,
                plan.title,
                cand.start,
                cand.end,
                plan.rank,
                str(path),
            )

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


def _build_clip(
    cfg: Config,
    stream: StreamInfo,
    cand: Candidate,
    plan: ClipPlan,
    transcripts: dict[int, list[Segment]],
    features,
    order: int,
    clip_dir: Path,
    used_music: set[str],
    bounds_source: str = "heuristic",
) -> Path:
    start = max(0.0, cand.start - MARGIN)
    end = min(stream.duration, cand.end + MARGIN)
    trim = cand.start - start  # сколько срезать в начале, чтобы 0 c клипа = cand.start

    workdir = clip_dir / f"src_{order:02d}"
    wanted = end - start
    # yt-dlp иногда отдаёт фрагмент, где видео оборвалось раньше звука: общая длина
    # файла нормальная, а картинка кончается на середине. Смотрим каждую дорожку.
    for attempt in (1, 2):
        segment = download_section(
            stream.url, start, end, workdir, max_height=cfg.quality
        )
        info = probe(segment)
        actual = _shortest_track(info)
        if actual >= wanted - 1.0 or attempt == 2:
            break
        warn(
            f"фрагмент {start:.0f}-{end:.0f}: дорожка оборвалась на {actual:.1f} из "
            f"{wanted:.1f} c — скачиваю ещё раз"
        )
    duration = min(cand.end - cand.start, actual - trim)
    if duration < cfg.min_len * 0.6:
        raise RuntimeError(f"фрагмент скачался слишком коротким ({actual:.1f} c)")
    if actual < wanted - 1.0:
        warn(f"клип укорочен до {duration:.1f} c: видео во фрагменте короче звука")

    video_stream = next(
        (s for s in info.get("streams", []) if s.get("codec_type") == "video"), {}
    )
    src_w = int(video_stream.get("width") or 1920)
    src_h = int(video_stream.get("height") or 1080)

    words = (
        _relative_words(
            transcripts.get(cand.index, []), cand.start, cand.start + duration
        )
        if cfg.subs_enabled
        else []
    )

    voice_path: Path | None = None
    voice_dur = 0.0
    if cfg.tts_enabled and cfg.hook_enabled:
        voice_path = tts_mod.synthesize(cfg, plan.hook, workdir / "voice.wav")
        if voice_path:
            voice_dur = media_duration(voice_path)

    if voice_dur:
        hook_dur = max(1.6, VOICE_DELAY + voice_dur + 0.35)
    elif cfg.hook_enabled:
        hook_dur = min(cfg.hook_seconds, duration * 0.4)
    else:
        hook_dur = 0.0

    cam = None
    try:
        cam = facecam.detect_facecam(segment)
    except Exception as exc:
        warn(f"поиск вебки не удался ({type(exc).__name__}: {exc})")

    timeline: list[tuple[float, float, bool]] | None = None
    if cfg.framing == "auto" and cam is not None and cam.kind == "overlay":
        try:
            raw_tl = facecam.cam_timeline(segment, cam)
            if raw_tl:
                timeline = facecam.trim_timeline(raw_tl, trim, duration)
        except Exception as exc:
            warn(f"таймлайн вебки не построился ({type(exc).__name__}: {exc})")

    if cam is None:
        cam_share = 0.0
    elif timeline is not None:
        cam_share = facecam.cam_share(timeline, duration)
    else:
        cam_share = 1.0

    lay = layout(cfg, src_w, src_h, cam, cam_timeline=timeline)
    ass_path = subtitles.build(
        cfg,
        workdir / "subs.ass",
        duration=duration,
        hook=plan.hook if cfg.hook_enabled else "",
        hook_dur=hook_dur,
        words=words,
        channel=stream.channel,
        hook_y=lay.hook_y,
        subs_y=lay.subs_y,
        mode=lay.mode,
    )

    with _MUSIC_LOCK:  # клипы собираются параллельно — трек не должен повториться
        track = music_mod.pick(cfg, plan.mood, used_music)
        if track:
            used_music.add(str(track))

    peaks = [p for p in _peak_offsets(features, cand) if p < duration - 1.0]

    out_dir = cfg.output / dt.datetime.now().strftime("%Y-%m-%d") / slug(stream.channel)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = f"{slug(stream.channel)}_{stream.video_id}_{int(cand.start):05d}_{slug(plan.title, 30)}.mp4"
    out_path = out_dir / out_name

    render(
        cfg,
        video=segment,
        duration=duration,
        ass=ass_path,
        voice=voice_path,
        music=track,
        peaks=peaks,
        out=out_path,
        src_w=src_w,
        src_h=src_h,
        trim_start=trim,
        voice_delay=VOICE_DELAY,
        cam=cam,
        cam_timeline=timeline,
    )

    meta = {
        "video_id": stream.video_id,
        "channel": stream.channel,
        "source_title": stream.title,
        "source_url": stream.url,
        "platform": stream.platform,
        "layout": lay.mode,
        "cam_share": round(cam_share, 3),
        "bounds_source": bounds_source,
        "start": round(cand.start, 2),
        "end": round(cand.start + duration, 2),
        "timecode": hhmmss(cand.start),
        "kind": plan.kind,
        "mood": plan.mood,
        "hook": plan.hook,
        "title": plan.title,
        "description": plan.description,
        "tags": plan.tags,
        "score": round(plan.rank, 2),
        "reason": plan.reason,
        "speech": cand.speech,
        "transcript": " ".join(
            s.text
            for s in _inside(transcripts.get(cand.index, []), cand.start, cand.end)
        ),
        "voice": bool(voice_path),
        "music": track.name if track else None,
        "created": dt.datetime.now().isoformat(timespec="seconds"),
    }
    write_json(out_path.with_suffix(".json"), meta)
    out_path.with_suffix(".txt").write_text(
        format_upload_text(plan, stream),
        encoding="utf-8",
    )
    return out_path
