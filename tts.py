"""Озвучка.

1. edge-tts — бесплатно, лучшие русские голоса, но неофициальный доступ к сервису Microsoft и иногда
   отказывает на отдельных фразах. 2. Piper — запасной вариант: локально на сервере, без интернета,
   голос dmitri (датасет CC0). Женский запасной голос irina — лицензия датасета не указана, проверить.
Для продакшена лучше Yandex SpeechKit (платно, официально) — интерфейс тот же: synthesize().
"""
from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from pathlib import Path

VOICES = {
    "male": os.environ.get("TTS_VOICE_MALE", "ru-RU-DmitryNeural"),
    "female": os.environ.get("TTS_VOICE_FEMALE", "ru-RU-SvetlanaNeural"),
}
RATE = os.environ.get("TTS_RATE", "+5%")
PROXY = os.environ.get("TTS_PROXY") or None


@dataclass
class Word:
    text: str
    start: float  # секунды от начала фразы
    end: float


async def _once(text: str, voice: str, out_path: Path) -> list[Word]:
    import edge_tts

    try:
        comm = edge_tts.Communicate(text, voice, rate=RATE, boundary="WordBoundary", proxy=PROXY)
    except TypeError:  # старые версии edge-tts без параметра boundary
        comm = edge_tts.Communicate(text, voice, rate=RATE, proxy=PROXY)
    words: list[Word] = []
    with open(out_path, "wb") as f:
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                f.write(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                start = chunk["offset"] / 10_000_000
                words.append(Word(chunk["text"], start, start + chunk["duration"] / 10_000_000))
    if out_path.stat().st_size == 0:
        raise RuntimeError("TTS вернул пустой звук")
    return words


PIPER_VOICES = {"male": "ru/ru_RU/dmitri/medium/ru_RU-dmitri-medium", "female": "ru/ru_RU/irina/medium/ru_RU-irina-medium"}
_piper_cache: dict[str, object] = {}


def _piper_sync(text: str, gender: str, wav_path: Path) -> float:
    import wave

    from huggingface_hub import hf_hub_download
    from piper import PiperVoice

    key = PIPER_VOICES.get(gender, PIPER_VOICES["male"])
    if key not in _piper_cache:
        onnx = hf_hub_download("rhasspy/piper-voices", key + ".onnx")
        hf_hub_download("rhasspy/piper-voices", key + ".onnx.json")
        _piper_cache[key] = PiperVoice.load(onnx)
    voice = _piper_cache[key]
    with wave.open(str(wav_path), "wb") as wf:
        voice.synthesize_wav(text, wf)  # type: ignore[attr-defined]
    with wave.open(str(wav_path), "rb") as wf:
        return wf.getnframes() / wf.getframerate()


def approx_words(text: str, total: float) -> list[Word]:
    """Тайминги слов пропорционально длине слова (когда синтезатор их не отдаёт)."""
    words = text.split()
    if not words:
        return []
    weights = [len(w) + 2 for w in words]
    scale = total / sum(weights)
    out, t = [], 0.0
    for w, k in zip(words, weights):
        out.append(Word(w, t, t + k * scale))
        t += k * scale
    return out


# ---------------------------------------------------------------- ElevenLabs
ELEVEN_KEY = os.environ.get("ELEVENLABS_API_KEY", "")
ELEVEN_MODEL = os.environ.get("ELEVENLABS_MODEL", "eleven_multilingual_v2")
ELEVEN_VOICES = {
    "male": os.environ.get("ELEVENLABS_VOICE_MALE", "0BcDz9UPwL3MpsnTeUlO"),
    "female": os.environ.get("ELEVENLABS_VOICE_FEMALE", "ymDCYd8puC7gYjxIamPt"),
}
ELEVEN_URL = "https://api.elevenlabs.io/v1/text-to-speech/{voice}/with-timestamps?output_format=mp3_44100_128"


def words_from_alignment(alignment: dict) -> list[Word]:
    """Тайминги слов из посимвольной разметки ElevenLabs."""
    chars = alignment.get("characters") or []
    starts = alignment.get("character_start_times_seconds") or []
    ends = alignment.get("character_end_times_seconds") or []
    words: list[Word] = []
    cur, w_start, w_end = "", None, 0.0
    for ch, a, b in zip(chars, starts, ends):
        if ch.isspace():
            if cur:
                words.append(Word(cur, w_start or 0.0, w_end))
            cur, w_start = "", None
            continue
        if w_start is None:
            w_start = a
        cur += ch
        w_end = b
    if cur:
        words.append(Word(cur, w_start or 0.0, w_end))
    return words


async def _eleven(text: str, gender: str, out_path: Path, before: str = "", after: str = "") -> list[Word]:
    import base64

    import aiohttp

    body: dict = {"text": text, "model_id": ELEVEN_MODEL,
            "voice_settings": {"stability": 0.45, "similarity_boost": 0.8, "style": 0.2, "speed": 1.05}}
    if "v2_5" in ELEVEN_MODEL:
        body["language_code"] = "ru"  # multilingual_v2 определяет язык сама
    # Соседние фразы: интонация переделанной сцены продолжает рассказ
    if before:
        body["previous_text"] = before
    if after:
        body["next_text"] = after
    url = ELEVEN_URL.format(voice=ELEVEN_VOICES.get(gender, ELEVEN_VOICES["male"]))
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as s:
        async with s.post(url, json=body, headers={"xi-api-key": ELEVEN_KEY}, proxy=PROXY) as r:
            data = await r.json(content_type=None)
            if r.status != 200:
                raise RuntimeError(f"ElevenLabs {r.status}: {str(data)[:300]}")
    out_path.write_bytes(base64.b64decode(data["audio_base64"]))
    return words_from_alignment(data.get("alignment") or data.get("normalized_alignment") or {})


async def synthesize(text: str, gender: str, out_path: Path, attempts: int = 2) -> list[Word]:
    """Пишет mp3 в out_path, возвращает тайминги слов (для субтитров).

    Порядок: ElevenLabs (если TTS_PROVIDER=elevenlabs и есть ключ) → edge-tts → Piper.
    Сервис edge-tts иногда случайно отвечает «нет звука» на обычные фразы — повторяем с паузой.
    """
    if os.environ.get("TTS_PROVIDER", "edge") == "elevenlabs" and ELEVEN_KEY:
        try:
            return await _eleven(text, gender, out_path)
        except Exception as e:  # noqa: BLE001 — не валим ролик из-за озвучки, берём запасной голос
            import logging

            logging.getLogger(__name__).warning("ElevenLabs не сработал, беру edge-tts: %s", e)
    voice = VOICES.get(gender, VOICES["male"])
    last: Exception | None = None
    for i in range(attempts):
        try:
            return await asyncio.wait_for(_once(text, voice, out_path), timeout=20)
        except Exception as e:  # noqa: BLE001
            last = e
            await asyncio.sleep(1.0)
    if os.environ.get("TTS_PIPER_FALLBACK", "1") != "1":
        raise RuntimeError(f"Озвучка не удалась после {attempts} попыток: {last!r}")
    wav = out_path.with_suffix(".wav")
    total = await asyncio.to_thread(_piper_sync, text, gender, wav)
    if out_path.exists():
        out_path.unlink()
    wav.replace(out_path)  # montage читает любой формат звука, расширение не важно для ffmpeg
    return approx_words(text, total)


async def scene_voice(sc: dict, gender: str, out_dir: Path) -> tuple[Path, list[Word], bool]:
    """Озвучка сцены: берём готовую из прошлого рендера (voice_mp3 + voice_words), иначе синтезируем.

    Так при переделке одной сцены остальные не переозвучиваются (и не тратят символы ElevenLabs).
    Возвращает (файл, слова, синтезировано_заново).
    """
    import base64

    idx = int(sc["index"])
    audio = out_dir / f"voice_{idx:02d}.mp3"
    if sc.get("voice_mp3") and sc.get("voice_words"):
        audio.write_bytes(base64.b64decode(sc["voice_mp3"]))
        return audio, [Word(t, float(a), float(b)) for t, a, b in sc["voice_words"]], False
    words = await synthesize(sc["narration"], gender, audio)
    return audio, words, True


def split_words(words: list[Word], texts: list[str], total: float) -> list[tuple[float, float, list[Word]]]:
    """Делит озвучку целого рассказа на сцены: (начало, конец, слова с таймингом от начала сцены).

    Разрез внутри паузы между сценами, с маленьким запасом: длинную паузу диктора в ролик не берём. Слова должны совпасть с текстом по числу.
    """
    counts = [len(t.split()) for t in texts]
    if sum(counts) != len(words) or not all(counts):
        raise ValueError(f"слов в озвучке {len(words)}, в тексте {sum(counts)}")
    cuts, pos = [0.0], 0
    for c in counts[:-1]:
        pos += c
        cuts.append((words[pos - 1].end + words[pos].start) / 2)
    cuts.append(total)
    out, pos = [], 0
    for i, c in enumerate(counts):
        a = max(cuts[i], words[pos].start - 0.1)
        b = min(cuts[i + 1], words[pos + c - 1].end + 0.15)
        out.append((a, b, [Word(w.text, w.start - a, w.end - a) for w in words[pos:pos + c]]))
        pos += c
    return out


async def voice_all(scenes: list[dict], gender: str, out_dir: Path) -> dict[int, tuple[Path, list[Word], bool]]:
    """Озвучка всех сцен. Новый ролик в ElevenLabs читается одним куском (живая интонация без швов) и режется
    по сценам; готовые сцены берутся из прошлого рендера. Любой сбой — озвучка по сценам, как раньше."""
    import logging

    log = logging.getLogger(__name__)
    eleven = os.environ.get("TTS_PROVIDER", "edge") == "elevenlabs" and bool(ELEVEN_KEY)
    ready = {int(s["index"]) for s in scenes if s.get("voice_mp3") and s.get("voice_words")}
    texts = [" ".join(s["narration"].split()) for s in scenes]
    if eleven and not ready and len(scenes) > 1:
        try:
            import montage

            whole = out_dir / "voice_whole.mp3"
            words = await _eleven("\n\n".join(texts), gender, whole)
            parts = split_words(words, texts, await montage.duration(whole))
            res = {}
            for s, (a, b, ws) in zip(scenes, parts):
                f = out_dir / f"voice_{int(s['index']):02d}.mp3"
                await montage.run("ffmpeg", "-y", "-loglevel", "error", "-i", str(whole), "-ss", f"{a:.3f}",
                                  "-to", f"{b:.3f}", "-c:a", "libmp3lame", "-b:a", "192k", str(f))
                res[int(s["index"])] = (f, ws, True)
            return res
        except Exception as e:  # noqa: BLE001
            log.warning("Озвучка целиком не удалась, озвучиваю по сценам: %s", e)
    res = {}
    for i, s in enumerate(scenes):
        idx = int(s["index"])
        if eleven and idx not in ready:
            f = out_dir / f"voice_{idx:02d}.mp3"
            try:
                ws = await _eleven(texts[i], gender, f, before=texts[i - 1] if i else "",
                                   after=texts[i + 1] if i + 1 < len(texts) else "")
                res[idx] = (f, ws, True)
                continue
            except Exception as e:  # noqa: BLE001 — ниже запасные голоса
                log.warning("ElevenLabs не сработал на сцене %s: %s", idx, e)
        res[idx] = await scene_voice(s, gender, out_dir)
    return res
