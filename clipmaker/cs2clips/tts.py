from __future__ import annotations

import re
import subprocess
from pathlib import Path

from .config import Config
from .util import ffmpeg, log, media_duration, warn

HF_BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/main"

# Известные русские голоса: путь внутри репозитория rhasspy/piper-voices.
VOICES = {
    "ru_RU-dmitri-medium": "ru/ru_RU/dmitri/medium/ru_RU-dmitri-medium",
    "ru_RU-ruslan-medium": "ru/ru_RU/ruslan/medium/ru_RU-ruslan-medium",
    "ru_RU-irina-medium": "ru/ru_RU/irina/medium/ru_RU-irina-medium",
    "ru_RU-denis-medium": "ru/ru_RU/denis/medium/ru_RU-denis-medium",
}


def _voice_files(cfg: Config) -> tuple[Path, Path] | None:
    stem = VOICES.get(cfg.tts_voice)
    if not stem:
        warn(f"неизвестный голос {cfg.tts_voice}; доступны: {', '.join(VOICES)}")
        return None
    target_dir = cfg.models / "piper"
    target_dir.mkdir(parents=True, exist_ok=True)
    name = Path(stem).name
    model = target_dir / f"{name}.onnx"
    conf = target_dir / f"{name}.onnx.json"
    return model, conf


def _download(url: str, dest: Path) -> None:
    import requests

    log(f"скачиваю {dest.name}…")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length") or 0)
        done = 0
        with tmp.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1 << 20):
                if not chunk:
                    continue
                handle.write(chunk)
                done += len(chunk)
                if total and done % (20 << 20) < (1 << 20):
                    log(f"  {done / 1e6:.0f} / {total / 1e6:.0f} МБ")
    tmp.replace(dest)


def ensure_voice(cfg: Config) -> tuple[Path, Path] | None:
    files = _voice_files(cfg)
    if not files:
        return None
    model, conf = files
    stem = VOICES[cfg.tts_voice]
    try:
        if not model.exists():
            _download(f"{HF_BASE}/{stem}.onnx", model)
        if not conf.exists():
            _download(f"{HF_BASE}/{stem}.onnx.json", conf)
    except Exception as exc:
        warn(f"голос не скачался ({type(exc).__name__}: {exc}) — озвучка отключена")
        return None
    return model, conf


# Как произносить сокращения и одиночные буквы (иначе голос их глотает).
SAY = {
    "CS2": "Кэ Эс два", "CS:GO": "Кэ Эс Гоу", "CS": "Кэ Эс", "КС2": "Кэ Эс два", "КС": "Кэ Эс",
    "AWP": "авп", "AK": "калаш", "АК": "калаш", "HLTV": "Эйч Эл Ти Ви", "IEM": "Ай И Эм",
    "MVP": "эм ви пи", "GG": "джи джи", "HP": "хп", "КП": "ка пэ", "1v1": "один на один",
    "1vs1": "один на один", "MOUZ": "Маус", "FaZe": "Фейз", "NaVi": "Нави", "NAVI": "Нави",
}
LETTERS = {
    "А": "А", "Б": "Бэ", "В": "Вэ", "Г": "Гэ", "Д": "Дэ", "A": "А", "B": "Бэ", "C": "Си", "D": "Ди",
}


def _expand(text: str) -> str:
    for short, spoken in sorted(SAY.items(), key=lambda kv: -len(kv[0])):
        text = re.sub(rf"(?<!\w){re.escape(short)}(?!\w)", spoken, text)
    # «база Б», «на A» — одиночная заглавная буква отдельным словом.
    text = re.sub(r"(?<!\w)([АБВГДABCD])(?!\w)", lambda m: LETTERS[m.group(1)], text)
    # «1 vs 4», «1в4», «1 на 4» → «один против четырёх»
    nums = {"1": "один", "2": "двоих", "3": "троих", "4": "четырёх", "5": "пятерых"}
    text = re.sub(r"(?<!\d)1\s?(?:vs|в|на|против)\s?([2-5])(?!\d)",
                  lambda m: f"один против {nums[m.group(1)]}", text)
    return text


def clean_for_speech(text: str) -> str:
    text = _expand(text)
    text = re.sub(r"[*_`#>]", "", text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"\.{2,}", ".", text)
    text = re.sub(r"\s+", " ", text)
    text = text.strip()
    if text and text[-1] not in ".!?":
        text += "."
    return text


# Обработка голоса после Piper: срезаем гул, добавляем «присутствие» и плотность,
# чтобы подводка звучала как дикторская, а не как синтезатор из коробки.
VOICE_FX = {
    "clean": "highpass=f=70,loudnorm=I=-16:TP=-1.5:LRA=7",
    "radio": ("highpass=f=90,lowpass=f=12000,"
              "equalizer=f=180:t=q:w=1.0:g=2,equalizer=f=3200:t=q:w=1.2:g=4,"
              "equalizer=f=7500:t=q:w=2:g=-2,"
              "acompressor=threshold=-20dB:ratio=3.5:attack=5:release=120:makeup=4,"
              "loudnorm=I=-16:TP=-1.5:LRA=6"),
    "deep": ("highpass=f=60,equalizer=f=140:t=q:w=1.0:g=4,equalizer=f=2800:t=q:w=1.2:g=3,"
             "acompressor=threshold=-20dB:ratio=3:attack=5:release=150:makeup=3,"
             "loudnorm=I=-16:TP=-1.5:LRA=6"),
}


def synthesize(cfg: Config, text: str, dest: Path, voice: str | None = None) -> Path | None:
    """Озвучивает текст локально. None, если TTS недоступен."""
    if not cfg.tts_enabled or not text.strip():
        return None
    if voice and voice != cfg.tts_voice:
        cfg = _with_voice(cfg, voice)
    files = ensure_voice(cfg)
    if not files:
        return None
    model_path, conf_path = files
    dest.parent.mkdir(parents=True, exist_ok=True)
    raw = dest.with_name(dest.stem + "_raw.wav")

    spoken = clean_for_speech(text)
    try:
        from piper import SynthesisConfig  # piper-tts >= 1.3
    except ImportError:
        warn("piper-tts >= 1.3 не установлен — озвучка отключена (pip install -U piper-tts)")
        return None

    try:
        voice_obj = _load_voice(model_path, conf_path)
        rate = max(0.7, min(1.5, cfg.tts_rate))
        syn = SynthesisConfig(
            length_scale=1.0 / rate,
            noise_scale=cfg.tts_expressiveness,
            noise_w_scale=0.8,
            normalize_audio=True,
        )
        import wave

        with wave.open(str(raw), "wb") as handle:
            voice_obj.synthesize_wav(spoken, handle, syn_config=syn)
    except Exception as exc:
        warn(f"TTS не сработал ({type(exc).__name__}: {exc}) — клип будет без озвучки")
        return None

    if not raw.exists() or raw.stat().st_size < 2048:
        warn("TTS выдал пустой файл — клип будет без озвучки")
        return None

    fx = VOICE_FX.get(cfg.tts_fx, VOICE_FX["radio"])
    # Тишину по краям убираем: хук должен начинаться сразу.
    trim = ("silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.03,"
            "areverse,silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.08,areverse")
    proc = subprocess.run(
        [ffmpeg(), "-v", "error", "-y", "-i", str(raw), "-af",
         f"{trim},aresample=48000,{fx}",
         "-ac", "1", "-ar", "48000", "-c:a", "pcm_s16le", str(dest)],
        capture_output=True, encoding="utf-8", errors="replace",
    )
    if proc.returncode != 0:
        warn(f"обработка озвучки не удалась: {proc.stderr[-300:]}")
        raw.replace(dest)
    try:
        raw.unlink()
    except OSError:
        pass
    try:
        log(f"озвучка: {media_duration(dest):.1f} c — «{spoken[:70]}»")
    except Exception:
        return None
    return dest


_VOICE_CACHE: dict[str, object] = {}


def _load_voice(model_path: Path, conf_path: Path):
    """Голос грузится один раз за запуск, а не для каждого клипа."""
    key = str(model_path)
    if key not in _VOICE_CACHE:
        from piper import PiperVoice

        _VOICE_CACHE[key] = PiperVoice.load(str(model_path), config_path=str(conf_path))
    return _VOICE_CACHE[key]


def _with_voice(cfg: Config, voice: str) -> Config:
    import copy

    clone = copy.copy(cfg)
    clone.tts_voice = voice
    return clone
