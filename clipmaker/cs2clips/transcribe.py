from __future__ import annotations

import glob
import os
import re
import site
from dataclasses import dataclass, field
from pathlib import Path

from .config import Config
from .util import log, warn

_MODEL = None
_MODEL_KEY: tuple[str, str, str] | None = None


@dataclass
class Word:
    start: float
    end: float
    text: str
    speaker: str = "streamer"


@dataclass
class Segment:
    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)
    speaker: str = "streamer"


def _add_cuda_dlls() -> None:
    """На Windows ctranslate2 ищет cuBLAS/cuDNN в PATH — добавляем из пакетов nvidia-*."""
    if os.name != "nt":
        return
    candidates: list[str] = []
    try:
        candidates.extend(site.getsitepackages())
        candidates.append(site.getusersitepackages())
    except Exception:
        pass
    found: list[str] = []
    for base in candidates:
        found.extend(glob.glob(os.path.join(base, "nvidia", "*", "bin")))
    if not found:
        return
    os.environ["PATH"] = (
        os.pathsep.join(found) + os.pathsep + os.environ.get("PATH", "")
    )
    for dll_dir in found:
        try:
            os.add_dll_directory(dll_dir)
        except (OSError, AttributeError):
            pass


_SLOT = None  # файл-замок места на видеокарте под Whisper (общий для всех процессов сервера)


def _take_gpu_slot() -> None:
    """Не больше CS2CLIPS_ASR_SLOTS заданий держат Whisper на видеокарте одновременно: остальные ждут.

    Каждое задание — свой процесс со своей копией модели; четыре копии рядом с языковой моделью
    не помещаются в 24 ГБ, и задание падало бы с нехваткой памяти. Замок держится до unload_model();
    если процесс умрёт, система снимет замок сама.
    """
    global _SLOT
    slots = int(os.environ.get("CS2CLIPS_ASR_SLOTS", "0") or 0)
    if _SLOT is not None or slots <= 0 or os.name == "nt":
        return
    import fcntl
    import time

    waited = 0.0
    while True:
        for i in range(slots):
            f = open(f"/tmp/cs2clips_asr_{i}.lock", "w")  # noqa: SIM115 — держим открытым, пока занят слот
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                _SLOT = f
                if waited:
                    log(f"место под распознавание освободилось через {waited:.0f} с")
                return
            except OSError:
                f.close()
        if not waited:
            log("распознавание: видеокарта занята другими заказами — жду очереди")
        time.sleep(1.0)
        waited += 1.0


def _free_gpu_slot() -> None:
    global _SLOT
    if _SLOT is not None:
        try:
            _SLOT.close()
        finally:
            _SLOT = None


def _warmup(model) -> None:
    """Реальный прогон: часть ошибок CUDA всплывает только на инференсе."""
    import numpy as np

    segments, _ = model.transcribe(
        np.zeros(16000, dtype=np.float32),
        language="ru",
        beam_size=1,
        vad_filter=False,
        without_timestamps=True,
    )
    for _ in segments:
        pass


def load_model(cfg: Config):
    global _MODEL, _MODEL_KEY
    key = (cfg.whisper_model, cfg.whisper_device, cfg.compute_type)
    if _MODEL is not None and _MODEL_KEY == key:
        return _MODEL

    try:
        _add_cuda_dlls()
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper не установлен: pip install -r requirements.txt"
        ) from exc

    devices: list[str] = []
    if cfg.whisper_device == "auto":
        devices = ["cuda", "cpu"]
    else:
        devices = [cfg.whisper_device]

    if "cuda" in devices:
        _take_gpu_slot()
    last_error: Exception | None = None
    for device in devices:
        compute = cfg.compute_type if device == "cuda" else "int8"
        try:
            log(f"загружаю Whisper {cfg.whisper_model} ({device}/{compute})…")
            model = WhisperModel(
                cfg.whisper_model,
                device=device,
                compute_type=compute,
                download_root=str(cfg.models / "whisper"),
                # Больше 8 потоков только мешает: на сервере со 128 ядрами 127 потоков
                # замедляли распознавание в 4.7 раза (замер 28.11.2026).
                cpu_threads=max(2, min(8, (os.cpu_count() or 4) - 1)),
                num_workers=max(1, int(os.environ.get("CS2CLIPS_WHISPER_WORKERS", "1"))),
            )
            _warmup(model)
            _MODEL = model
            _MODEL_KEY = key
            log(f"Whisper готов ({device})")
            return model
        except Exception as exc:
            last_error = exc
            warn(f"Whisper на {device} не поднялся: {type(exc).__name__}: {exc}")

    _free_gpu_slot()
    raise RuntimeError(f"не удалось загрузить Whisper: {last_error}")


# Фразы, которые Whisper «слышит» в музыке и тишине (обучен на субтитрах).
HALLUCINATIONS = (
    "субтитр",
    "продолжение следует",
    "спасибо за просмотр",
    "подписывайтесь на канал",
    "ставьте лайк",
    "редактор субтитров",
    "корректор",
    "dimatorzok",
    "amara.org",
    "благодарю за внимание",
    "до новых встреч",
    "всем пока",
    # Метки неречевых звуков из обучающих субтитров.
    "позитивная музыка",
    "динамичная музыка",
    "спокойная музыка",
    "весёлая музыка",
    "веселая музыка",
    "тревожная музыка",
    "музыкальная заставка",
    "[музыка]",
    "(музыка)",
    "♪",
    "аплодисменты",
    "смех)",
)


def _is_hallucination(text: str, prompt_words: set[str]) -> bool:
    low = text.lower()
    if any(h in low for h in HALLUCINATIONS):
        return True
    words = re.findall(r"\w+", low)
    if not words:
        return True
    # Эхо подсказки: сегмент почти целиком состоит из слов подсказки.
    if prompt_words and len(words) >= 3:
        share = sum(1 for w in words if w in prompt_words) / len(words)
        if share >= 0.6:
            return True
    return False


_BATCHED = None


def _transcribe_call(model, cfg: Config):
    """Пакетный режим faster-whisper (CS2CLIPS_WHISPER_BATCH=16) — быстрее, но ВЫКЛЮЧЕН
    по умолчанию: он отдаёт куски по ~30 с вместо фраз, и фильтр мусора выкидывает
    кусок целиком. Без переделки фильтров на уровень фраз не включать."""
    global _BATCHED
    batch = int(os.environ.get("CS2CLIPS_WHISPER_BATCH", "0"))
    if batch <= 1 or getattr(model.model, "device", "cpu") != "cuda":
        return model.transcribe
    try:
        import inspect

        from faster_whisper import BatchedInferencePipeline
    except ImportError:
        return model.transcribe
    if _BATCHED is None or _BATCHED.model is not model:
        _BATCHED = BatchedInferencePipeline(model=model)
    allowed = set(inspect.signature(_BATCHED.transcribe).parameters)

    def call(audio, **kw):
        kw = {k: v for k, v in kw.items() if k in allowed}
        return _BATCHED.transcribe(audio, batch_size=batch, **kw)

    return call


def transcribe_window(
    cfg: Config, wav_path: Path, offset: float = 0.0
) -> list[Segment]:
    """Распознаёт участок. Возвращает сегменты с абсолютными таймкодами стрима."""
    model = load_model(cfg)
    hotwords = cfg.transcribe_prompt.strip() or None
    prompt_words = set(re.findall(r"\w+", (hotwords or "").lower())) | {
        "стрим",
        "cs2",
        "русская",
        "речь",
        "сленг",
    }
    language = None if cfg.language == "auto" else cfg.language
    segments, info = _transcribe_call(model, cfg)(
        str(wav_path),
        language=language,
        task="transcribe",
        beam_size=5 if cfg.whisper_device != "cpu" else 2,
        best_of=1,
        temperature=[0.0, 0.2, 0.4],
        compression_ratio_threshold=2.2,
        log_prob_threshold=-1.0,
        # Не даём Whisper выкидывать целое 30-секундное окно из-за шума в его начале
        # (выстрелы, крики): мусор потом отсеивают наши фильтры по сегментам.
        no_speech_threshold=None,
        repetition_penalty=1.05,
        no_repeat_ngram_size=3,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 400, "speech_pad_ms": 200},
        condition_on_previous_text=False,
        hotwords=hotwords,
        word_timestamps=True,
    )
    result: list[Segment] = []
    dropped = 0
    for seg in segments:
        text = (seg.text or "").strip()
        if not text:
            continue
        # Неуверенный сегмент в тишине/музыке или зацикленный текст — мусор.
        unsure = seg.no_speech_prob > 0.6 and seg.avg_logprob < -0.7
        if (
            unsure
            or seg.avg_logprob < -1.2
            or seg.compression_ratio > 2.4
            or _is_hallucination(text, prompt_words)
        ):
            dropped += 1
            continue
        words = [
            Word(
                start=offset + w.start, end=offset + w.end, text=(w.word or "").strip()
            )
            for w in (seg.words or [])
            if (w.word or "").strip() and getattr(w, "probability", 1.0) >= 0.05
        ]
        result.append(
            Segment(
                start=offset + seg.start,
                end=offset + seg.end,
                text=text,
                words=words,
            )
        )
    extra = f", отброшено {dropped}" if dropped else ""
    log(
        f"распознано {len(result)} фраз{extra} ({offset:.0f}–{offset + info.duration:.0f} c)"
    )
    return result


def transcribe_song(cfg: Config, wav_path: Path, offset: float = 0.0) -> list[Segment]:
    """Слова песни: без отсева «не речь» (пение им часто считается), но с отсевом выдумок и зацикливания."""
    model = load_model(cfg)
    segments, _ = model.transcribe(
        str(wav_path), language=None if cfg.language == "auto" else cfg.language, beam_size=5, temperature=0.0,
        vad_filter=False, condition_on_previous_text=False, word_timestamps=True, no_repeat_ngram_size=4,
        compression_ratio_threshold=2.2, log_prob_threshold=-1.0)
    out: list[Segment] = []
    for s in segments:
        text = (s.text or "").strip()
        if not text or s.avg_logprob < -0.85 or s.compression_ratio > 2.2 or _is_hallucination(text, set()):
            continue
        words = [Word(start=offset + w.start, end=offset + w.end, text=w.word.strip()) for w in (s.words or [])
                 if w.word.strip() and w.probability >= 0.25]
        if words:
            out.append(Segment(start=words[0].start, end=words[-1].end, text=text, words=words))
    return out


def detect_language(cfg: Config, wav_path: Path) -> tuple[str, float]:
    from faster_whisper.audio import decode_audio

    res = load_model(cfg).detect_language(decode_audio(str(wav_path)))
    return str(res[0]), float(res[1])


def unload_model() -> None:
    """Освобождает видеопамять перед LLM: на 4 ГБ обе модели сразу не помещаются."""
    global _MODEL, _MODEL_KEY, _BATCHED
    if _MODEL is None:
        return
    _BATCHED = None
    _MODEL = None
    _MODEL_KEY = None
    import gc

    gc.collect()
    _free_gpu_slot()
    log("Whisper выгружен из памяти")


def plain_text(segments: list[Segment], limit: int = 1200) -> str:
    text = " ".join(s.text for s in segments).strip()
    return text[:limit]


def speech_quality(segments: list[Segment]) -> tuple[int, float]:
    """Возвращает (число слов, доля повторяющихся 4-грамм)."""
    words = [w.text.lower().strip(".,!?— ") for seg in segments for w in seg.words]
    words = [w for w in words if w]
    if len(words) < 8:
        return len(words), 0.0
    grams = [" ".join(words[i : i + 4]) for i in range(len(words) - 3)]
    if not grams:
        return len(words), 0.0
    return len(words), 1 - len(set(grams)) / len(grams)


def usable_speech(
    segments: list[Segment],
    span: float = 0.0,
    min_words: int = 10,
    max_loop: float = 0.45,
    min_wps: float = 0.0,
) -> bool:
    """Отсекает окна с рекламой, музыкой и зацикленным бредом распознавания."""
    count, loop = speech_quality(segments)
    if count < min_words or loop > max_loop:
        return False
    if span > 0 and min_wps > 0 and count / span < min_wps:
        return False
    return True


def ngrams(segments: list[Segment], size: int = 4) -> set[str]:
    words = [w for seg in segments for w in re.findall(r"\w+", seg.text.lower())]
    return {" ".join(words[i : i + size]) for i in range(len(words) - size + 1)}


# Признаки рекламы, донатов и служебных объявлений — такие окна в клипы не берём.
PROMO_MARKERS = (
    "лайк",
    "подпис",
    "донат",
    "рубл",
    "промокод",
    "ставк",
    "букмекер",
    "спонсор",
    "реклам",
    "розыгрыш",
    "ссылк",
    "описани",
    "телеграм",
    "бонус",
    "спасибо за стрим",
    "спасибо за поддерж",
    "музыкальн",
    "перерыв",
)


def promo_score(segments: list[Segment]) -> int:
    """Сколько разных признаков рекламы/доната встречается в речи."""
    text = " ".join(s.text.lower() for s in segments)
    return sum(1 for marker in PROMO_MARKERS if marker in text)
