from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .audio import AudioFeatures
from .chat import ChatFeatures
from .config import Config
from .util import log


@dataclass
class Candidate:
    start: float
    end: float
    peak: float
    score: float
    audio_score: float
    chat_score: float
    speech: float = 1.0
    heat: float = 0.0
    why: str = ""
    by_text: bool = False  # найден по смыслу, а не по громкости
    index: int = -1
    forced: bool = False  # момент назвал клиент (таймкод или фраза) — не отсеиваем, делаем первым

    @property
    def length(self) -> float:
        return self.end - self.start

    def describe(self) -> str:
        return (f"{self.start:7.1f}-{self.end:7.1f} ({self.length:4.1f}s) "
                f"score={self.score:5.2f} audio={self.audio_score:5.2f} chat={self.chat_score:5.2f} "
                f"речь={self.speech:4.2f}")


def _robust_norm(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    if mad < 1e-6:
        span = float(values.max() - values.min()) or 1.0
        return (values - values.min()) / span
    return np.clip((values - median) / (1.4826 * mad), -2, 6) / 6.0


def _speech_ratio(speech: np.ndarray | None, start: float, end: float) -> float:
    if speech is None or speech.size == 0:
        return 1.0
    lo, hi = int(max(0, start)), int(min(speech.size, max(start + 1, end)))
    seg = speech[lo:hi]
    return float((seg > 0.5).mean()) if seg.size else 0.0


def find_candidates(cfg: Config, audio: AudioFeatures, chat: ChatFeatures | None,
                    duration: float, speech: np.ndarray | None = None,
                    heat: np.ndarray | None = None) -> list[Candidate]:
    window = cfg.window
    hop = cfg.hop
    if duration < window * 1.5:
        log("стрим короче окна анализа — кандидатов нет")
        return []

    centers = np.arange(window / 2, max(window / 2 + 1, duration - window / 2), hop)
    audio_raw = np.array([audio.score_between(c - window / 2, c + window / 2) for c in centers])
    audio_norm = _robust_norm(audio_raw)

    if chat is not None and chat.total > 0:
        chat_raw = np.array([chat.score_between(c - window / 2, c + window / 2) for c in centers])
        chat_norm = _robust_norm(chat_raw)
    else:
        chat_norm = np.zeros_like(audio_norm)

    # Что зрители YouTube пересматривают чаще всего — самый честный сигнал интересного места
    if heat is not None and heat.size and float(heat.max()) > 0:
        heat_raw = np.array([float(heat[int(max(0, c - 20)):int(max(1, c + 20))].max(initial=0.0)) for c in centers])
        heat_norm = _robust_norm(heat_raw)
    else:
        heat_norm = np.zeros_like(audio_norm)

    score = cfg.audio_weight * audio_norm + cfg.chat_weight * chat_norm + cfg.heat_weight * heat_norm

    # Живая речь: в игре стример/комментаторы говорят, в перерывах — музыка и реклама.
    # Окна почти без речи не берём совсем, мало речи — штрафуем.
    speech_ok = speech is not None and speech.size and float((speech > 0.5).mean()) > 0.1
    if speech_ok:
        ratios = np.array([_speech_ratio(speech, c - window / 2, c + window / 2) for c in centers])
        factor = np.clip((ratios - cfg.min_speech) / max(0.05, 0.45 - cfg.min_speech), 0.0, 1.0)
        score = np.where(ratios < cfg.min_speech, -1.0, score * (0.4 + 0.6 * factor))
        dropped = int((ratios < cfg.min_speech).sum())
        if dropped:
            log(f"окон без живой речи (перерывы, музыка): {dropped} из {len(centers)} — исключены")
    else:
        ratios = np.ones(len(centers))
    # Лёгкий штраф за края стрима: там обычно разминка и прощание.
    score = score - 0.02 * np.abs(np.arange(len(score)) - len(score) / 2) / max(1, len(score))
    # Приводим к 0..1 относительно лучшего окна: абсолютный уровень шума
    # у разных стримов разный, интересен именно рейтинг внутри стрима.
    peak_score = float(score.max()) if score.size else 0.0
    if peak_score > 1e-6:
        score = score / peak_score

    # Локальные максимумы с подавлением немаксимумов.
    order = np.argsort(score)[::-1]
    picked: list[int] = []
    for idx in order:
        if score[idx] <= 0.05:
            break
        if all(abs(centers[idx] - centers[j]) >= cfg.min_gap for j in picked):
            picked.append(int(idx))
        if len(picked) >= cfg.candidates:
            break

    candidates: list[Candidate] = []
    for idx in picked:
        center = float(centers[idx])
        start = center - cfg.target_len * 0.45
        end = start + cfg.target_len

        start = max(0.0, start)
        end = min(duration, max(end, start + cfg.min_len))
        if end - start > cfg.max_len:
            end = start + cfg.max_len

        # Чистый рез: подтягиваем границы к тихим участкам.
        start = max(0.0, audio.quiet_point(start, radius=2.5))
        end = min(duration, audio.quiet_point(end, radius=2.0))
        if end - start < cfg.min_len:
            end = min(duration, start + cfg.min_len)
        if end - start > cfg.max_len:
            end = start + cfg.max_len

        candidates.append(Candidate(
            start=round(start, 2),
            end=round(end, 2),
            peak=round(center, 2),
            score=round(float(score[idx]), 3),
            audio_score=round(float(audio_norm[idx]), 3),
            chat_score=round(float(chat_norm[idx]), 3),
            speech=round(float(ratios[idx]), 2),
            heat=round(float(heat_norm[idx]), 3),
            index=len(candidates),
        ))

    candidates.sort(key=lambda c: c.start)
    log(f"кандидатов найдено: {len(candidates)}")
    for cand in candidates:
        log("  " + cand.describe())
    return candidates


def heat_profile(heatmap: list[tuple[float, float, float]], duration: float) -> np.ndarray:
    """Посекундный интерес зрителей. Начало видео не считаем: его пересматривают все."""
    arr = np.zeros(int(duration) + 1, dtype=np.float32)
    for s, e, v in heatmap:
        if s < max(45.0, duration * 0.015):
            continue
        arr[int(s):int(e) + 1] = np.maximum(arr[int(s):int(e) + 1], v)
    return arr


def pick_spread(candidates: list[Candidate], limit: int, min_gap: float) -> list[Candidate]:
    """Берёт лучшие моменты, но не по три подряд из одной минуты."""
    chosen: list[Candidate] = []
    for cand in sorted(candidates, key=lambda c: c.score, reverse=True):
        if any(abs(cand.start - other.start) < min_gap for other in chosen):
            continue
        chosen.append(cand)
        if len(chosen) >= limit:
            break
    chosen.sort(key=lambda c: c.start)
    return chosen
