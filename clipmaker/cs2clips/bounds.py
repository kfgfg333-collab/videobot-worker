"""Выбор смысловых границ клипа вокруг пика (LLM + эвристика)."""

from __future__ import annotations

from . import llm
from .audio import AudioFeatures
from .config import Config
from .detect import Candidate
from .transcribe import Segment
from .util import log


def _nearest_peak_idx(segs: list[Segment], peak: float) -> int:
    return min(
        range(len(segs)),
        key=lambda i: (
            max(0.0, segs[i].start - peak, peak - segs[i].end),
            abs((segs[i].start + segs[i].end) / 2.0 - peak),
        ),
    )


def _speaker_tag(speaker: str) -> str:
    return "Стример" if speaker == "streamer" else "В видео/другой"


def _format_phrases(segs: list[Segment], win_start: float) -> str:
    return "\n".join(
        f"[{i}] {max(0.0, s.start - win_start):.1f}–{max(0.0, s.end - win_start):.1f} с "
        f"{_speaker_tag(s.speaker)}: {s.text.strip()}"
        for i, s in enumerate(segs)
    )


def _try_llm_bounds(
    cfg: Config,
    segs: list[Segment],
    peak: float,
    peak_idx: int,
) -> tuple[float, float] | None:
    if not cfg.llm_enabled or len(segs) < 3:
        return None
    if segs[-1].end - segs[0].start < cfg.min_len:
        return None
    if not llm.available(cfg):
        return None

    win_start = min(segs[0].start, peak)
    numbered = _format_phrases(segs, win_start)
    data = llm.ask_bounds(
        cfg,
        numbered,
        max(0.0, peak - win_start),
        cfg.prefer_min,
        cfg.prefer_max,
        cfg.min_len,
        cfg.max_len,
        peak_idx=peak_idx,
    )
    if not data:
        return None
    start_idx = data.get("start_idx")
    end_idx = data.get("end_idx")
    if (
        not isinstance(start_idx, int)
        or isinstance(start_idx, bool)
        or not isinstance(end_idx, int)
        or isinstance(end_idx, bool)
    ):
        return None
    start_idx, end_idx = max(0, start_idx), min(len(segs) - 1, end_idx)
    if start_idx > end_idx:
        return None
    # Модель часто берёт верный эпизод, но короче или длиннее нужного — подгоняем по фразам
    while segs[end_idx].end - segs[start_idx].start > cfg.max_len and end_idx > start_idx:
        if start_idx < peak_idx and segs[end_idx].end - segs[peak_idx].start < cfg.max_len * 0.5:
            start_idx += 1
        else:
            end_idx -= 1
    while segs[end_idx].end - segs[start_idx].start < cfg.min_len and (start_idx > 0 or end_idx < len(segs) - 1):
        gap_before = segs[start_idx].start - segs[start_idx - 1].end if start_idx > 0 else 1e9
        gap_after = segs[end_idx + 1].start - segs[end_idx].end if end_idx < len(segs) - 1 else 1e9
        if gap_before <= gap_after:
            start_idx -= 1
        else:
            end_idx += 1
    start, end = segs[start_idx].start, segs[end_idx].end
    if not (cfg.min_len * 0.8 <= (end - start) <= cfg.max_len):
        return None
    return start, end


def _pause_before(segs: list[Segment], idx: int) -> float:
    return segs[0].start if idx == 0 else (segs[idx].start - segs[idx - 1].end)


def _pause_after(segs: list[Segment], idx: int) -> float:
    if idx >= len(segs) - 1:
        return float("inf")
    return segs[idx + 1].start - segs[idx].end


def _pick_start_idx(segs: list[Segment], peak: float) -> int:
    limit = peak - 20.0
    preferred_lo = peak - 45.0
    paused = [
        i
        for i, s in enumerate(segs)
        if preferred_lo <= s.start <= limit and _pause_before(segs, i) >= 0.8
    ]
    if paused:
        return paused[-1]
    earlier = [i for i, s in enumerate(segs) if s.start <= limit]
    if earlier:
        return earlier[-1]
    return 0


def _pick_end_idx(segs: list[Segment], peak: float, start_idx: int) -> int:
    target_after = peak + 30.0
    for i in range(start_idx, len(segs) - 1):
        if segs[i].end >= target_after and _pause_after(segs, i) >= 1.2:
            return i
    return len(segs) - 1


def _heuristic_bounds(
    cfg: Config,
    segs: list[Segment],
    peak: float,
    peak_idx: int,
) -> tuple[float, float]:
    start_idx = min(peak_idx, _pick_start_idx(segs, peak))
    end_idx = max(peak_idx, _pick_end_idx(segs, peak, start_idx))

    start = segs[start_idx].start
    end = segs[end_idx].end

    # Если эпизод длиннее prefer_max — подрезаем конец по границе фразы.
    if end - start > cfg.prefer_max:
        fit = [
            j
            for j in range(peak_idx, end_idx + 1)
            if cfg.prefer_min <= segs[j].end - start <= cfg.prefer_max
        ]
        if fit:
            paused_fit = [j for j in fit if _pause_after(segs, j) >= 0.6]
            end_idx = paused_fit[-1] if paused_fit else fit[-1]
            end = segs[end_idx].end
        else:
            below = [j for j in range(peak_idx, end_idx + 1) if segs[j].end - start <= cfg.prefer_max]
            if below:
                end_idx = below[-1]
                end = segs[end_idx].end
            else:
                end = start + cfg.prefer_max

    # Если эпизод короче prefer_min — пробуем добрать фразы вперёд, затем назад.
    if end - start < cfg.prefer_min:
        ext = [
            j
            for j in range(end_idx + 1, len(segs))
            if cfg.prefer_min <= segs[j].end - start <= cfg.prefer_max
        ]
        if ext:
            paused_ext = [j for j in ext if _pause_after(segs, j) >= 0.8]
            end_idx = paused_ext[0] if paused_ext else ext[0]
            end = segs[end_idx].end
        else:
            later = [j for j in range(end_idx + 1, len(segs)) if segs[j].end - start <= cfg.prefer_max]
            if later:
                end_idx = later[-1]
                end = segs[end_idx].end

    if end - start < cfg.prefer_min and start_idx > 0:
        back = [
            i
            for i in range(start_idx - 1, -1, -1)
            if cfg.prefer_min <= end - segs[i].start <= cfg.prefer_max
        ]
        if back:
            start_idx = back[0]
            start = segs[start_idx].start
        else:
            earlier = [i for i in range(start_idx - 1, -1, -1) if end - segs[i].start <= cfg.prefer_max]
            if earlier:
                start_idx = earlier[-1]
                start = segs[start_idx].start

    return start, end


def _finalize_bounds(
    cfg: Config,
    start: float,
    end: float,
    peak: float,
    audio_features: AudioFeatures | None,
) -> tuple[float, float]:
    min_bound = max(0.0, float(cfg.range_start or 0.0))
    stream_end = (
        audio_features.duration
        if audio_features is not None and audio_features.duration > 0
        else max(end, peak + cfg.min_len)
    )
    if cfg.range_end is not None and cfg.range_end < stream_end:
        stream_end = float(cfg.range_end)
    if audio_features is not None:
        start = audio_features.quiet_point(start, radius=1.5)
        end = audio_features.quiet_point(end, radius=1.5)

    start = max(min_bound, min(stream_end, start))
    end = max(start, min(stream_end, end))

    if end - start > cfg.max_len:
        end = min(stream_end, start + cfg.max_len)
        if end < peak:
            end = min(stream_end, peak + 5.0)
            start = max(min_bound, end - cfg.max_len)

    if end - start < cfg.min_len:
        end = min(stream_end, start + cfg.min_len)
        if end - start < cfg.min_len:
            start = max(min_bound, end - cfg.min_len)

    return round(start, 2), round(end, 2)


def choose_bounds(
    cfg: Config,
    cand: Candidate,
    segments: list[Segment],
    audio_features: AudioFeatures | None,
) -> tuple[float, float, str]:
    """Выбирает границы клипа вокруг пика: (start, end, 'llm' | 'heuristic')."""
    segs = sorted(
        (s for s in segments if (s.text or "").strip() and s.end > s.start),
        key=lambda s: s.start,
    )
    if not segs:
        start, end = _finalize_bounds(cfg, cand.start, cand.end, cand.peak, audio_features)
        log(f"границы {start:.0f}–{end:.0f} c ({end - start:.0f} c, heuristic)")
        return start, end, "heuristic"

    peak_idx = _nearest_peak_idx(segs, cand.peak)
    picked = _try_llm_bounds(cfg, segs, cand.peak, peak_idx)
    if picked is not None:
        start, end = picked
        source = "llm"
    else:
        start, end = _heuristic_bounds(cfg, segs, cand.peak, peak_idx)
        source = "heuristic"

    start, end = _finalize_bounds(cfg, start, end, cand.peak, audio_features)
    log(f"границы {start:.0f}–{end:.0f} c ({end - start:.0f} c, {source})")
    return start, end, source
