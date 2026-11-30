"""Вырезка пустоты: какие куски клипа оставить и как после этого сдвинулось время."""

from __future__ import annotations

from dataclasses import dataclass

from .transcribe import Word

# (пауза от, запас после слова, запас перед словом) в секундах
PACES = {"normal": (0.70, 0.18, 0.14), "tight": (0.42, 0.10, 0.08)}
LOUD_Z = 1.6  # громче — в паузе что-то происходит (смех, крик, игра): не режем
# Больше этой доли не вырезаем: речи мало, это момент «на картинке». Тогда режем только паузы подлиннее
MAX_CUT = {"normal": 0.7, "tight": 0.85}
FPS = 30


def _snap(t: float) -> float:
    return round(t * FPS) / FPS


@dataclass
class TimeMap:
    """Оставленные куски исходника и пересчёт времени исходника во время клипа."""

    pieces: list[tuple[float, float]]
    speed: float = 1.0

    @property
    def duration(self) -> float:
        return sum(b - a for a, b in self.pieces) / self.speed

    def at(self, t: float) -> float:
        done = 0.0
        for a, b in self.pieces:
            if t < a:
                break
            done += min(t, b) - a
        return done / self.speed

    def kept(self, t: float) -> bool:
        return any(a <= t < b for a, b in self.pieces)

    def words(self, words: list[Word]) -> list[Word]:
        out = []
        for w in words:
            s, e = self.at(w.start), self.at(w.end)
            if e - s >= 0.03:
                out.append(Word(start=s, end=e, text=w.text, speaker=w.speaker))
        return out

    def timeline(self, tl: list[tuple[float, float, bool]] | None):
        if not tl:
            return tl
        out = [(self.at(s), self.at(e), on) for s, e, on in tl]
        return [(s, e, on) for s, e, on in out if e - s > 0.02] or tl


def _word_end(w: Word) -> float:
    # Whisper любит растянуть последнее слово на всю паузу
    return min(w.end, w.start + 0.45 + 0.07 * len(w.text))


def _subtract(pieces, drops):
    for lo, hi in drops:
        nxt = []
        for a, b in pieces:
            if hi <= a or lo >= b:
                nxt.append((a, b))
                continue
            if lo > a:
                nxt.append((a, lo))
            if hi < b:
                nxt.append((hi, b))
        pieces = nxt
    return pieces


def build(
    words: list[Word],
    duration: float,
    pace: str = "normal",
    loud=None,
    drops: list[tuple[float, float]] | None = None,
    speed: float = 1.0,
    scene_cuts: list[float] | None = None,
) -> TimeMap:
    """words — слова клипа (время от начала клипа); loud(a, b) -> True, если в паузе громко;
    drops — куски, которые попросил убрать клиент."""
    whole = [(0.0, duration)]
    pieces = whole
    spoken = sorted((w for w in words if w.end > w.start), key=lambda w: w.start)
    if pace in PACES and spoken:
        gap_min, after, before = PACES[pace]
        for factor in (1.0, 2.0, 4.0, 8.0):
            cuts = []
            prev = 0.0
            for w in spoken + [None]:
                nxt = w.start if w else duration
                lead = prev == 0.0
                if nxt - prev > gap_min * factor and not (loud and loud(prev + 0.25, nxt - 0.1)):
                    lo = prev if lead else prev + after
                    hi = nxt - before if w else min(duration, prev + 0.6)
                    if w is None:
                        lo, hi = prev + 0.6, duration
                    if hi - lo > 0.2:
                        cuts.append((lo, hi))
                if w:
                    prev = max(prev, _word_end(w))
            left = _subtract(whole, cuts)
            if duration - sum(b - a for a, b in left) <= duration * MAX_CUT[pace]:
                pieces = left
                break
    pieces = _subtract(pieces, drops or [])
    # Обрывок прошлого плана в пару кадров на стыке — заметный рывок: доводим рез до самой склейки
    for c in scene_cuts or []:
        pieces = [(c if 0 < c - a <= 0.15 and a > 0 else a, c if 0 < b - c <= 0.2 and b < duration else b) for a, b in pieces]
        pieces = [(a, b) for a, b in pieces if b > a]
    snapped = [(_snap(a), _snap(b)) for a, b in pieces]
    merged: list[tuple[float, float]] = []
    for a, b in snapped:
        if merged and a - merged[-1][1] < 2.5 / FPS:
            merged[-1] = (merged[-1][0], b)
        elif b - a >= 0.2:
            merged.append((a, b))
    merged = [(a, min(b, duration)) for a, b in merged if min(b, duration) - a >= 0.2]
    return TimeMap(merged or whole, max(0.5, min(2.0, speed)))
