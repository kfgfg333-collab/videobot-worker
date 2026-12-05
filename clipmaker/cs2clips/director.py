"""Режиссёр кадра для видео с людьми (интервью, подкаст, влог).

Находит склейки, лица и говорящего (по движению губ во время речи) и отдаёт план: в какой момент какой
участок исходника показывать в вертикальном кадре. Стримы с вебкой в углу сюда не попадают (facecam.py).
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .facecam import MODEL_REL
from .util import ROOT, ffmpeg, log

DET_W = 960
DET_FPS = 10
CUT_FPS = 30
MIN_FACES = 0.45  # доля времени с лицом: меньше — это не разговор людей в кадре


@dataclass
class Shot:
    """Кадр исходника: (начало, конец) и вырезка — центр x, y и высота в пикселях исходника."""

    start: float
    end: float
    cx: float
    cy: float
    height: float
    top: float = 0.0  # лицо в исходнике: верх и подбородок (0 — лица нет)
    chin: float = 0.0


def hook_place(shots: list[Shot], out_h: int, subs_y: int, seconds: float) -> int:
    """Где поставить плашку, чтобы она не закрывала лица первых секунд: под подбородком, над головой или ниже субтитров."""
    tops, chins = [], []
    for s in shots:
        if s.start < seconds and s.chin:
            k, y0 = out_h / s.height, s.cy - s.height / 2
            tops.append((s.top - y0) * k)
            chins.append((s.chin - y0) * k)
    if not chins:
        return int(out_h * 0.2)
    below = max(chins) + 175
    if below <= subs_y - 215:
        return int(below)
    above = min(tops) - 0.35 * (max(chins) - min(tops)) - 150
    return int(above) if above >= 130 else int(subs_y + 230)


def faces_out(shots: list[Shot], out_h: int, seconds: float, offset: int = 0) -> list[tuple[float, float]]:
    """Лица первых секунд в координатах итогового кадра: (верх, низ) с запасом на волосы и подбородок."""
    out = []
    for s in shots:
        if s.start < seconds and s.chin:
            k, y0 = out_h / s.height, s.cy - s.height / 2
            top, chin = (s.top - y0) * k, (s.chin - y0) * k
            pad = 0.35 * (chin - top)
            out.append((offset + top - pad, offset + chin + 0.5 * pad))
    return out


def safe_hook_y(height: int, faces: list[tuple[float, float]], lines: int, subs_y: int | None, preferred: int,
                size: int = 96) -> int:
    """Центр плашки так, чтобы она не закрывала ни одно лицо и не налезала на субтитры."""
    half = lines * size * 0.6 + 26  # строка ~1,2 кегля, плюс поля плашки
    busy = [(a, b) for a, b in faces if b > a]
    if subs_y is not None:
        busy.append((subs_y - 70, subs_y + 70))
    lo, hi = 90 + half, height - 90 - half

    def clash(y: float) -> float:
        return sum(max(0.0, min(b, y + half) - max(a, y - half)) for a, b in busy)

    options = [float(preferred)]
    for a, b in busy:
        options += [a - 30 - half, b + 30 + half]
    options += [lo, height * 0.5, hi]
    options = [min(hi, max(lo, y)) for y in options]
    free = [y for y in options if clash(y) == 0]
    if free:
        return int(min(free, key=lambda y: abs(y - preferred)))
    return int(min(options, key=clash))


@dataclass
class DuoPlan:
    """Оба собеседника сразу: верх и низ кадра; где в склейке один человек — он на весь кадр."""

    top: list[Shot]
    bottom: list[Shot]
    single: list[Shot]
    spans: list[tuple[float, float]]  # где показываем одного (время от начала клипа)


@dataclass
class _Track:
    boxes: list[tuple[int, float, float, float, float]] = field(default_factory=list)  # (№ кадра, cx, cy, w, h)
    mouth: dict[int, float] = field(default_factory=dict)  # № кадра → движение губ
    _prev: np.ndarray | None = None
    _prev_eye: np.ndarray | None = None

    def mid(self) -> tuple[float, float, float, float]:
        a = np.array([b[1:] for b in self.boxes])
        return tuple(np.median(a, axis=0))  # type: ignore[return-value]


def _pipe(video: Path, vf: str, pix: str, size: int):
    proc = subprocess.Popen([ffmpeg(), "-v", "error", "-nostdin", "-i", str(video), "-an", "-vf", vf, "-f", "rawvideo",
                             "-pix_fmt", pix, "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdout
    try:
        while len(raw := proc.stdout.read(size)) == size:
            yield raw
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait(timeout=10)


def find_cuts(video: Path) -> list[float]:
    """Моменты склеек с точностью до кадра."""
    w, h = 96, 54
    prev, diffs = None, []
    for raw in _pipe(video, f"fps={CUT_FPS}:start_time=0,scale={w}:{h}", "gray", w * h):
        cur = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
        if prev is not None:
            # Тёмные студии: сравниваем и картинку, и относительно её яркости
            d = float(np.abs(cur - prev).mean())
            diffs.append(d / (0.5 * float(cur.mean() + prev.mean()) + 6.0))
        prev = cur
    d = np.asarray(diffs)
    cuts: list[float] = []
    for i in range(d.size):
        near = np.r_[d[max(0, i - 12):i], d[i + 1:i + 13]]
        base = float(np.median(near)) if near.size else 0.0
        if d[i] > 0.16 and d[i] > 5.0 * base + 0.03:
            t = (i + 1) / CUT_FPS
            if not cuts or t - cuts[-1] > 0.25:
                cuts.append(t)
    return cuts


def _patch(gray: np.ndarray, x: float, y: float, w: float, h: float) -> np.ndarray | None:
    x0, y0 = int(max(0, x - w / 2)), int(max(0, y - h / 2))
    x1, y1 = int(min(gray.shape[1], x + w / 2)), int(min(gray.shape[0], y + h / 2))
    if x1 - x0 < 4 or y1 - y0 < 3:
        return None
    p = cv2.resize(gray[y0:y1, x0:x1], (32, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
    return (p - p.mean()) / (p.std() + 6.0)


def _track_faces(video: Path, src_w: int, src_h: int, cuts: list[float]):
    """Лица по кадрам, собранные в дорожки внутри каждой склейки."""
    dw, dh = DET_W, int(round(DET_W * src_h / src_w / 2) * 2)
    det = cv2.FaceDetectorYN.create(str(ROOT / MODEL_REL), "", (dw, dh), score_threshold=0.62)
    k = src_w / dw
    shots: list[list[_Track]] = [[] for _ in range(len(cuts) + 1)]
    counts = [0] * (len(cuts) + 1)
    with_face = total = 0
    for n, raw in enumerate(_pipe(video, f"fps={DET_FPS}:start_time=0,scale={dw}:{dh}", "bgr24", dw * dh * 3)):
        t = n / DET_FPS
        si = int(np.searchsorted(cuts, t + 1e-6, side="right"))
        frame = np.frombuffer(raw, dtype=np.uint8).reshape(dh, dw, 3)
        _, faces = det.detect(frame)
        total += 1
        counts[si] += 1
        if faces is None:
            continue
        with_face += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        used: set[int] = set()
        for f in sorted(faces, key=lambda f: -f[2] * f[3])[:6]:
            x, y, w, h = (float(v) for v in f[:4])
            cx, cy = x + w / 2, y + h / 2
            best, bd = None, 1e9
            for i, tr in enumerate(shots[si]):
                _, lx, ly, lw, _lh = tr.boxes[-1]
                d = float(np.hypot(lx / k - cx, ly / k - cy))
                if i not in used and d < 0.9 * max(w, lw / k) and d < bd:
                    best, bd = i, d
            if best is None:
                shots[si].append(_Track())
                best = len(shots[si]) - 1
            used.add(best)
            tr = shots[si][best]
            tr.boxes.append((n, cx * k, cy * k, w * k, h * k))
            mx, my = float(f[10] + f[12]) / 2, float(f[11] + f[13]) / 2
            ex, ey = float(f[4] + f[6]) / 2, float(f[5] + f[7]) / 2
            mouth, eye = _patch(gray, mx, my + 0.04 * h, 0.62 * w, 0.36 * h), _patch(gray, ex, ey, 0.8 * w, 0.3 * h)
            if mouth is not None and tr._prev is not None and eye is not None and tr._prev_eye is not None \
                    and len(tr.boxes) > 1 and tr.boxes[-2][0] >= n - 2:
                # Движение губ за вычетом движения всей головы
                tr.mouth[n] = float(np.abs(mouth - tr._prev).mean()) - 0.6 * float(np.abs(eye - tr._prev_eye).mean())
            tr._prev, tr._prev_eye = mouth, eye
    return shots, counts, with_face / max(1, total), total


def _phrases(words, duration: float) -> list[tuple[float, float]]:
    """Реплики: слова подряд, паузы до 0,45 с; длинные делим, чтобы успеть переключиться."""
    out: list[list[float]] = []
    for w in sorted(words, key=lambda w: w.start):
        if out and w.start - out[-1][1] < 0.45 and w.end - out[-1][0] < 3.2:
            out[-1][1] = max(out[-1][1], w.end)
        else:
            out.append([w.start, max(w.end, w.start + 0.1)])
    return [(a, min(b, duration)) for a, b in out]


def plan(video: Path, src_w: int, src_h: int, words, trim: float, duration: float, aspect: float) -> list[Shot] | None:
    """План кадра для отрезка [trim, trim + duration] исходника. None — людей в кадре нет, кадр по центру.

    words — слова клипа (время от начала клипа); aspect — ширина/высота итогового кадра.
    Время в плане — от начала клипа (до вырезки пауз).
    """
    cuts = find_cuts(video)
    tracks, counts, share, total = _track_faces(video, src_w, src_h, cuts)
    if share < MIN_FACES or not total:
        log(f"людей в кадре мало ({share:.0%}) — кадр по центру")
        return None
    phrases = [(a + trim, b + trim) for a, b in _phrases(words, duration)]
    bounds = [0.0, *cuts, 1e9]
    full_w = min(src_w, src_h * aspect)
    out: list[Shot] = []
    last_side = 0.5
    switches = 0
    for si, shot_tracks in enumerate(tracks):
        s0, s1 = max(bounds[si], trim), min(bounds[si + 1], trim + duration)
        if s1 - s0 < 0.02:
            continue
        good = [t for t in shot_tracks if len(t.boxes) >= max(2, 0.25 * counts[si])]
        if good:
            big = max(t.mid()[3] for t in good)
            good = [t for t in good if t.mid()[3] >= 0.45 * big]
            good = sorted(good, key=lambda t: -len(t.boxes) * t.mid()[3])[:4]
        if not good:
            out.append(Shot(s0, s1, src_w / 2, src_h / 2, src_h))
            continue

        def frame_of(tr: _Track) -> tuple[float, float, float, float, float]:
            cx, cy, _w, h = tr.mid()
            # Лицо не мельче примерно 1/6 кадра; сильнее 0,62 высоты не режем — будет мыло
            height = float(np.clip(h * 6.0, 0.62 * src_h, src_h))
            return cx, cy + 0.13 * height, height, cy - h / 2, cy + h / 2

        if len(good) == 1:
            out.append(Shot(s0, s1, *frame_of(good[0])))
            last_side = good[0].mid()[0] / src_w
            continue
        xs = [t.mid()[0] for t in good]
        widest = max(t.mid()[2] for t in good)
        if max(xs) - min(xs) + 1.5 * widest <= full_w * 0.95:  # оба помещаются в вертикальный кадр
            out.append(Shot(s0, s1, (max(xs) + min(xs)) / 2, src_h / 2, src_h,
                            min(t.mid()[1] - t.mid()[3] / 2 for t in good), max(t.mid()[1] + t.mid()[3] / 2 for t in good)))
            last_side = (max(xs) + min(xs)) / 2 / src_w
            continue
        # Несколько человек далеко друг от друга: на каждой реплике — тот, у кого двигаются губы
        cur = min(good, key=lambda t: abs(t.mid()[0] / src_w - last_side)) if out else None
        base = {id(t): float(np.median(list(t.mouth.values()) or [0.0])) for t in good}
        spread = float(np.median([v for t in good for v in map(abs, t.mouth.values())] or [0.1])) + 0.02
        marks: list[tuple[float, _Track]] = []
        for a, b in phrases:
            if b <= s0 or a >= s1:
                continue
            lo, hi = int(max(a, s0) * DET_FPS), int(min(b, s1) * DET_FPS) + 1
            score = {}
            for t in good:
                v = [m - 0.5 * base[id(t)] for n, m in t.mouth.items() if lo <= n <= hi]
                score[id(t)] = float(np.mean(v)) if len(v) >= 3 else -1.0
            best = max(good, key=lambda t: score[id(t)])
            if cur is None or (best is not cur and score[id(best)] > score[id(cur)] + 0.22 * spread):
                cur = best
                marks.append((max(s0, a - 0.12), best))
        if cur is None:
            cur = max(good, key=lambda t: t.mid()[3])
        if not marks or marks[0][0] > s0 + 0.01:
            first = marks[0][1] if marks and marks[0][0] - s0 < 1.0 else (
                min(good, key=lambda t: abs(t.mid()[0] / src_w - last_side)) if marks and out else cur)
            marks = [(s0, first)] + [m for m in marks if m[0] - s0 >= 1.0 or m[1] is not first]
        # Переключения чаще раза в 1,2 с дёргают глаз
        steady: list[tuple[float, _Track]] = []
        for t0, tr in marks:
            if steady and steady[-1][1] is tr:
                continue
            if steady and t0 - steady[-1][0] < 1.2 and t0 > s0 + 0.01:
                steady[-1] = (steady[-1][0], tr)
                if len(steady) > 1 and steady[-2][1] is tr:
                    steady.pop()
                continue
            steady.append((t0, tr))
        for i, (t0, tr) in enumerate(steady):
            t1 = steady[i + 1][0] if i + 1 < len(steady) else s1
            out.append(Shot(t0, t1, *frame_of(tr)))
        switches += len(steady) - 1
        last_side = steady[-1][1].mid()[0] / src_w
    shots = [Shot(s.start - trim, s.end - trim, *_fit(s, src_w, src_h, aspect), s.top, s.chin) for s in out]
    log(f"кадр по людям: склеек {len(cuts)}, планов {len(shots)}, переключений на говорящего {switches}")
    return shots


def plan_duo(video: Path, src_w: int, src_h: int, trim: float, duration: float, out_w: int, out_h: int) -> DuoPlan | None:
    """План «оба в кадре»: в каждой склейке два главных лица — левое сверху, правое снизу. None — двоих нет."""
    cuts = find_cuts(video)
    tracks, counts, share, total = _track_faces(video, src_w, src_h, cuts)
    if share < MIN_FACES or not total:
        return None
    half = out_h // 2
    a_half, a_full = out_w / half, out_w / out_h
    bounds = [0.0, *cuts, 1e9]
    top, bottom, single, spans = [], [], [], []
    pairs = 0

    def frame(tr: _Track, mult: float, src_part: float) -> tuple[float, float, float, float, float]:
        cx, cy, _w, h = tr.mid()
        height = float(np.clip(h * mult, src_part * src_h, src_h))
        return cx, cy + 0.08 * height, height, cy - h / 2, cy + h / 2

    for si, shot_tracks in enumerate(tracks):
        s0, s1 = max(bounds[si], trim), min(bounds[si + 1], trim + duration)
        if s1 - s0 < 0.02:
            continue
        good = [t for t in shot_tracks if len(t.boxes) >= max(2, 0.25 * counts[si])]
        if good:
            big = max(t.mid()[3] for t in good)
            good = sorted([t for t in good if t.mid()[3] >= 0.45 * big], key=lambda t: -len(t.boxes) * t.mid()[3])
        if len(good) >= 2:
            a, b = sorted(good[:2], key=lambda t: t.mid()[0])
            pairs += 1
            ta, tb = Shot(s0, s1, *frame(a, 3.4, 0.3)), Shot(s0, s1, *frame(b, 3.4, 0.3))
            top.append(Shot(s0, s1, *_fit(ta, src_w, src_h, a_half), ta.top, ta.chin))
            bottom.append(Shot(s0, s1, *_fit(tb, src_w, src_h, a_half), tb.top, tb.chin))
            sg = Shot(s0, s1, *frame(a, 6.0, 0.62))
        else:
            sg = Shot(s0, s1, *frame(good[0], 6.0, 0.62)) if good else Shot(s0, s1, src_w / 2, src_h / 2, src_h)
            spans.append((s0 - trim, s1 - trim))
            fill = Shot(s0, s1, *_fit(sg, src_w, src_h, a_half))
            top.append(fill)
            bottom.append(fill)
        single.append(Shot(s0, s1, *_fit(sg, src_w, src_h, a_full), sg.top, sg.chin))
    if not pairs:
        log("оба в кадре: двух людей одновременно нет — обычный кадр")
        return None
    shift = lambda xs: [Shot(s.start - trim, s.end - trim, s.cx, s.cy, s.height, s.top, s.chin) for s in xs]  # noqa: E731
    log(f"оба в кадре: склеек с двумя людьми {pairs}, с одним {len(spans)}")
    return DuoPlan(shift(top), shift(bottom), shift(single), spans)


def _fit(s: Shot, src_w: int, src_h: int, aspect: float) -> tuple[float, float, float]:
    """Вырезка целиком внутри исходника."""
    h = min(s.height, src_h, src_w / aspect)
    w = h * aspect
    return (float(np.clip(s.cx, w / 2, src_w - w / 2)), float(np.clip(s.cy, h / 2, src_h - h / 2)), float(h))


def align(shots: list[Shot], joints: list[float], cuts: list[float]) -> list[Shot]:
    """Переключение на говорящего рядом со стыком вырезанной паузы — ровно на стык: два скачка подряд режут глаз."""
    shots = [s for s in shots if s.end - s.start > 0.02]
    for a, b in zip(shots, shots[1:]):
        t = a.end
        if any(abs(t - c) < 0.02 for c in cuts):
            continue  # настоящая склейка исходника: двигать нельзя
        near = [j for j in joints + cuts if abs(j - t) < 0.25]
        if near:
            a.end = b.start = min(near, key=lambda j: abs(j - t))
    out: list[Shot] = []
    for s in shots:
        if out and out[-1].end - out[-1].start < 0.4 and all(abs(out[-1].end - c) > 0.02 for c in cuts):
            s.start = out.pop().start  # план в пару кадров перед переключением — сразу показываем следующего
        out.append(s)
    return [s for s in out if s.end - s.start > 0.02]
