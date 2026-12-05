"""Поиск веб-камеры стримера на видео для split-раскладки (верх — вебка, низ — игра)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

cv2.setNumThreads(min(8, os.cpu_count() or 8))  # см. __init__.py: сотни потоков на больших серверах

from .util import ROOT, log, warn

MODEL_REL = Path("models") / "face" / "face_detection_yunet_2023mar.onnx"


@dataclass
class FaceCam:
    kind: Literal["overlay", "fullcam"]
    box: tuple[int, int, int, int]
    face: tuple[int, int, int, int]
    src_w: int
    src_h: int
    second: "FaceCam | None" = None  # вторая вебка (два стримера + игра)


def _sample_frames(
    video: Path, samples: int
) -> tuple[list[np.ndarray], int, int]:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return [], 0, 0
    try:
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frames: list[np.ndarray] = []
        if total > 0:
            count = min(samples, total)
            indices = [int((i + 0.5) * total / count) for i in range(count)]
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, min(total - 1, max(0, idx)))
                ok, frame = cap.read()
                if ok and frame is not None:
                    frames.append(frame)
        else:
            while len(frames) < samples:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                frames.append(frame)
        if frames and (src_w <= 0 or src_h <= 0):
            src_h, src_w = frames[0].shape[:2]
        return frames, src_w, src_h
    finally:
        cap.release()


def _detect_faces(
    frames: list[np.ndarray], model_path: Path, src_w: int, src_h: int
) -> tuple[list[tuple[float, float, float, float]], list[np.ndarray], list]:
    detector = cv2.FaceDetectorYN.create(
        str(model_path), "", (src_w, src_h), score_threshold=0.7
    )
    # Все лица всех кадров, сгруппированные по месту: вебка — лицо, которое стоит на месте почти в каждом кадре.
    # Раньше брали самое крупное лицо кадра: при двух вебках оно прыгало между ними, и «вебка» усреднялась в пустоту.
    groups: list[list[tuple[int, tuple[float, float, float, float]]]] = []
    min_side = 0.025 * src_h
    for n, frame in enumerate(frames):
        h, w = frame.shape[:2]
        detector.setInputSize((w, h))
        _, faces = detector.detect(frame)
        for f in faces if faces is not None else []:
            box = (float(f[0]), float(f[1]), float(f[2]), float(f[3]))
            if min(box[2], box[3]) < min_side:
                continue
            cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
            for g in groups:
                gx = float(np.median([b[0] + b[2] / 2 for _, b in g]))
                gy = float(np.median([b[1] + b[3] / 2 for _, b in g]))
                gw = float(np.median([b[2] for _, b in g]))
                if abs(cx - gx) <= 1.2 * gw and abs(cy - gy) <= 1.2 * gw and all(k != n for k, _ in g):
                    g.append((n, box))
                    break
            else:
                groups.append([(n, box)])
    groups.sort(key=lambda g: (len(g), float(np.median([b[2] for _, b in g]))), reverse=True)
    pairs = [[(frames[n], b) for n, b in g] for g in groups]
    if not groups:
        return [], [], []
    main = sorted(groups[0], key=lambda x: x[0])
    return [b for _, b in main], [frames[n] for n, _ in main], pairs


def _find_edge(strip: np.ndarray, axis: int, motion: np.ndarray | None = None,
               outside_after: bool = True) -> int | None:
    """Ищет прямую кромку — границу вебки — по среднему профилю вдоль axis.

    Кандидаты — самые сильные кромки (>= 3x средней силы, заметная часть линии
    выше среднего). Если передана карта движения motion (того же размера, что strip),
    кромка принимается, только если снаружи от неё картинка заметно подвижнее, чем
    внутри: снаружи вебки — игра, внутри — неподвижная комната. Так кромки внутри
    комнаты (дверной проём, край кресла) не принимаются за границу вебки.
    outside_after: «снаружи» — со стороны больших индексов (правая/нижняя граница).
    """
    if strip.size == 0:
        return None
    profile = strip.mean(axis=axis)
    if profile.size == 0:
        return None
    mean_val = float(profile.mean())
    if mean_val <= 1e-6:
        return None
    band = 24
    for idx in np.argsort(profile)[::-1][:8]:
        idx = int(idx)
        if float(profile[idx]) < 3.0 * mean_val:
            break
        line = strip[:, idx] if axis == 0 else strip[idx, :]
        if float((line > mean_val).mean()) < 0.45:
            continue
        if motion is None:
            return idx
        n = profile.size
        lo, hi = max(0, idx - band), min(n, idx + band + 1)
        if axis == 0:
            before, after = motion[:, lo:max(lo, idx - 3)], motion[:, min(hi, idx + 4):hi]
        else:
            before, after = motion[lo:max(lo, idx - 3), :], motion[min(hi, idx + 4):hi, :]
        if before.size == 0 or after.size == 0:
            continue
        inside, outside = (before, after) if outside_after else (after, before)
        if float(outside.mean()) > 1.5 * float(inside.mean()) + 3.0:
            return idx
    return None


def _valid_box(
    box: tuple[int, int, int, int],
    face: tuple[int, int, int, int],
    src_w: int,
    src_h: int,
) -> bool:
    bx, by, bw, bh = box
    fx, fy, fw, fh = face
    if bw <= 0 or bh <= 0:
        return False
    if bx > fx or by > fy or bx + bw < fx + fw or by + bh < fy + fh:
        return False
    aspect = bw / bh
    if not 0.7 <= aspect <= 2.6:
        return False
    return (bw * bh) <= 0.45 * (src_w * src_h)


def _fallback_box(
    face: tuple[int, int, int, int], src_w: int, src_h: int
) -> tuple[int, int, int, int]:
    fx, fy, fw, fh = face
    bw = min(src_w, max(fw, int(round(3.2 * fw))))
    bh = min(src_h, max(fh, int(round(bw * 9 / 16))))
    fcx = fx + fw / 2.0
    fcy = fy + fh / 2.0
    bx = max(0, min(src_w - bw, int(round(fcx - bw / 2.0))))
    by = max(0, min(src_h - bh, int(round(fcy - bh / 2.0))))
    return bx, by, bw, bh


def _find_overlay_box(
    frames: list[np.ndarray],
    face: tuple[int, int, int, int],
    src_w: int,
    src_h: int,
) -> tuple[int, int, int, int]:
    fx, fy, fw, fh = face
    med = np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)
    gray = cv2.cvtColor(med, cv2.COLOR_BGR2GRAY)
    sx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    sy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    # Карта движения: разброс яркости пикселя по кадрам. Игра двигается, комната — нет.
    grays = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]).astype(np.float32)
    motion = grays.std(axis=0)

    y0 = max(0, fy - 2 * fh)
    y1 = min(src_h, fy + 3 * fh)

    rx0 = min(src_w, fx + fw)
    rx1 = min(src_w, fx + fw + 6 * fw)
    r_idx = _find_edge(sx[y0:y1, rx0:rx1], 0, motion[y0:y1, rx0:rx1], outside_after=True)
    right = (rx0 + r_idx - 3) if r_idx is not None else src_w

    lx0 = max(0, fx - 6 * fw)
    lx1 = max(0, fx)
    l_idx = _find_edge(sx[y0:y1, lx0:lx1], 0, motion[y0:y1, lx0:lx1], outside_after=False)
    left = (lx0 + l_idx + 3) if l_idx is not None else 0

    x0 = max(0, min(src_w, left))
    x1 = max(x0, min(src_w, right))

    by0 = min(src_h, fy + fh)
    by1 = min(src_h, fy + fh + 6 * fh)
    b_idx = _find_edge(sy[by0:by1, x0:x1], 1, motion[by0:by1, x0:x1], outside_after=True)
    bottom = (by0 + b_idx - 3) if b_idx is not None else src_h

    ty0 = max(0, fy - 6 * fh)
    ty1 = max(0, fy)
    t_idx = _find_edge(sy[ty0:ty1, x0:x1], 1, motion[ty0:ty1, x0:x1], outside_after=False)
    top = (ty0 + t_idx + 3) if t_idx is not None else 0

    box = (left, top, right - left, bottom - top)
    if _valid_box(box, face, src_w, src_h):
        return box
    return _fallback_box(face, src_w, src_h)


def _main_face_cluster(
    detected: list[tuple[float, float, float, float]],
    face_frames: list[np.ndarray],
    src_h: int,
) -> tuple[list[tuple[float, float, float, float]], list[np.ndarray]]:
    """Оставляет только лица стримера: отбрасывает крошечные «лица» из интерфейса
    игры (иконки, аватарки доната) и лица далеко от основной группы (персонажи игры).
    Кадры с ложными лицами нельзя пускать в расчёт границ вебки: если вебка в них
    выключена, «граница» находится внутри неё."""
    min_side = 0.025 * src_h
    pairs = [(d, f) for d, f in zip(detected, face_frames) if min(d[2], d[3]) >= min_side]
    if not pairs:
        return [], []
    cx = float(np.median([d[0] + d[2] / 2 for d, _ in pairs]))
    cy = float(np.median([d[1] + d[3] / 2 for d, _ in pairs]))
    mw = float(np.median([d[2] for d, _ in pairs]))
    kept = [
        (d, f) for d, f in pairs
        if abs(d[0] + d[2] / 2 - cx) <= 1.5 * mw and abs(d[1] + d[3] / 2 - cy) <= 1.5 * mw
        and 0.5 * mw <= d[2] <= 2.0 * mw
    ]
    return [d for d, _ in kept], [f for _, f in kept]


def _looks_overlay(box, frames, face_frames, face, src_w: int, src_h: int) -> bool:
    """Вебка стримера — окошко у края кадра, вокруг которого картинка живёт сама по себе (игра, видео).

    В интервью лицо тоже бывает небольшим, но фон вокруг него стоит, а при склейке меняется весь кадр.
    """
    bx, by, bw, bh = box
    near_x = min(bx, src_w - bx - bw) <= 0.05 * src_w
    near_y = min(by, src_h - by - bh) <= 0.06 * src_h
    if not (near_x and near_y or (near_x or near_y) and bw * bh < 0.10 * src_w * src_h):
        return False
    small = [cv2.resize(f, (320, 180), interpolation=cv2.INTER_AREA) for f in face_frames]
    grays = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in small]).astype(np.float32)
    motion = grays.std(axis=0)
    kx, ky = 320 / src_w, 180 / src_h
    x0, y0, x1, y1 = int(bx * kx), int(by * ky), int((bx + bw) * kx), int((by + bh) * ky)
    mask = np.zeros_like(motion, dtype=bool)
    mask[max(0, y0):y1, max(0, x0):x1] = True
    if mask.all() or not mask.any():
        return False
    inside, outside = float(np.median(motion[mask])), float(np.median(motion[~mask]))
    # Комната за стримером стоит на месте во всех кадрах, а остальной экран меняется
    return outside > 1.6 * inside + 1.0


def detect_facecam(video: Path, samples: int = 20) -> FaceCam | None:
    """Ищет веб-камеру (overlay или fullcam) по кадрам видео."""
    model_path = ROOT / MODEL_REL
    if not model_path.exists():
        warn(f"модель поиска лиц не найдена: {model_path}")
        return None

    frames, src_w, src_h = _sample_frames(Path(video), max(1, samples))
    if not frames or src_w <= 0 or src_h <= 0:
        log("вебка не найдена — обычная раскладка")
        return None

    detected, face_frames, groups = _detect_faces(frames, model_path, src_w, src_h)
    detected, face_frames = _main_face_cluster(detected, face_frames, src_h)
    if len(detected) * 4 < len(frames):
        log("вебка не найдена — обычная раскладка")
        return None

    fx, fy, fw, fh = (
        int(round(float(np.median([d[i] for d in detected])))) for i in range(4)
    )
    fx = max(0, min(src_w - 1, fx))
    fy = max(0, min(src_h - 1, fy))
    fw = max(1, min(src_w - fx, fw))
    fh = max(1, min(src_h - fy, fh))
    face = (fx, fy, fw, fh)

    if (fw * fh) > 0.06 * (src_w * src_h):
        box = (0, 0, src_w, src_h)
        log(f"вебка: fullcam {box}")
        return FaceCam(kind="fullcam", box=box, face=face, src_w=src_w, src_h=src_h)

    box = _find_overlay_box(face_frames, face, src_w, src_h)
    if not _looks_overlay(box, frames, face_frames, face, src_w, src_h):
        # Частое лицо оказалось персонажем игры — вебка может быть следующей по частоте группой
        found = None
        for g in groups[1:4]:
            if len(g) * 4 < len(frames):
                break
            fr = [f for f, _ in g]
            gface = tuple(int(round(float(np.median([b[i] for _, b in g])))) for i in range(4))
            gbox = _find_overlay_box(fr, gface, src_w, src_h)  # type: ignore[arg-type]
            if _looks_overlay(gbox, frames, fr, gface, src_w, src_h):
                found = (gbox, gface)
                break
        if found is None:
            log("лицо есть, но это не вебка в углу (люди в кадре)")
            return None
        box, face = found
    log(f"вебка: overlay {box}")
    cam = FaceCam(kind="overlay", box=box, face=face, src_w=src_w, src_h=src_h)  # type: ignore[arg-type]
    try:
        cam.second = _second_cam(frames, groups, cam)
    except Exception as exc:  # noqa: BLE001 — одна вебка тоже хорошо
        warn(f"поиск второй вебки не удался ({type(exc).__name__}: {exc})")
    return cam


def _second_cam(frames: list[np.ndarray], groups: list, main: FaceCam) -> FaceCam | None:
    """Вторая вебка: ещё одно лицо того же размера в своём окошке, которое есть почти во всех кадрах."""
    src_w, src_h = main.src_w, main.src_h
    bx, by, bw, bh = main.box
    mf = main.face
    # Перебираем все группы лиц: персонаж игры тоже бывает частым, но он не в окошке у края и не стоит на месте
    for g in groups[1:6]:
        found = [b for _, b in g]
        with_face = [f for f, _ in g]
        if len(found) < max(3, 0.3 * len(frames)):
            continue
        med = [float(np.median([d[i] for d in found])) for i in range(4)]
        cx, cy = med[0] + med[2] / 2, med[1] + med[3] / 2
        if bx - 0.2 * bw <= cx <= bx + 1.2 * bw and by - 0.2 * bh <= cy <= by + 1.2 * bh:
            continue  # это та же первая вебка
        if not (0.5 * mf[2] <= med[2] <= 2.0 * mf[2]):
            continue  # слишком мелкое или крупное лицо — аватарка или игра, а не человек в вебке
        if np.median([abs(d[0] - med[0]) + abs(d[1] - med[1]) for d in found]) > 0.6 * med[2]:
            continue  # лицо гуляет по кадру — персонаж, а не вебка
        face = tuple(int(round(v)) for v in med)
        box = _find_overlay_box(with_face, face, src_w, src_h)  # type: ignore[arg-type]
        ix = max(0, min(bx + bw, box[0] + box[2]) - max(bx, box[0]))
        iy = max(0, min(by + bh, box[1] + box[3]) - max(by, box[1]))
        if ix * iy > 0.25 * min(bw * bh, box[2] * box[3]):
            continue
        if not _looks_overlay(box, frames, with_face, face, src_w, src_h):
            continue
        log(f"вторая вебка: {box}")
        return FaceCam(kind="overlay", box=box, face=face, src_w=src_w, src_h=src_h)  # type: ignore[arg-type]
    return None


def _merge_short_segments(
    raw: list[tuple[float, float, bool]], min_len: float = 2.0
) -> list[tuple[float, float, bool]]:
    segs = list(raw)
    while len(segs) > 1:
        short_idx = -1
        short_len = min_len
        for idx, (s, e, _) in enumerate(segs):
            seg_len = e - s
            if seg_len < short_len:
                short_len = seg_len
                short_idx = idx
        if short_idx < 0:
            break
        s, e, _ = segs[short_idx]
        if short_idx == 0:
            _, ne, nv = segs[1]
            segs = [(s, ne, nv), *segs[2:]]
        elif short_idx == len(segs) - 1:
            ps, _, pv = segs[-2]
            segs = [*segs[:-2], (ps, e, pv)]
        else:
            ps, _, pv = segs[short_idx - 1]
            _, ne, nv = segs[short_idx + 1]
            if pv == nv:
                segs = [*segs[: short_idx - 1], (ps, ne, pv), *segs[short_idx + 2 :]]
            elif (segs[short_idx - 1][1] - ps) >= (ne - segs[short_idx + 1][0]):
                segs = [*segs[: short_idx - 1], (ps, e, pv), *segs[short_idx + 1 :]]
            else:
                segs = [*segs[:short_idx], (s, ne, nv), *segs[short_idx + 2 :]]
    return [(round(s, 3), round(e, 3), on) for s, e, on in segs]


def cam_timeline(
    video: Path, cam: FaceCam, step: float = 1.0
) -> list[tuple[float, float, bool]]:
    """Строит интервалы присутствия лица в области вебки: (начало, конец, вебка_есть)."""
    model_path = ROOT / MODEL_REL
    if not model_path.exists():
        warn(f"модель поиска лиц не найдена: {model_path}")
        return []

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return []

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0:
            fps = 30.0
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or cam.src_w or 0)
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or cam.src_h or 0)
        if src_w <= 0 or src_h <= 0:
            return []

        bx, by, bw, bh = cam.box
        pad_x = int(round(bw * 0.15))
        pad_y = int(round(bh * 0.15))
        x0 = max(0, bx - pad_x)
        y0 = max(0, by - pad_y)
        x1 = min(src_w, bx + bw + pad_x)
        y1 = min(src_h, by + bh + pad_y)
        roi_w, roi_h = x1 - x0, y1 - y0
        if roi_w <= 0 or roi_h <= 0:
            return []

        detector = cv2.FaceDetectorYN.create(
            str(model_path), "", (roi_w, roi_h), score_threshold=0.6
        )

        step = max(0.1, float(step))
        frame_idx = 0
        next_t = 0.0
        samples: list[tuple[float, bool]] = []
        while cap.grab():
            t = frame_idx / fps
            if t + 1e-6 >= next_t:
                ok, frame = cap.retrieve()
                if ok and frame is not None:
                    roi = np.ascontiguousarray(frame[y0:y1, x0:x1])
                    rh, rw = roi.shape[:2]
                    detector.setInputSize((rw, rh))
                    _, faces = detector.detect(roi)
                    has_face = faces is not None and len(faces) > 0
                    samples.append((t, has_face))
                next_t += step
            frame_idx += 1
        duration = frame_idx / fps
    finally:
        cap.release()

    if not samples or duration <= 0:
        return []

    vals = [v for _, v in samples]
    n = len(vals)
    if n >= 3:
        smoothed = [
            vals[i] if (i == 0 or i == n - 1) else (sum(vals[i - 1 : i + 2]) >= 2)
            for i in range(n)
        ]
    else:
        smoothed = vals

    raw: list[tuple[float, float, bool]] = []
    start_t = 0.0
    cur = smoothed[0]
    for i in range(1, n):
        if smoothed[i] != cur:
            end_t = samples[i][0]
            raw.append((start_t, end_t, cur))
            start_t = end_t
            cur = smoothed[i]
    raw.append((start_t, duration, cur))

    return _merge_short_segments(raw, min_len=2.0)


def trim_timeline(
    timeline: list[tuple[float, float, bool]],
    trim_start: float,
    duration: float,
) -> list[tuple[float, float, bool]]:
    """Сдвигает интервалы на -trim_start и обрезает до [0, duration]."""
    out: list[tuple[float, float, bool]] = []
    for s, e, on in timeline:
        ns = max(0.0, s - trim_start)
        ne = min(duration, e - trim_start)
        if ne - ns > 1e-6:
            if out and out[-1][2] == on and abs(out[-1][1] - ns) < 1e-6:
                out[-1] = (out[-1][0], round(ne, 3), on)
            else:
                out.append((round(ns, 3), round(ne, 3), on))
    return out


def cam_share(
    timeline: list[tuple[float, float, bool]] | None, duration: float
) -> float:
    """Доля времени (0..1) с включённой вебкой на отрезке [0, duration]."""
    if not timeline or duration <= 0:
        return 0.0
    on_dur = sum(max(0.0, e - s) for s, e, on in timeline if on)
    return max(0.0, min(1.0, on_dur / duration))
