"""Диаризация речи (отделение голоса стримера от чужих видео/гостей)."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

from .ingest import download_section
from .transcribe import Segment, Word
from .util import ROOT, ffmpeg, log, warn

SR = 16000
FRAME_LEN = 400    # 25 мс при 16 кГц
FRAME_SHIFT = 160  # 10 мс при 16 кГц
N_FFT = 512
NUM_MELS = 80
LOW_FREQ = 20.0
HIGH_FREQ = 7600.0
PREEMPH = 0.97

MIN_EMBED_SEC = 1.0
MAX_SEG_SEC = 8.0
DEFAULT_THRESHOLD = 0.45
DEFAULT_MODEL_PATH = ROOT / "models" / "speaker" / "voxceleb_resnet34_LM.onnx"
FACE_MODEL_PATH = ROOT / "models" / "face" / "face_detection_yunet_2023mar.onnx"
LIP_RATIO_MIN = 1.25
LIP_MIN_SPEECH_SEC = 8.0

_SESSION = None
_SESSION_PATH: Path | None = None


def _build_mel_filterbank() -> np.ndarray:
    def hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
        return 1127.0 * np.log1p(np.asarray(hz, dtype=np.float64) / 700.0)

    low_mel = float(hz_to_mel(LOW_FREQ))
    high_mel = float(hz_to_mel(HIGH_FREQ))
    mel_pts = np.linspace(low_mel, high_mel, NUM_MELS + 2)
    fft_freqs = np.arange(N_FFT // 2 + 1, dtype=np.float64) * (SR / N_FFT)
    fft_mels = np.asarray(hz_to_mel(fft_freqs), dtype=np.float64)
    fb = np.zeros((NUM_MELS, N_FFT // 2 + 1), dtype=np.float64)
    for m in range(NUM_MELS):
        left, center, right = mel_pts[m], mel_pts[m + 1], mel_pts[m + 2]
        up = (fft_mels - left) / (center - left)
        down = (right - fft_mels) / (right - center)
        fb[m] = np.maximum(0.0, np.minimum(up, down))
    return fb


_MEL_FB = _build_mel_filterbank()
_POVEY = np.power(
    0.5
    - 0.5
    * np.cos(
        2.0 * np.pi * np.arange(FRAME_LEN, dtype=np.float64) / (FRAME_LEN - 1)
    ),
    0.85,
)


def _kaldi_fbank(audio: np.ndarray) -> np.ndarray:
    """Kaldi-совместимый 80-канальный fbank + CMN по высказыванию."""
    x = np.asarray(audio, dtype=np.float64)
    if x.size < FRAME_LEN:
        return np.zeros((0, NUM_MELS), dtype=np.float32)
    n_frames = 1 + (x.size - FRAME_LEN) // FRAME_SHIFT
    stride = x.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        x, shape=(n_frames, FRAME_LEN), strides=(stride * FRAME_SHIFT, stride)
    ).copy()
    frames -= frames.mean(axis=1, keepdims=True)
    frames[:, 1:] -= PREEMPH * frames[:, :-1]
    frames[:, 0] *= 1.0 - PREEMPH
    frames *= _POVEY
    spec = np.fft.rfft(frames, n=N_FFT, axis=1)
    power = spec.real**2 + spec.imag**2
    mel = power @ _MEL_FB.T
    feats = np.log(np.maximum(mel, 1e-10)).astype(np.float32)
    feats -= feats.mean(axis=0, keepdims=True)
    return feats


def _get_session(model_path: Path | None = None):
    global _SESSION, _SESSION_PATH
    path = (model_path or DEFAULT_MODEL_PATH).resolve()
    if _SESSION is not None and _SESSION_PATH == path:
        return _SESSION
    if not path.exists():
        raise FileNotFoundError(f"не найдена модель спикеров: {path}")
    import onnxruntime as ort

    # На серверах с 64-128 ядрами onnxruntime по умолчанию берёт поток на ядро:
    # маленькая модель тонет в синхронизации потоков (в разы медленнее, чем на 8).
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, min(8, os.cpu_count() or 4))
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    _SESSION = sess
    _SESSION_PATH = path
    return sess


def embed(
    audio_16k_float32: np.ndarray,
    start: float,
    end: float,
    *,
    model_path: Path | None = None,
) -> np.ndarray | None:
    """Возвращает L2-нормированный эмбеддинг (256,) для отрезка >= 1.0 с, иначе None."""
    if end - start < MIN_EMBED_SEC:
        return None
    s = max(0, int(round(start * SR)))
    e = min(audio_16k_float32.size, int(round(end * SR)))
    if e - s < SR:
        return None
    feats = _kaldi_fbank(audio_16k_float32[s:e])
    if feats.shape[0] < 10:
        return None
    sess = _get_session(model_path)
    outputs = sess.run(["embs"], {"feats": feats[None, :, :]})
    vec = np.asarray(outputs[0], dtype=np.float32)[0]
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        return None
    return (vec / norm).astype(np.float32)


def _load_audio_16k(path: Path) -> np.ndarray:
    """Читает аудио 16 кГц моно float32 (wav напрямую, остальное — через ffmpeg)."""
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as wf:
                if (
                    wf.getnchannels() == 1
                    and wf.getframerate() == SR
                    and wf.getsampwidth() == 2
                ):
                    raw = wf.readframes(wf.getnframes())
                    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        except wave.Error:
            pass

    proc = subprocess.run(
        [
            ffmpeg(),
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(SR),
            "-f",
            "s16le",
            "-",
        ],
        capture_output=True,
    )
    if proc.returncode != 0:
        err = (proc.stderr or b"").decode("utf-8", "replace")[-400:]
        raise RuntimeError(f"ffmpeg не смог декодировать {path.name}: {err}")
    return np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def _split_long_segment(seg: Segment, max_dur: float = MAX_SEG_SEC) -> list[Segment]:
    """Режет сегмент > 8 с на куски по паузам между словами, чтобы не смешать голоса."""
    if seg.end - seg.start <= max_dur or len(seg.words) < 2:
        return [seg]

    def split_words(ws: list[Word]) -> list[list[Word]]:
        if len(ws) < 2 or ws[-1].end - ws[0].start <= max_dur:
            return [ws]
        total_start = ws[0].start
        total_end = ws[-1].end
        mid = 0.5 * (total_start + total_end)
        best_i: int | None = None
        best_score = (-1.0, -1e18)
        for i in range(len(ws) - 1):
            d1 = ws[i].end - total_start
            d2 = total_end - ws[i + 1].start
            if d1 < MIN_EMBED_SEC or d2 < MIN_EMBED_SEC:
                continue
            gap = max(0.0, ws[i + 1].start - ws[i].end)
            score = (round(gap, 3), -abs(ws[i].end - mid))
            if score > best_score:
                best_score = score
                best_i = i
        if best_i is None:
            best_i = len(ws) // 2 - 1
        return split_words(ws[: best_i + 1]) + split_words(ws[best_i + 1 :])

    chunks = split_words(seg.words)
    return [
        Segment(
            start=ch[0].start,
            end=ch[-1].end,
            text=" ".join(w.text for w in ch),
            words=ch,
            speaker=seg.speaker,
        )
        for ch in chunks
    ]


def _agglomerative_cosine(embs: np.ndarray, threshold: float) -> list[int]:
    """Агломеративная кластеризация (centroid linkage) по косинусной близости."""
    n = embs.shape[0]
    if n == 0:
        return []
    if n == 1:
        return [0]

    sums = embs.astype(np.float64).copy()
    cents = sums / np.maximum(np.linalg.norm(sums, axis=1, keepdims=True), 1e-12)
    members: dict[int, list[int]] = {i: [i] for i in range(n)}
    alive = np.ones(n, dtype=bool)

    # Матрица близости считается один раз; после слияния обновляется только строка
    # и столбец нового кластера (раньше — вся матрица на каждом шаге: минуты на 1000+ фраз).
    # Мёртвые кластеры = -inf, поэтому порядок слияний тот же, что у полного пересчёта.
    sim = cents @ cents.T
    np.fill_diagonal(sim, -np.inf)
    for _ in range(n - 1):
        flat = int(np.argmax(sim))
        a, b = divmod(flat, n)
        best_sim = float(sim[a, b])
        if best_sim < threshold:
            break
        if a > b:
            a, b = b, a
        sums[a] = sums[a] + sums[b]
        cents[a] = sums[a] / max(float(np.linalg.norm(sums[a])), 1e-12)
        members[a].extend(members[b])
        del members[b]
        alive[b] = False
        sim[b, :] = -np.inf
        sim[:, b] = -np.inf
        row = cents @ cents[a]
        row[~alive] = -np.inf
        row[a] = -np.inf
        sim[a, :] = row
        sim[:, a] = row

    labels = [0] * n
    for cid, key in enumerate(sorted(members)):
        for idx in members[key]:
            labels[idx] = cid
    return labels


def _mark_all_streamer(segments: list[Segment]) -> list[Segment]:
    for seg in segments:
        seg.speaker = "streamer"
        for w in seg.words:
            w.speaker = "streamer"
    return segments


def _assign_nearest(chunks: list[Segment], labels: list[str | None]) -> None:
    labeled_idx = [i for i, lbl in enumerate(labels) if lbl is not None]
    for i, seg in enumerate(chunks):
        lbl = labels[i]
        if lbl is None:
            if not labeled_idx:
                lbl = "streamer"
            else:
                seg_mid = 0.5 * (seg.start + seg.end)
                nearest = min(
                    labeled_idx,
                    key=lambda j: (
                        max(0.0, seg.start - chunks[j].end, chunks[j].start - seg.end),
                        abs(0.5 * (chunks[j].start + chunks[j].end) - seg_mid),
                    ),
                )
                lbl = labels[nearest] or "streamer"
        seg.speaker = lbl
        for w in seg.words:
            w.speaker = lbl


def _find_webcam_face(
    video: Path, model_path: Path, samples: int = 16
) -> tuple[int, int, int, int, int, int] | None:
    """Находит устойчивую область лица вебки (кластер в наибольшем числе кадров)."""
    import cv2

    from . import facecam

    frames, src_w, src_h = facecam._sample_frames(video, max(4, samples))
    if not frames or src_w <= 0 or src_h <= 0:
        return None

    det = cv2.FaceDetectorYN.create(
        str(model_path), "", (src_w, src_h), score_threshold=0.6
    )
    min_side = 0.025 * src_h
    per_frame: list[list[tuple[float, float, float, float]]] = []
    for fr in frames:
        _, faces = det.detect(fr)
        fl: list[tuple[float, float, float, float]] = []
        if faces is not None:
            for f in faces:
                fw, fh = float(f[2]), float(f[3])
                if min(fw, fh) >= min_side:
                    fl.append((float(f[0]), float(f[1]), fw, fh))
        per_frame.append(fl)

    all_faces = [d for fl in per_frame for d in fl]
    if not all_faces:
        return None

    # На стримах-реакциях в центре экрана бывают крупные лица из ролика,
    # поэтому берём пространственный кластер, встречающийся на максимуме кадров.
    best_cluster: list[tuple[float, float, float, float]] = []
    best_hits = 0
    for ref in all_faces:
        rcx, rcy, rw = ref[0] + ref[2] / 2.0, ref[1] + ref[3] / 2.0, ref[2]
        hits = 0
        members: list[tuple[float, float, float, float]] = []
        for fl in per_frame:
            matched = [
                d
                for d in fl
                if abs(d[0] + d[2] / 2.0 - rcx) <= 1.5 * rw
                and abs(d[1] + d[3] / 2.0 - rcy) <= 1.5 * rw
                and 0.5 * rw <= d[2] <= 2.0 * rw
            ]
            if matched:
                hits += 1
                members.append(
                    min(
                        matched,
                        key=lambda d: (d[0] + d[2] / 2.0 - rcx) ** 2
                        + (d[1] + d[3] / 2.0 - rcy) ** 2,
                    )
                )
        if hits > best_hits or (hits == best_hits and len(members) > len(best_cluster)):
            best_hits = hits
            best_cluster = members

    if best_hits * 3 < len(frames) or not best_cluster:
        return None

    fx = max(0, min(src_w - 1, int(round(float(np.median([d[0] for d in best_cluster]))))))
    fy = max(0, min(src_h - 1, int(round(float(np.median([d[1] for d in best_cluster]))))))
    fw = max(1, min(src_w - fx, int(round(float(np.median([d[2] for d in best_cluster]))))))
    fh = max(1, min(src_h - fy, int(round(float(np.median([d[3] for d in best_cluster]))))))
    return fx, fy, fw, fh, src_w, src_h


def _lip_motion_series(
    video: Path,
    face_info: tuple[int, int, int, int, int, int],
    model_path: Path,
    sample_fps: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Возвращает (times, smoothed_motion) по 10 кадр/с для области рта (48x32)."""
    import cv2

    fx, fy, fw, fh, src_w, src_h = face_info
    pad = int(round(max(fw, fh) * 1.5))
    rx0, ry0 = max(0, fx - pad), max(0, fy - pad)
    rx1, ry1 = min(src_w, fx + fw + pad), min(src_h, fy + fh + pad)
    rw, rh = rx1 - rx0, ry1 - ry0
    if rw <= 4 or rh <= 4:
        return np.zeros(0), np.zeros(0)

    scale = (
        min(3, max(2, int(round(64 / max(1, min(fw, fh))))))
        if min(fw, fh) < 48
        else 1
    )
    det_w, det_h = rw * scale, rh * scale
    det = cv2.FaceDetectorYN.create(
        str(model_path), "", (det_w, det_h), score_threshold=0.55
    )
    rel_cx = (fx + fw / 2.0 - rx0) * scale
    rel_cy = (fy + fh / 2.0 - ry0) * scale

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return np.zeros(0), np.zeros(0)

    times: list[float] = []
    diffs: list[float] = []
    prev_mouth: np.ndarray | None = None
    step = 1.0 / max(1.0, sample_fps)
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0:
            fps = 30.0
        frame_idx = 0
        next_t = 0.0
        while cap.grab():
            t = frame_idx / fps
            if t + 1e-6 >= next_t:
                ok, frame = cap.retrieve()
                if ok and frame is not None:
                    roi = frame[ry0:ry1, rx0:rx1]
                    if scale > 1:
                        roi = cv2.resize(roi, (det_w, det_h), interpolation=cv2.INTER_CUBIC)
                    _, faces = det.detect(np.ascontiguousarray(roi))
                    if faces is not None and len(faces) > 0:
                        f = min(
                            faces,
                            key=lambda d: (float(d[0]) + float(d[2]) / 2.0 - rel_cx) ** 2
                            + (float(d[1]) + float(d[3]) / 2.0 - rel_cy) ** 2,
                        )
                        bx, by, bw, bh = float(f[0]), float(f[1]), float(f[2]), float(f[3])
                        # Нижние 45% лица, с отсечением фона по краям и центрированием яркости
                        # против мерцания света от экрана.
                        mx0 = max(0, int(round(bx + 0.15 * bw)))
                        mx1 = min(det_w, int(round(bx + 0.85 * bw)))
                        my0 = max(0, int(round(by + 0.55 * bh)))
                        my1 = min(det_h, int(round(by + 0.95 * bh)))
                        if mx1 > mx0 + 3 and my1 > my0 + 3:
                            gray = cv2.cvtColor(roi[my0:my1, mx0:mx1], cv2.COLOR_BGR2GRAY)
                            mouth = cv2.resize(
                                gray, (48, 32), interpolation=cv2.INTER_AREA
                            ).astype(np.float32)
                            mouth -= mouth.mean()
                            if prev_mouth is not None:
                                diffs.append(float(np.mean(np.abs(mouth - prev_mouth))))
                                times.append(t)
                            prev_mouth = mouth
                        else:
                            prev_mouth = None
                    else:
                        prev_mouth = None
                next_t += step
            frame_idx += 1
    finally:
        cap.release()

    t_arr = np.asarray(times, dtype=np.float64)
    d_arr = np.asarray(diffs, dtype=np.float64)
    if d_arr.size >= 3:
        d_arr = np.convolve(d_arr, np.ones(3, dtype=np.float64) / 3.0, mode="same")
    return t_arr, d_arr


def _pick_lip_candidates(
    embedded: list[tuple[int, int, float, np.ndarray]],
    clusters: list[int],
    max_cands: int = 2,
) -> list[int]:
    """Выбирает 1–2 окна, где звучит больше всего речи сразу нескольких кластеров."""
    per_cand: dict[int, dict[int, float]] = {}
    for (cand_idx, _, dur, _), cl in zip(embedded, clusters):
        by_cl = per_cand.setdefault(cand_idx, {})
        by_cl[cl] = by_cl.get(cl, 0.0) + dur

    scored: list[tuple[float, float, int]] = []
    for cand_idx, by_cl in per_cand.items():
        if len(by_cl) < 2:
            continue
        durs = sorted(by_cl.values(), reverse=True)
        scored.append((durs[1], durs[0] + durs[1], cand_idx))
    scored.sort(reverse=True)
    return [cand_idx for _, _, cand_idx in scored[:max_cands]]


def _resolve_streamer_by_lip(
    windows: list[tuple[int, Path, float, list[Segment]]],
    split_map: dict[int, list[Segment]],
    embedded: list[tuple[int, int, float, np.ndarray]],
    clusters: list[int],
    *,
    stream_url: str | None = None,
    video_paths: dict[int, Path] | None = None,
    work_dir: Path | None = None,
) -> int | None:
    """Определяет кластер стримера по движению рта на вебке; None — если не вышло."""
    if not FACE_MODEL_PATH.exists():
        return None
    if not stream_url and not video_paths:
        return None

    picked = _pick_lip_candidates(embedded, clusters, max_cands=2)
    if not picked:
        return None

    win_by_cand = {cand_idx: (offset, segs) for cand_idx, _, offset, segs in windows}
    segs_by_cand: dict[int, list[tuple[Segment, int]]] = {}
    for (cand_idx, pos, _, _), cl in zip(embedded, clusters):
        if cand_idx in picked:
            segs_by_cand.setdefault(cand_idx, []).append((split_map[cand_idx][pos], cl))

    lip_samples: dict[int, list[float]] = {}
    exclusive_dur: dict[int, float] = {}
    saw_webcam = False
    tmp_dir: Path | None = None

    try:
        if stream_url and not video_paths:
            base = work_dir or (ROOT / "work" / "_lip_tmp")
            base.mkdir(parents=True, exist_ok=True)
            tmp_dir = Path(tempfile.mkdtemp(prefix="lip_", dir=str(base)))

        # Куски видео для проверки рта качаем одновременно (раньше — по очереди, ~1 мин каждый).
        jobs: dict[int, tuple[float, float]] = {}
        for cand_idx in picked:
            offset, orig_segs = win_by_cand[cand_idx]
            chunks = split_map.get(cand_idx) or orig_segs
            if chunks and not (video_paths and cand_idx in video_paths) and stream_url and tmp_dir:
                lo = min([offset, *(s.start for s in chunks)])
                # 80 секунд хватает, чтобы понять, чей рот двигается; весь кусок качался минуту-две
                hi = max(lo + 5.0, *(s.end for s in chunks))
                if hi - lo > 80:
                    starts = [s.start for s in chunks]
                    lo = max(starts, key=lambda t: sum(min(s.end, t + 80) - s.start for s in chunks if t <= s.start < t + 80))
                    lo, hi = lo, min(hi, lo + 80)
                jobs[cand_idx] = (lo, hi)
        downloaded: dict[int, Path | None] = {}
        if jobs:
            from concurrent.futures import ThreadPoolExecutor

            def _dl(item: tuple[int, tuple[float, float]]) -> tuple[int, Path | None]:
                idx, (lo, hi) = item
                try:
                    return idx, download_section(
                        stream_url, lo, hi, tmp_dir / f"c_{idx:02d}", max_height=360, video_only=True
                    )
                except Exception as exc:  # noqa: BLE001 — без этого окна просто меньше данных
                    warn(f"кусок видео для проверки рта не скачался ({type(exc).__name__}: {exc})")
                    return idx, None

            with ThreadPoolExecutor(len(jobs)) as ex:
                downloaded = dict(ex.map(_dl, jobs.items()))

        for cand_idx in picked:
            offset, orig_segs = win_by_cand[cand_idx]
            chunks = split_map.get(cand_idx) or orig_segs
            if not chunks:
                continue
            vpath: Path | None = None
            if video_paths and cand_idx in video_paths:
                vpath = video_paths[cand_idx]
            elif cand_idx in jobs:
                vpath = downloaded.get(cand_idx)
                offset = jobs[cand_idx][0]
            if vpath is None or not vpath.exists():
                continue

            face_info = _find_webcam_face(vpath, FACE_MODEL_PATH)
            if face_info is None:
                continue
            saw_webcam = True

            t_arr, d_arr = _lip_motion_series(vpath, face_info, FACE_MODEL_PATH)
            if t_arr.size == 0:
                continue
            abs_t = t_arr + offset
            cand_items = segs_by_cand.get(cand_idx, [])
            if not cand_items:
                continue

            # Для каждого кадра учитываем только интервалы, где говорит ровно один кластер.
            cl_masks: dict[int, np.ndarray] = {}
            for seg, cl in cand_items:
                mask = (abs_t >= seg.start) & (abs_t <= seg.end)
                if cl in cl_masks:
                    cl_masks[cl] |= mask
                else:
                    cl_masks[cl] = mask
            if not cl_masks:
                continue

            active_count = np.zeros(abs_t.shape, dtype=np.int32)
            for m in cl_masks.values():
                active_count += m.astype(np.int32)

            for cl, m in cl_masks.items():
                only_m = m & (active_count == 1)
                if only_m.any():
                    lip_samples.setdefault(cl, []).extend(d_arr[only_m].tolist())
                    exclusive_dur[cl] = exclusive_dur.get(cl, 0.0) + float(only_m.sum()) * 0.1
    except Exception as exc:
        warn(f"проверка вебки для диаризации не удалась ({type(exc).__name__}: {exc})")
        return None
    finally:
        if tmp_dir is not None and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)

    if not saw_webcam:
        log("вебка не найдена — по движению рта не определить — запасное правило")
        return None

    # Считаем средний сигнал для кластеров с достаточной речью в просмотренных окнах.
    eligible = [
        (float(np.mean(vals)), exclusive_dur.get(cl, 0.0), cl)
        for cl, vals in lip_samples.items()
        if vals and exclusive_dur.get(cl, 0.0) >= 3.0
    ]
    eligible.sort(reverse=True)
    if eligible:
        log(
            "движение рта по кластерам: "
            + ", ".join(f"кл.{cl}={m:.2f} ({d:.0f}с)" for m, d, cl in eligible)
        )
    if len(eligible) < 2:
        log("по движению рта не определить — запасное правило")
        return None

    m1, dur1, best_cl = eligible[0]
    m2, _, _ = eligible[1]
    if dur1 < LIP_MIN_SPEECH_SEC or (m2 > 1e-6 and (m1 / m2) < LIP_RATIO_MIN) or m1 <= 0:
        log("по движению рта не определить — запасное правило")
        return None

    log(f"стример по движению рта: кластер {best_cl} (рот {m1:.2f} против {m2:.2f})")
    return best_cl


def diarize_stream(
    windows: list[tuple[int, Path, float, list[Segment]]],
    *,
    model_path: Path | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    stream_url: str | None = None,
    video_paths: dict[int, Path] | None = None,
    work_dir: Path | None = None,
) -> dict[int, list[Segment]]:
    """Диаризует все окна стрима вместе; стример — по движению рта или по числу окон."""
    result: dict[int, list[Segment]] = {
        cand_idx: segs for cand_idx, _, _, segs in windows
    }
    if not windows:
        return result

    path = model_path or DEFAULT_MODEL_PATH
    if not path.exists():
        warn(f"модель спикеров не найдена ({path}) — все реплики помечены как streamer")
        for segs in result.values():
            _mark_all_streamer(segs)
        return result

    try:
        _get_session(path)
        split_map: dict[int, list[Segment]] = {}
        # (cand_idx, seg_pos_in_cand, duration, emb)
        embedded: list[tuple[int, int, float, np.ndarray]] = []
        raw_labels: dict[int, list[str | None]] = {}

        for cand_idx, wav_path, offset, segs in windows:
            chunks = [c for seg in segs for c in _split_long_segment(seg)]
            split_map[cand_idx] = chunks
            raw_labels[cand_idx] = [None] * len(chunks)
            if not chunks:
                continue
            audio = _load_audio_16k(wav_path)
            for pos, ch in enumerate(chunks):
                emb = embed(audio, ch.start - offset, ch.end - offset, model_path=path)
                if emb is not None:
                    embedded.append((cand_idx, pos, max(0.0, ch.end - ch.start), emb))

        if not embedded:
            for chunks in split_map.values():
                _mark_all_streamer(chunks)
            return split_map

        embs = np.stack([item[3] for item in embedded], axis=0)
        clusters = _agglomerative_cosine(embs, threshold)

        cands_per_cluster: dict[int, set[int]] = {}
        dur_per_cluster: dict[int, float] = {}
        for (cand_idx, _, dur, _), cl in zip(embedded, clusters):
            cands_per_cluster.setdefault(cl, set()).add(cand_idx)
            dur_per_cluster[cl] = dur_per_cluster.get(cl, 0.0) + dur

        streamer_cl: int | None = None
        if len(cands_per_cluster) == 1:
            streamer_cl = next(iter(cands_per_cluster))
        elif stream_url or video_paths:
            streamer_cl = _resolve_streamer_by_lip(
                windows,
                split_map,
                embedded,
                clusters,
                stream_url=stream_url,
                video_paths=video_paths,
                work_dir=work_dir,
            )

        if streamer_cl is None:
            streamer_cl = max(
                cands_per_cluster,
                key=lambda cl: (len(cands_per_cluster[cl]), dur_per_cluster[cl]),
            )

        # Чужой голос (диктор ролика, гость) звучит долго. Крошечные «кластеры» на весь
        # стрим — это обычно выкрики/шёпот самого стримера в шуме игры: не выкидываем
        # их из субтитров, считаем стримером.
        min_other = 6.0
        for (cand_idx, pos, _, _), cl in zip(embedded, clusters):
            is_streamer = cl == streamer_cl or dur_per_cluster.get(cl, 0.0) < min_other
            raw_labels[cand_idx][pos] = "streamer" if is_streamer else "other"

        total_chunks = 0
        streamer_chunks = 0
        for cand_idx, chunks in split_map.items():
            _assign_nearest(chunks, raw_labels[cand_idx])
            total_chunks += len(chunks)
            streamer_chunks += sum(1 for c in chunks if c.speaker == "streamer")

        log(
            f"диаризация: {len(cands_per_cluster)} голосов, стример в "
            f"{len(cands_per_cluster[streamer_cl])}/{len(windows)} окнах "
            f"({streamer_chunks}/{total_chunks} фраз)"
        )
        return split_map
    except Exception as exc:
        warn(
            f"диаризация не удалась ({type(exc).__name__}: {exc}) — все реплики помечены как streamer"
        )
        for segs in result.values():
            _mark_all_streamer(segs)
        return result


def diarize(
    wav_path: Path | str,
    segments: list[Segment],
    offset: float = 0.0,
    *,
    model_path: Path | None = None,
    threshold: float = DEFAULT_THRESHOLD,
) -> list[Segment]:
    """Размечает спикеров ('streamer' | 'other') в одном фрагменте и возвращает сегменты."""
    p = Path(wav_path)
    video_exts = {".mp4", ".mkv", ".webm", ".mov", ".avi"}
    video_paths = {0: p} if p.suffix.lower() in video_exts else None
    updated = diarize_stream(
        [(0, p, offset, segments)],
        model_path=model_path,
        threshold=threshold,
        video_paths=video_paths,
    )[0]
    segments[:] = updated
    return segments
