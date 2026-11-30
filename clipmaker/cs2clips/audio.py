from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .util import ffmpeg, log, warn

SR = 8000
FRAME_MS = 50


@dataclass
class AudioFeatures:
    times: np.ndarray      # центры окон, сек
    db: np.ndarray         # RMS в дБFS (сглаженный)
    z: np.ndarray          # робастный z-score громкости
    duration: float

    def score_between(self, start: float, end: float) -> float:
        mask = (self.times >= start) & (self.times <= end)
        if not mask.any():
            return 0.0
        segment = self.z[mask]
        # Смотрим на громкие пики внутри окна, а не на средний уровень:
        # тихий стрим с одним криком должен выигрывать у ровного шума.
        top = np.sort(segment)[-max(1, len(segment) // 5):]
        return float(top.mean())

    def peak_times(self, start: float, end: float, threshold: float = 1.8) -> list[float]:
        mask = (self.times >= start) & (self.times <= end)
        if not mask.any():
            return []
        t = self.times[mask]
        z = self.z[mask]
        peaks: list[float] = []
        last = -1e9
        for i in range(1, len(z) - 1):
            if z[i] >= threshold and z[i] >= z[i - 1] and z[i] >= z[i + 1] and t[i] - last > 1.5:
                peaks.append(float(t[i]))
                last = t[i]
        peaks.sort(key=lambda x: self.z_at(x), reverse=True)
        return peaks

    def z_at(self, t: float) -> float:
        if len(self.times) == 0:
            return 0.0
        idx = int(np.clip(np.searchsorted(self.times, t), 0, len(self.times) - 1))
        return float(self.z[idx])

    def quiet_point(self, t: float, radius: float = 4.0) -> float:
        """Ближайшая к t точка с минимальной громкостью — для чистого реза."""
        mask = (self.times >= t - radius) & (self.times <= t + radius)
        if not mask.any():
            return t
        idx = np.argmin(self.db[mask])
        return float(self.times[mask][idx])


def _read_envelope(path: Path, timeout: int = 3600) -> tuple[np.ndarray, np.ndarray]:
    cmd = [
        ffmpeg(), "-v", "error", "-nostdin", "-i", str(path),
        "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-",
    ]
    frame_samples = SR * FRAME_MS // 1000
    chunk_samples = SR * 60
    frames: list[float] = []
    proc = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE)
    assert proc.stdout is not None
    carry = np.zeros(0, dtype=np.int16)
    try:
        while True:
            raw = proc.stdout.read(chunk_samples * 2)
            if not raw:
                break
            data = np.frombuffer(raw, dtype=np.int16)
            if carry.size:
                data = np.concatenate([carry, data])
            usable = (data.size // frame_samples) * frame_samples
            if usable:
                block = data[:usable].astype(np.float32) / 32768.0
                block = block.reshape(-1, frame_samples)
                frames.extend(np.sqrt((block ** 2).mean(axis=1)).tolist())
            carry = data[usable:]
    finally:
        proc.stdout.close()
        err = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
        proc.wait(timeout=30)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg не смог декодировать аудио: {err[-800:]}")

    rms = np.asarray(frames, dtype=np.float32)
    if rms.size == 0:
        return np.zeros(0), np.zeros(0)
    db = 20.0 * np.log10(np.maximum(rms, 1e-6))
    return db, rms


def _smooth(values: np.ndarray, window: int = 9) -> np.ndarray:
    if values.size < window:
        return values
    kernel = np.ones(window, dtype=np.float32) / window
    return np.convolve(values, kernel, mode="same")


def analyze(path: Path) -> AudioFeatures:
    log(f"анализ громкости: {path.name}")
    db, _ = _read_envelope(path)
    if db.size == 0:
        raise RuntimeError(f"в {path.name} нет звуковой дорожки")
    db = _smooth(db, 9)
    times = (np.arange(db.size) * FRAME_MS / 1000.0) + FRAME_MS / 2000.0

    median = float(np.median(db))
    mad = float(np.median(np.abs(db - median))) or 1.0
    z = (db - median) / (1.4826 * mad)
    z = np.clip(z, -5, 12)

    duration = float(times[-1]) if times.size else 0.0
    return AudioFeatures(times=times, db=db, z=z, duration=duration)


def cut_wav(src: Path, start: float, end: float, dest: Path) -> Path:
    """Вырезает участок в отдельный wav 16 кГц — вход для Whisper."""
    start = max(0.0, start)
    length = max(0.5, end - start)
    dest.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run([
        ffmpeg(), "-v", "error", "-y", "-ss", f"{start:.3f}", "-t", f"{length:.3f}",
        "-i", str(src), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dest),
    ], capture_output=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        warn(f"не удалось вырезать аудио {start:.1f}-{end:.1f}: {proc.stderr[-400:]}")
        raise RuntimeError("ffmpeg cut failed")
    return dest


def speech_probs(path: Path, start: float, length: float) -> tuple[np.ndarray, float]:
    """Вероятность речи по Silero VAD мелким шагом: (значения, шаг в секундах)."""
    from faster_whisper.vad import get_vad_model

    proc = subprocess.run([ffmpeg(), "-v", "error", "-nostdin", "-ss", f"{max(0.0, start):.3f}", "-t", f"{length:.3f}",
                           "-i", str(path), "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], capture_output=True, timeout=120)
    data = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    data = np.pad(data, (0, (-data.size) % 512))
    if not data.size:
        return np.zeros(0, dtype=np.float32), 0.032
    return np.asarray(get_vad_model()(data)).reshape(-1), 512 / 16000


def speech_profile(path: Path, cache: Path | None = None, chunk_sec: int = 300) -> np.ndarray:
    """Доля речи в каждой секунде стрима (0..1) по Silero VAD.

    Нужна, чтобы отличать игру с комментарием от перерывов с музыкой и рекламой:
    по громкости они похожи, по наличию живой речи — нет.
    """
    if cache is not None and cache.exists():
        try:
            return np.load(cache)
        except (OSError, ValueError):
            pass
    from faster_whisper.vad import get_vad_model

    log("анализ речи по всему стриму (VAD)…")
    model = get_vad_model()
    sr = 16000
    win = 512
    cmd = [ffmpeg(), "-v", "error", "-nostdin", "-i", str(path),
           "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"]
    proc = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL)
    assert proc.stdout is not None
    per_sec: list[float] = []

    def one(raw: bytes) -> list[float]:
        """Доля речи по секундам куска. Секунды ровные: 31,25 окна на секунду, без накопления сдвига."""
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        seconds = max(1, int(np.ceil(data.size / sr)))
        data = np.pad(data, (0, (-data.size) % win))
        probs = np.asarray(model(data)).reshape(-1)
        idx = np.minimum((np.arange(probs.size) * win) // sr, seconds - 1)
        return (np.bincount(idx, probs, seconds) / np.maximum(1, np.bincount(idx, minlength=seconds))).tolist()

    # Модель однопоточная, а кусков много: считаем сразу на нескольких ядрах
    from concurrent.futures import ThreadPoolExecutor

    try:
        with ThreadPoolExecutor(max(1, min(8, (os.cpu_count() or 4) - 1))) as ex:
            jobs = []
            while raw := proc.stdout.read(sr * chunk_sec * 2):
                jobs.append(ex.submit(one, raw))
            for job in jobs:
                per_sec.extend(job.result())
    finally:
        proc.stdout.close()
        proc.wait(timeout=60)
    profile = np.asarray(per_sec, dtype=np.float32)
    if cache is not None:
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, profile)
        except OSError:
            pass
    log(f"речь есть в {float((profile > 0.5).mean()) * 100:.0f}% стрима")
    return profile
