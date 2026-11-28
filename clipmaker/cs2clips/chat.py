from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .util import log, read_json, warn, write_json


@dataclass
class ChatFeatures:
    per_sec: np.ndarray  # число сообщений в каждую секунду стрима
    total: int
    duration: float

    def score_between(self, start: float, end: float) -> float:
        lo = int(max(0, start))
        hi = int(min(len(self.per_sec), max(lo + 1, end)))
        segment = self.per_sec[lo:hi]
        if segment.size == 0:
            return 0.0
        # Интересен всплеск, а не общий фон: берём 90-й процентиль.
        return float(np.percentile(segment, 90))

    def spike_times(self, start: float, end: float) -> list[float]:
        lo = int(max(0, start))
        hi = int(min(len(self.per_sec), max(lo + 1, end)))
        segment = self.per_sec[lo:hi]
        if segment.size < 5 or segment.max() <= 0:
            return []
        threshold = float(np.mean(segment) + 2.0 * np.std(segment))
        spikes: list[float] = []
        last = -1e9
        for i, value in enumerate(segment):
            if value >= threshold and i + lo - last > 10:
                spikes.append(float(i + lo))
                last = i + lo
        return spikes


def _msg_time(msg: dict) -> tuple[float | None, bool]:
    """(время, относительное ли оно). time_in_seconds — секунды от начала стрима."""
    value = msg.get("time_in_seconds")
    if value is not None:
        try:
            return float(value), True
        except (TypeError, ValueError):
            pass
    ts = msg.get("timestamp")
    if ts is None:
        return None, False
    try:
        ts = float(ts)
    except (TypeError, ValueError):
        return None, False
    if ts > 1e15:  # микросекунды
        ts /= 1e6
    elif ts > 1e12:  # миллисекунды
        ts /= 1e3
    return ts, False


def fetch(
    url: str, duration: float, deadline: int = 240, start_ts: float | None = None
) -> ChatFeatures | None:
    """Скачивает replay чата (YouTube или Twitch VOD). None, если чата нет."""
    try:
        from chat_downloader import ChatDownloader
    except ImportError:
        warn("chat-downloader не установлен — анализ чата отключён")
        return None

    log(f"скачиваю чат {url} (лимит {deadline} с)…")
    started = time.time()
    counts = np.zeros(int(duration) + 2, dtype=np.float32)
    rel_times: list[float] = []
    abs_times: list[float] = []
    stop = threading.Event()

    def _download() -> None:
        try:
            downloader = ChatDownloader()
            generator = downloader.get_chat(
                url,
                message_groups=["messages"],
                timeout=deadline,
            )
            for msg in generator:
                if stop.is_set() or time.time() - started > deadline:
                    break
                if not isinstance(msg, dict):
                    continue
                value, relative = _msg_time(msg)
                if value is None:
                    continue
                (rel_times if relative else abs_times).append(value)
            try:
                generator.close()  # type: ignore[union-attr]
            except Exception:
                pass
        except Exception as exc:
            warn(f"чат недоступен ({type(exc).__name__}: {exc}) — продолжаю без него")

    # Сетевой запрос чата может зависнуть без ответа (так было с Twitch), а лимит
    # выше проверяется только между сообщениями. Поэтому — отдельный поток и жёсткий
    # лимит: не дождались — берём то, что успело прийти, поток бросаем.
    worker = threading.Thread(target=_download, name="chat", daemon=True)
    worker.start()
    # Если за 45 с не пришло ни одного сообщения — чата, скорее всего, не будет
    # (у Twitch так бывает часто): не ждём весь лимит впустую.
    worker.join(min(45, deadline))
    if worker.is_alive() and not (rel_times or abs_times):
        stop.set()
        warn("чат не отвечает 45 с — продолжаю без него")
        return None
    worker.join(max(0.0, deadline + 15 - (time.time() - started)))
    if worker.is_alive():
        stop.set()
        warn(f"чат не ответил за {deadline + 15} с — продолжаю с тем, что успело прийти")
    rel_times = list(rel_times)
    abs_times = list(abs_times)

    if rel_times:
        # Сообщения до начала эфира имеют отрицательное время — их просто не считаем.
        times = np.asarray([t for t in rel_times if t >= 0], dtype=np.float64)
    elif abs_times:
        base = start_ts if start_ts else min(abs_times)
        times = np.asarray(abs_times, dtype=np.float64) - base
        times = times[times >= 0]
    else:
        warn("чат пуст — анализ чата отключён")
        return None
    if times.size == 0:
        warn("в чате нет сообщений внутри эфира — анализ чата отключён")
        return None

    for t in times:
        idx = int(t)
        if 0 <= idx < len(counts):
            counts[idx] += 1.0

    covered = float(times.max()) if times.size else 0.0
    log(
        f"чат: {times.size} сообщений, покрыто {covered / 60:.0f} из {duration / 60:.0f} мин"
    )
    return ChatFeatures(per_sec=counts, total=int(times.size), duration=duration)


def cache_path(cfg_state: Path, video_id: str) -> Path:
    return (
        Path(cfg_state) / "chat" / f"{video_id}.v2.json"
    )  # v2: исправленная шкала времени


def load_or_fetch(
    state_dir: Path,
    video_id: str,
    url: str,
    duration: float,
    deadline: int = 240,
    start_ts: float | None = None,
) -> ChatFeatures | None:
    path = cache_path(state_dir, video_id)
    cached = read_json(path)
    if cached and cached.get("per_sec"):
        arr = np.asarray(cached["per_sec"], dtype=np.float32)
        return ChatFeatures(
            per_sec=arr, total=int(cached.get("total", 0)), duration=duration
        )
    features = fetch(url, duration, deadline, start_ts)
    if features is not None:
        write_json(
            path, {"per_sec": features.per_sec.tolist(), "total": features.total}
        )
    return features
