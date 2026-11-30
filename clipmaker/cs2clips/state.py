from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    video_id    TEXT PRIMARY KEY,
    channel     TEXT NOT NULL,
    title       TEXT,
    duration    REAL,
    processed_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS clips (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id    TEXT NOT NULL,
    channel     TEXT,
    title       TEXT,
    start_sec   REAL NOT NULL,
    end_sec     REAL NOT NULL,
    score       REAL,
    path        TEXT,
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_clips_video ON clips(video_id);
"""


class State:
    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.path = db_path
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    @contextmanager
    def tx(self):
        try:
            yield self.conn
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise

    # --- videos ---
    def is_video_processed(self, video_id: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM videos WHERE video_id = ?", (video_id,)
        ).fetchone()
        return row is not None

    def mark_video(self, video_id: str, channel: str, title: str, duration: float) -> None:
        with self.tx() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO videos(video_id, channel, title, duration, processed_at) "
                "VALUES(?,?,?,?,?)",
                (video_id, channel, title, duration, time.strftime("%Y-%m-%dT%H:%M:%S")),
            )

    # --- clips ---
    def used_window(self, video_id: str, start: float, end: float, gap: float = 30.0) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM clips WHERE video_id = ? AND start_sec < ? AND end_sec > ? LIMIT 1",
            (video_id, end + gap, start - gap),
        ).fetchone()
        return row is not None

    def add_clip(self, video_id: str, channel: str, title: str, start: float,
                 end: float, score: float, path: str) -> None:
        with self.tx() as conn:
            conn.execute(
                "INSERT INTO clips(video_id, channel, title, start_sec, end_sec, score, path, created_at) "
                "VALUES(?,?,?,?,?,?,?,?)",
                (video_id, channel, title, start, end, score, path,
                 time.strftime("%Y-%m-%dT%H:%M:%S")),
            )

    def stats(self) -> dict:
        videos = self.conn.execute("SELECT COUNT(*) c FROM videos").fetchone()["c"]
        clips = self.conn.execute("SELECT COUNT(*) c FROM clips").fetchone()["c"]
        minutes = self.conn.execute("SELECT COALESCE(SUM(end_sec-start_sec),0) s FROM clips").fetchone()["s"]
        return {"videos": videos, "clips": clips, "minutes": round(minutes / 60, 1)}
