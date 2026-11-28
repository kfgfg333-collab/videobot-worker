"""Шаг «clips»: нарезка Clipmaker (cs2clips) по ссылке YouTube/Twitch.

Clipmaker лежит в $CLIPMAKER_DIR (копия D:\\opencode\\4 без локальных файлов, см. tools/sync_clipmaker.py)
и запускается как есть: python -m cs2clips --config config.server.yaml run URL --clips N --force.
Для Telegram (лимит бота 50 МБ) клип при необходимости пережимается в облегчённую версию.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import uuid
from pathlib import Path
from typing import Any

import montage

CLIPMAKER = Path(os.environ.get("CLIPMAKER_DIR", "/workspace/clipmaker"))
CONFIG = os.environ.get("CLIPMAKER_CONFIG", "config.server.yaml")
WORK = Path(os.environ.get("WORK_DIR", "/workspace/work"))
TG_LIMIT = 45 * 1024 * 1024
URL_RE = re.compile(r"^https?://(?:www\.|m\.)?(?:youtube\.com|youtu\.be|twitch\.tv)/\S+$", re.I)


async def _tg_version(src: Path, out_dir: Path) -> Path:
    """Укладывает клип в лимит Telegram: сначала пережать, если мало — уменьшить до 720×1280."""
    if src.stat().st_size <= TG_LIMIT:
        return src
    dur = await montage.duration(src)
    for scale, a_kbps in (("1080:1920", 128), ("720:1280", 96)):
        v_kbps = int((TG_LIMIT * 8 / 1000 * 0.92) / dur) - a_kbps
        dst = out_dir / f"{src.stem}_tg_{scale.split(':')[0]}.mp4"
        await montage.run("ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-vf", f"scale={scale}:flags=lanczos",
                          "-c:v", "libx264", "-preset", "medium", "-b:v", f"{max(v_kbps, 500)}k",
                          "-maxrate", f"{max(v_kbps, 500)}k", "-bufsize", f"{2 * max(v_kbps, 500)}k",
                          "-c:a", "aac", "-b:a", f"{a_kbps}k", "-movflags", "+faststart", str(dst))
        if dst.stat().st_size <= TG_LIMIT:
            return dst
    return dst


async def step_clips(p: dict[str, Any], progress) -> dict[str, Any]:
    url = str(p.get("url", "")).strip()
    if not URL_RE.match(url):
        raise ValueError("Нужна ссылка YouTube или Twitch")
    args = [sys.executable, "-m", "cs2clips", "--config", CONFIG, "run", url, "--force",
            "--clips", str(max(1, min(10, int(p.get("clips", 5)))))]
    for key, flag in (("length", "--length"), ("layout", "--layout"), ("from", "--from"), ("to", "--to"),
                      ("lang", "--lang")):
        if p.get(key):
            args += [flag, str(p[key])]
    progress("скачиваю и ищу лучшие моменты")
    proc = await asyncio.create_subprocess_exec(*args, cwd=str(CLIPMAKER), stdout=asyncio.subprocess.PIPE,
                                                stderr=asyncio.subprocess.STDOUT,
                                                env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    made: list[Path] = []
    tail: list[str] = []
    assert proc.stdout
    async for raw in proc.stdout:
        line = raw.decode("utf-8", errors="replace").rstrip()
        tail = (tail + [line])[-40:]
        if line.startswith("  + "):
            made.append(Path(line[4:].strip()))
            progress(f"готово клипов: {len(made)}")
        elif line.strip():
            progress(line.strip()[:120])
    code = await proc.wait()
    if not made:
        raise RuntimeError(f"Клипы не получились (код {code}):\n" + "\n".join(tail))
    out = WORK / uuid.uuid4().hex
    out.mkdir(parents=True, exist_ok=True)
    files: dict[str, Path] = {}
    clips: list[dict[str, Any]] = []
    for i, mp4 in enumerate(made):
        mp4 = mp4 if mp4.is_absolute() else CLIPMAKER / mp4
        meta_path, txt_path = mp4.with_suffix(".json"), mp4.with_suffix(".txt")
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        text = txt_path.read_text(encoding="utf-8") if txt_path.exists() else ""
        tg = await _tg_version(mp4, out)
        name = f"clip_{i:02d}.mp4"
        files[name] = tg
        clips.append({"file": name, "title": meta.get("title"), "hook": meta.get("hook"),
                      "description": meta.get("description"), "tags": meta.get("tags") or [],
                      "timecode": meta.get("timecode"), "upload_text": text,
                      "duration": round(meta.get("end", 0) - meta.get("start", 0), 1) if meta else None})
    return {"files": files, "clips": clips}
