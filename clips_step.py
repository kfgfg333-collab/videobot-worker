"""Шаг «clips»: нарезка Clipmaker (cs2clips) по ссылке YouTube/Twitch.

Clipmaker лежит в $CLIPMAKER_DIR (копия D:\\opencode\\4 без локальных файлов, см. tools/sync_clipmaker.py)
и запускается как есть: python -m cs2clips --config config.server.yaml run URL --clips N --force.
Для Telegram (лимит бота 50 МБ) клип при необходимости пережимается в облегчённую версию.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sys
import uuid
from pathlib import Path
from typing import Any

import montage

log = logging.getLogger("worker")
CLIPMAKER = Path(os.environ.get("CLIPMAKER_DIR", "/workspace/clipmaker"))
CONFIG = os.environ.get("CLIPMAKER_CONFIG", "config.server.yaml")
WORK = Path(os.environ.get("WORK_DIR", "/workspace/work"))
TG_LIMIT = 45 * 1024 * 1024
CLI_LIMIT_SEC = 55 * 60
URL_RE = re.compile(r"^https?://(?:www\.|m\.|clips\.)?(?:youtube\.com|youtu\.be|twitch\.tv|rutube\.ru|vk\.com|vk\.ru|vkvideo\.ru)/\S+$", re.I)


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


async def _cli(args: list[str], progress, on_line) -> tuple[int, list[str]]:
    """Запускает cs2clips и отдаёт строки вывода по мере появления."""
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "cs2clips", "--config", CONFIG, *args, cwd=str(CLIPMAKER), stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT, env={**os.environ, "PYTHONIOENCODING": "utf-8", "CS2CLIPS_UNIQUE": "1"},
        limit=1 << 22)
    tail: list[str] = []
    assert proc.stdout
    # Зависший запуск не должен вечно держать место на машине: бот через час всё равно вернёт видео
    killer = asyncio.get_running_loop().call_later(CLI_LIMIT_SEC, lambda: proc.returncode is None and proc.kill())
    try:
        async for raw in proc.stdout:
            line = raw.decode("utf-8", errors="replace").rstrip()
            tail = (tail + [line])[-40:]
            stage = re.search(r"этап: (.+)", line)
            if stage:
                progress(stage.group(1).strip())
            if line[:4] in ("  + ", "  ~ ", "  ! ", "  ? ", "  - ", "  * "):
                await on_line(line[2], line[4:].strip())
            elif line.strip():
                log.info("%s", line[:300])
        return await proc.wait(), tail
    finally:
        killer.cancel()
        if proc.returncode is None:
            proc.kill()


def _abs(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else CLIPMAKER / p


async def _pack(mp4: Path, out: Path, name: str) -> dict[str, Any]:
    """Готовый клип → файл для Telegram и данные для бота."""
    meta_path, txt_path = mp4.with_suffix(".json"), mp4.with_suffix(".txt")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return {"file": name, "path": str(await _tg_version(mp4, out)), "title": meta.get("title"), "hook": meta.get("hook"),
            "description": meta.get("description"), "tags": meta.get("tags") or [], "timecode": meta.get("timecode"),
            "upload_text": txt_path.read_text(encoding="utf-8") if txt_path.exists() else "",
            "duration": meta.get("duration"), "cut": meta.get("cut"), "score": meta.get("score"), "recipe": meta.get("recipe")}


def _out() -> Path:
    out = WORK / uuid.uuid4().hex
    out.mkdir(parents=True, exist_ok=True)
    return out


async def step_clips(p: dict[str, Any], progress) -> dict[str, Any]:
    """Нарезка. Каждый готовый клип сразу уходит боту через progress.part, не дожидаясь остальных."""
    url = str(p.get("url", "")).strip()
    if not URL_RE.match(url):
        raise ValueError("Нужна ссылка YouTube, Twitch, Rutube или VK Видео")
    args = ["run", url, "--force", "--fresh", "--clips", str(max(1, min(10, int(p.get("clips", 5)))))]
    for key, flag in (("length", "--length"), ("layout", "--layout"), ("from", "--from"), ("to", "--to"),
                      ("lang", "--lang")):
        if p.get(key):
            args += [flag, str(p[key])]
    if p.get("wish"):
        args.append("--wish=" + str(p["wish"])[:1500])
    progress("смотрю видео")
    out, notes, cant, reserve, jobs = _out(), [], [], [], []
    sent = 0

    async def on_line(kind: str, text: str) -> None:
        nonlocal sent
        if kind == "+":
            n, sent = sent, sent + 1

            async def ready() -> None:
                progress.part(await _pack(_abs(text), out, f"clip_{n:02d}.mp4"))
            jobs.append(asyncio.create_task(ready()))
        elif kind == "~":
            notes.append(text)
        elif kind == "!":
            cant.append(text)
        elif kind == "?":
            try:
                reserve.append(json.loads(_abs(text).read_text(encoding="utf-8")))
            except (OSError, ValueError):
                log.warning("Запасной момент не прочитан: %s", text)

    code, tail = await _cli(args, progress, on_line)
    for r in await asyncio.gather(*jobs, return_exceptions=True):
        if isinstance(r, Exception):
            log.error("Клип не упакован: %r", r)
    if not progress.parts:
        raise RuntimeError(f"Клипы не получились (код {code}):\n" + "\n".join(tail))
    return {"count": len(progress.parts), "notes": notes, "unsupported": cant, "reserve": reserve}


async def step_clip_edit(p: dict[str, Any], progress) -> dict[str, Any]:
    """Правка готового клипа: {recipe, request, reserve?: [...], another?: true}."""
    recipe = p.get("recipe")
    if not isinstance(recipe, dict) or not URL_RE.match(str((recipe.get("stream") or {}).get("url", ""))):
        raise ValueError("Нет рецепта клипа")
    out = _out()
    rp = out / f"recipe_{out.name[:8]}.json"
    rp.write_text(json.dumps(recipe, ensure_ascii=False), encoding="utf-8")
    args = ["edit", "--recipe", str(rp), "--request=" + str(p.get("request", ""))[:1500]]
    if p.get("another"):
        args.append("--another")
    files = []
    for i, r in enumerate(p.get("reserve") or []):
        f = out / f"reserve_{i}.json"
        f.write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")
        files.append(str(f))
    if files:
        args += ["--reserve", *files]
    res: dict[str, Any] = {"notes": [], "unsupported": [], "used_reserve": None, "none": None}
    made: list[Path] = []

    async def on_line(kind: str, text: str) -> None:
        if kind == "+":
            made.append(_abs(text))
        elif kind == "~":
            res["notes"].append(text)
        elif kind == "!":
            res["unsupported"].append(text)
        elif kind == "-":
            res["used_reserve"] = int(text)
        elif kind == "*":
            res["none"] = text

    code, tail = await _cli(args, progress, on_line)
    if made:
        progress.part(await _pack(made[0], out, "clip_00.mp4"))
    elif res["none"] is None:
        raise RuntimeError(f"Правка не получилась (код {code}):\n" + "\n".join(tail))
    return res
