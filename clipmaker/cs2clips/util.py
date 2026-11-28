from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import NoReturn

ROOT = Path(__file__).resolve().parent.parent

_VERBOSE = os.environ.get("CS2CLIPS_VERBOSE", "1") not in ("0", "false", "no")


def log(msg: str) -> None:
    if _VERBOSE:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def warn(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] ! {msg}", flush=True)


def die(msg: str) -> NoReturn:
    print(f"[{time.strftime('%H:%M:%S')}] ОШИБКА: {msg}", flush=True)
    raise SystemExit(1)


def tool(name: str, env_var: str | None = None) -> str:
    if env_var and os.environ.get(env_var):
        return os.environ[env_var]
    path = shutil.which(name)
    if not path:
        die(
            f"не найден {name} в PATH. Установите его или задайте {env_var or name.upper()}."
        )
    return path


def ffmpeg() -> str:
    return tool("ffmpeg", "FFMPEG")


def ffprobe() -> str:
    return tool("ffprobe", "FFPROBE")


def run(
    cmd: list[str],
    cwd: Path | None = None,
    timeout: int | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess:
    log("$ " + " ".join(str(c) for c in cmd[:8]) + (" ..." if len(cmd) > 8 else ""))
    proc = subprocess.run(
        [str(c) for c in cmd],
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        encoding="utf-8",
        errors="replace",
    )
    if check and proc.returncode != 0:
        tail = (proc.stderr or "")[-2500:]
        raise RuntimeError(f"команда завершилась с кодом {proc.returncode}:\n{tail}")
    return proc


def probe(path: Path) -> dict:
    out = run(
        [
            ffprobe(),
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ]
    ).stdout
    return json.loads(out or "{}")


def media_duration(path: Path) -> float:
    info = probe(path)
    dur = info.get("format", {}).get("duration")
    if dur:
        return float(dur)
    for stream in info.get("streams", []):
        if stream.get("duration"):
            return float(stream["duration"])
    raise RuntimeError(f"не удалось определить длительность {path}")


def has_audio(path: Path) -> bool:
    info = probe(path)
    return any(s.get("codec_type") == "audio" for s in info.get("streams", []))


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(path: Path, data) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def slug(text: str, limit: int = 60) -> str:
    text = re.sub(r"[^\w\s-]", "", text, flags=re.UNICODE).strip().lower()
    text = re.sub(r"[\s_-]+", "-", text)
    return text[:limit].strip("-") or "clip"


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def hhmmss(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def parse_timecode(text: str) -> float:
    """Разбирает 'чч:мм:сс', 'мм:сс' или секунды в float >= 0."""
    import math

    raw = (text or "").strip()
    if not raw:
        raise ValueError("пустое время")
    if ":" not in raw:
        val = float(raw)
        if not math.isfinite(val) or val < 0:
            raise ValueError(f"неверное время: {text!r}")
        return val
    parts = raw.split(":")
    if len(parts) not in (2, 3) or any(not p.strip() for p in parts):
        raise ValueError(f"неверный формат времени: {text!r} (нужно чч:мм:сс или мм:сс)")
    sec = float(parts[-1])
    if not math.isfinite(sec) or sec < 0 or sec >= 60:
        raise ValueError(f"неверные секунды в {text!r}")
    if len(parts) == 2:
        mins = int(parts[0])
        if mins < 0:
            raise ValueError(f"неверное время: {text!r}")
        return mins * 60.0 + sec
    hours = int(parts[0])
    mins = int(parts[1])
    if hours < 0 or mins < 0 or mins >= 60:
        raise ValueError(f"неверное время: {text!r}")
    return hours * 3600.0 + mins * 60.0 + sec


def ass_time(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    cs = int(round(seconds * 100))
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s, cs = divmod(rem, 100)
    return f"{h:d}:{m:02d}:{s:02d}.{cs:02d}"


def parse_color(hex_color: str) -> tuple[int, int, int]:
    """'#RRGGBB' (или '#RGB') → (r, g, b). Кидает ValueError на неверном формате."""
    text = (hex_color or "").strip().lstrip("#")
    if len(text) == 3:
        text = "".join(ch * 2 for ch in text)
    if len(text) != 6 or any(ch not in "0123456789abcdefABCDEF" for ch in text):
        raise ValueError(f"неверный цвет {hex_color!r}: нужен формат #RRGGBB")
    return int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16)


def ass_color(hex_color: str, alpha: int = 0) -> str:
    """'#RRGGBB' → ASS '&HAABBGGRR'. alpha: 0 — непрозрачный, 255 — полностью прозрачный."""
    r, g, b = parse_color(hex_color)
    return f"&H{alpha & 0xFF:02X}{b:02X}{g:02X}{r:02X}"


def ffmpeg_color(hex_color: str) -> str:
    """'#RRGGBB' → '0xRRGGBB' (для фильтров ffmpeg)."""
    r, g, b = parse_color(hex_color)
    return f"0x{r:02X}{g:02X}{b:02X}"


def cleanup_dir(path: Path, keep: tuple[str, ...] = ()) -> None:
    """Удаляет содержимое рабочей папки, кроме перечисленных файлов."""
    if not path.exists():
        return
    for item in path.iterdir():
        if item.name in keep:
            continue
        if item.is_dir():
            shutil.rmtree(item, ignore_errors=True)
        else:
            try:
                item.unlink()
            except OSError:
                pass


def ensure_dirs(*paths: Path) -> None:
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


def python_exe() -> str:
    return sys.executable
