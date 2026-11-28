"""Монтаж ffmpeg: клип сцены + озвучка → сцена; сцены → ролик; субтитры поверх."""
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path

from tts import Word

# Итог ровно 9:16 в 1080×1920 (TikTok/Reels/Shorts). Wan отдаёт 704×1280 — масштабируем с лёгкой обрезкой.
W, H, FPS = 1080, 1920, 24
FONT = "DejaVu Sans"


async def run(*args: str) -> str:
    proc = await asyncio.create_subprocess_exec(*args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    out, err = await proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"{args[0]} упал: {err.decode(errors='replace')[-1500:]}")
    return out.decode(errors="replace")


async def duration(path: Path) -> float:
    out = await run("ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path))
    return float(json.loads(out)["format"]["duration"])


@dataclass
class Scene:
    clip: Path
    audio: Path
    words: list[Word]


async def build_scene(scene: Scene, out: Path, pad: float = 0.35) -> float:
    """Сцена длиной max(клип, озвучка + pad). Если озвучка длиннее — последний кадр замирает."""
    clip_d = await duration(scene.clip)
    audio_d = await duration(scene.audio)
    d = max(clip_d, audio_d + pad)
    extra = max(0.0, d - clip_d)
    vf = (f"[0:v]scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,crop={W}:{H},setsar=1,fps={FPS},"
          f"tpad=stop_mode=clone:stop_duration={extra:.3f},trim=duration={d:.3f},setpts=PTS-STARTPTS[v];"
          f"[1:a]aresample=44100,apad,atrim=duration={d:.3f},asetpts=PTS-STARTPTS[a]")
    await run("ffmpeg", "-y", "-loglevel", "error", "-i", str(scene.clip), "-i", str(scene.audio),
              "-filter_complex", vf, "-map", "[v]", "-map", "[a]",
              "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
              "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-ac", "2", str(out))
    return d


def _ass_time(t: float) -> str:
    cs = int(round(t * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def subtitles_ass(chunks: list[tuple[float, float, str]]) -> str:
    head = (
        "[Script Info]\nScriptType: v4.00+\nPlayResX: %d\nPlayResY: %d\nWrapStyle: 0\n\n"
        "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
        "MarginL, MarginR, MarginV, Encoding\n"
        "Style: Main,%s,80,&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,6,2,2,60,60,390,1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    ) % (W, H, FONT)
    lines = [f"Dialogue: 0,{_ass_time(a)},{_ass_time(b)},Main,,0,0,0,,{t.replace(chr(10), ' ').replace('{', '(').replace('}', ')')}" for a, b, t in chunks]
    return head + "\n".join(lines) + "\n"


def chunk_words(words: list[Word], offset: float, max_words: int = 4) -> list[tuple[float, float, str]]:
    """Короткие фразы по 2–4 слова, разрыв на знаках препинания."""
    # Тире и одиночная пунктуация не должны стоять отдельным «словом» и начинать строку субтитров
    merged: list[Word] = []
    for w in words:
        if w.text.strip() in ("—", "–", "-", "…", ",", ".", "!", "?", ":", ";") and merged:
            prev = merged[-1]
            sep = " " if w.text.strip() in ("—", "–", "-") else ""
            merged[-1] = Word(prev.text + sep + w.text.strip(), prev.start, w.end)
        else:
            merged.append(w)
    words = merged
    out, cur = [], []
    for w in words:
        cur.append(w)
        if len(cur) >= max_words or w.text.endswith((".", ",", "!", "?", ":", ";", "…")):
            out.append((offset + cur[0].start, offset + cur[-1].end + 0.05, " ".join(x.text for x in cur)))
            cur = []
    if cur:
        out.append((offset + cur[0].start, offset + cur[-1].end + 0.05, " ".join(x.text for x in cur)))
    # Одно слово в хвосте («мечте!») приклеиваем к предыдущей строке, если она короткая
    if len(out) >= 2 and len(out[-1][2].split()) == 1 and len(out[-2][2].split()) <= max_words:
        (a, _, t1), (_, b, t2) = out[-2], out[-1]
        out[-2:] = [(a, b, f"{t1} {t2}")]
    return out


async def assemble(scenes: list[Scene], work: Path, out: Path) -> float:
    work.mkdir(parents=True, exist_ok=True)
    parts, chunks, t = [], [], 0.0
    for i, sc in enumerate(scenes):
        p = work / f"scene_{i:02d}.mp4"
        d = await build_scene(sc, p)
        chunks += chunk_words(sc.words, t)
        parts.append(p)
        t += d
    lst = work / "list.txt"
    lst.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in parts), encoding="utf-8")
    joined = work / "joined.mp4"
    await run("ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(joined))
    ass = work / "subs.ass"
    ass.write_text(subtitles_ass(chunks), encoding="utf-8")
    await run("ffmpeg", "-y", "-loglevel", "error", "-i", str(joined), "-vf", "ass='" + ass.resolve().as_posix().replace(":", "\\:") + "'",
              "-c:v", "libx264", "-preset", "medium", "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
              "-c:a", "copy", str(out))
    return t


async def sample_frames(video: Path, out_dir: Path, n: int = 3) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    d = await duration(video)
    res = []
    for i in range(n):
        ts = d * (i + 1) / (n + 1)
        p = out_dir / f"f{i}.jpg"
        await run("ffmpeg", "-y", "-loglevel", "error", "-ss", f"{ts:.2f}", "-i", str(video), "-frames:v", "1", str(p))
        res.append(p)
    return res
