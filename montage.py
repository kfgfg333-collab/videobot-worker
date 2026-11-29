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


MAX_TAIL = 0.8  # сколько картинка может идти молча после озвучки, с


def scene_length(clip_d: float, audio_d: float, pad: float = 0.35) -> float:
    """Озвучка длиннее клипа — последний кадр замирает; короче — лишний молчаливый хвост клипа обрезается."""
    return max(audio_d + pad, min(clip_d, audio_d + MAX_TAIL))


async def build_scene(scene: Scene, out: Path, pad: float = 0.35) -> float:
    clip_d = await duration(scene.clip)
    audio_d = await duration(scene.audio)
    d = scene_length(clip_d, audio_d, pad)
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


HIGHLIGHT = r"{\c&H1F8FFF&}"  # оранжевый #FF8F1F (в ASS порядок BGR) — произносимое слово
RESET = r"{\r}"


def _clean(t: str) -> str:
    return t.replace("\n", " ").replace("{", "(").replace("}", ")").replace("\\", "/")


def karaoke_ass(groups: list[list[Word]]) -> str:
    """Субтитры-караоке: фраза стоит на экране, звучащее слово подсвечено. Тайминги абсолютные."""
    lines = []
    for gi, g in enumerate(groups):
        # Хвост фразы не должен заходить на следующую
        limit = groups[gi + 1][0].start if gi + 1 < len(groups) else g[-1].end + 0.2
        for i, w in enumerate(g):
            # Слово подсвечено до начала следующего — без мигания между словами
            end = g[i + 1].start if i + 1 < len(g) else min(w.end + 0.2, max(limit, w.start + 0.05))
            if round(end * 100) <= round(w.start * 100):
                continue
            text = " ".join(HIGHLIGHT + _clean(x.text) + RESET if j == i else _clean(x.text) for j, x in enumerate(g))
            lines.append(f"Dialogue: 0,{_ass_time(w.start)},{_ass_time(end)},Main,,0,0,0,,{text}")
    return subtitles_ass([]).rstrip("\n") + "\n" + "\n".join(lines) + "\n"


def chunk_words(words: list[Word], offset: float, max_words: int = 4) -> list[tuple[float, float, str]]:
    """Короткие фразы по 2–4 слова, разрыв на знаках препинания."""
    return [(g[0].start, g[-1].end + 0.05, " ".join(w.text for w in g)) for g in group_words(words, offset, max_words)]


def group_words(words: list[Word], offset: float, max_words: int = 4) -> list[list[Word]]:
    """То же, что chunk_words, но со словами внутри фраз (тайминги сдвинуты на offset)."""
    # Тире и одиночная пунктуация не должны стоять отдельным «словом» и начинать строку субтитров
    merged: list[Word] = []
    for w in words:
        if w.text.strip() in ("—", "–", "-", "…", ",", ".", "!", "?", ":", ";") and merged:
            prev = merged[-1]
            sep = " " if w.text.strip() in ("—", "–", "-") else ""
            merged[-1] = Word(prev.text + sep + w.text.strip(), prev.start, w.end)
        else:
            merged.append(w)
    words = [Word(w.text, offset + w.start, offset + w.end) for w in merged]
    out: list[list[Word]] = []
    cur: list[Word] = []
    for w in words:
        cur.append(w)
        if len(cur) >= max_words or w.text.endswith((".", ",", "!", "?", ":", ";", "…")):
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    # Одно слово в хвосте («мечте!») приклеиваем к предыдущей строке, если она короткая
    if len(out) >= 2 and sum(len(w.text.split()) for w in out[-1]) == 1 \
            and sum(len(w.text.split()) for w in out[-2]) <= max_words:
        out[-2:] = [out[-2] + out[-1]]
    return out


async def assemble(scenes: list[Scene], work: Path, out: Path) -> float:
    work.mkdir(parents=True, exist_ok=True)
    parts, groups, t = [], [], 0.0
    for i, sc in enumerate(scenes):
        p = work / f"scene_{i:02d}.mp4"
        d = await build_scene(sc, p)
        groups += group_words(sc.words, t)
        parts.append(p)
        t += d
    lst = work / "list.txt"
    lst.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in parts), encoding="utf-8")
    joined = work / "joined.mp4"
    await run("ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(joined))
    ass = work / "subs.ass"
    ass.write_text(karaoke_ass(groups), encoding="utf-8")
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
