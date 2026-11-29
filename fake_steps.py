"""Тестовые шаги без видеокарты (FAKE_STEPS=1): проверяют протокол бот ↔ сервер, озвучку и монтаж.

Сценарий — заготовка, картинки — цветные заглушки, клипы — тестовое видео ffmpeg. Озвучка и монтаж — настоящие.
"""
from __future__ import annotations

import asyncio
import os
import random
import uuid
from pathlib import Path
from typing import Any

import montage
import tts

WORK = Path(os.environ.get("WORK_DIR", "./work"))
DELAY = float(os.environ.get("FAKE_DELAY", "3"))


async def _png(path: Path, w: int, h: int, label: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    color = "#%06x" % random.randint(0x303030, 0xC0C0C0)
    await montage.run("ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"color=c={color}:s={w}x{h}",
                      "-frames:v", "1", str(path))
    return path


async def script(p: dict[str, Any], progress) -> dict[str, Any]:
    await asyncio.sleep(DELAY)
    n = max(1, min(15, round(int(p.get("target_seconds", 15)) / 5)))
    scenes = [{"narration": f"Это тестовая сцена номер {i + 1}, тут будет рассказ про «{p.get('brief', '')[:30]}».",
               "visual": f"test scene {i + 1}", "motion": "slow zoom in"} for i in range(n)]
    return {"script": {"title": "Тестовый ролик", "narrator_gender": random.choice(["male", "female"]),
                       "hero": {"name": "Тестовый герой", "look": "a test character"}, "scenes": scenes}}


async def hero(p: dict[str, Any], progress) -> dict[str, Any]:
    await asyncio.sleep(DELAY)
    out = WORK / uuid.uuid4().hex
    return {"seed": 1, "files": {"hero.png": await _png(out / "hero.png", 1664, 928, "HERO")}}


async def keyframes(p: dict[str, Any], progress) -> dict[str, Any]:
    out = WORK / uuid.uuid4().hex
    files = {}
    for sc in p["scenes"]:
        await asyncio.sleep(DELAY / 2)
        i = int(sc["index"])
        files[f"frame_{i:02d}.png"] = await _png(out / f"frame_{i:02d}.png", 928, 1664, f"FRAME {i + 1}")
    return {"files": files, "qc": {}}


async def render(p: dict[str, Any], progress) -> dict[str, Any]:
    from steps import b64_to_file

    out = WORK / uuid.uuid4().hex
    out.mkdir(parents=True, exist_ok=True)
    regen = set(p.get("regen") or [])
    files, parts, voices = {}, [], {}
    spoken = await tts.voice_all(sorted(p["scenes"], key=lambda s: int(s["index"])), p.get("gender", "male"), out)
    for sc in sorted(p["scenes"], key=lambda s: int(s["index"])):
        i = int(sc["index"])
        if i in regen or not sc.get("clip_mp4"):
            await asyncio.sleep(DELAY / 2)
            clip = out / f"clip_{i:02d}.mp4"
            await montage.run("ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                              f"testsrc2=s=704x1280:r=24:d=5", "-pix_fmt", "yuv420p", str(clip))
            files[f"clip_{i:02d}.mp4"] = clip
        else:
            clip = b64_to_file(sc["clip_mp4"], out / f"old_{i:02d}.mp4")
        audio, words, fresh = spoken[int(sc["index"])]
        if fresh:
            files[f"voice_{i:02d}.mp3"] = audio
        voices[str(i)] = [[w.text, round(w.start, 3), round(w.end, 3)] for w in words]
        parts.append(montage.Scene(clip, audio, words))
    final = out / "final.mp4"
    d = await montage.assemble(parts, out / "montage", final)
    files["final.mp4"] = final
    return {"files": files, "duration": round(d, 2), "voices": voices}


async def noop(p: dict[str, Any], progress) -> dict[str, Any]:
    return {"ok": True}


STEPS = {"script": script, "hero": hero, "keyframes": keyframes, "render": render, "noop": noop}


async def clips(p: dict[str, Any], progress) -> dict[str, Any]:
    """Тестовая нарезка: 2 коротких клипа с текстами, как у настоящего Clipmaker."""
    out = WORK / uuid.uuid4().hex
    out.mkdir(parents=True, exist_ok=True)
    files, items = {}, []
    for i in range(int(p.get("clips", 2)) if int(p.get("clips", 2)) <= 3 else 3):
        await asyncio.sleep(DELAY)
        f = out / f"clip_{i:02d}.mp4"
        await montage.run("ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=s=1080x1920:r=30:d=4",
                          "-f", "lavfi", "-i", "sine=f=440:d=4", "-shortest", "-pix_fmt", "yuv420p", str(f))
        files[f.name] = f
        items.append({"file": f.name, "title": f"Тестовый момент {i + 1}", "hook": "Смотри до конца!",
                      "description": "Тестовое описание клипа.", "tags": ["тест", "клипы"], "timecode": "00:01:00",
                      "upload_text": f"Тестовый момент {i + 1}\n\nТестовое описание клипа.\n\nИсточник: {p.get('url')}\n\n#тест #клипы",
                      "duration": 4.0})
    return {"files": files, "clips": items}


STEPS["clips"] = clips
