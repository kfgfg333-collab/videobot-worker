"""Проверка и замер на GPU-машине. Запуск: python selftest.py [script|hero|keyframes|render|all]

1. Сверяет все workflow с установленным ComfyUI (/object_info).
2. Прогоняет шаги на маленьком примере (2 сцены) и печатает время каждого шага —
   по этим цифрам считается реальная себестоимость.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import sys
import time
from pathlib import Path

import comfy
from steps import STEPS

OUT = Path("/workspace/selftest")


def b64(p: Path) -> str:
    return base64.b64encode(Path(p).read_bytes()).decode()


async def main(which: str) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    c = comfy.Comfy()
    await c.wait_ready()
    problems = await c.validate({
        "t2i": comfy.wf_text_to_image("x", 928, 1664, 1),
        "edit": comfy.wf_edit("x", ["a.png"], 1),
        "i2v": comfy.wf_image_to_video("x", "a.png", 1),
    })
    print("Проверка workflow:", "OK" if not problems else "\n  " + "\n  ".join(problems))
    if problems:
        return
    times: dict[str, float] = {}
    log = lambda m: print("   …", m)  # noqa: E731

    async def timed(name: str, payload: dict):
        t0 = time.time()
        r = await STEPS[name](payload, log)
        times[name] = time.time() - t0
        print(f"== {name}: {times[name]:.1f} с")
        return r

    script = (await timed("script", {"brief": "Кот-космонавт впервые летит на Луну и находит там сыр",
                                     "target_seconds": 10}))["script"]
    (OUT / "script.json").write_text(json.dumps(script, ensure_ascii=False, indent=2), encoding="utf-8")
    if which == "script":
        return
    style = "colorful 3D animated cartoon, soft lighting, Pixar-like quality"
    hero = await timed("hero", {"hero_look": script["hero"]["look"], "style": style})
    hero_png = hero["files"]["hero.png"]
    print("   герой:", hero_png)
    if which == "hero":
        return
    scenes = [{"index": i, **s} for i, s in enumerate(script["scenes"][:2])]
    kf = await timed("keyframes", {"hero_png": b64(hero_png), "style": style, "scenes": scenes})
    print("   QC:", json.dumps(kf["qc"], ensure_ascii=False))
    if which == "keyframes":
        return
    for s in scenes:
        s["frame_png"] = b64(kf["files"][f"frame_{s['index']:02d}.png"])
    r = await timed("render", {"hero_png": b64(hero_png), "style": style, "scenes": scenes,
                               "gender": script["narrator_gender"]})
    print("   ролик:", r["files"]["final.mp4"], f"{r['duration']} с")
    per_scene = times["render"] / len(scenes)
    print(f"\nИТОГО: render ≈ {per_scene:.0f} с на сцену; keyframes ≈ {times['keyframes'] / len(scenes):.0f} с на кадр")
    (OUT / "timings.json").write_text(json.dumps(times, indent=2), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "all"))
