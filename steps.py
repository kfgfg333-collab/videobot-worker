"""Шаги Студии. Каждый шаг: payload (dict) → result (dict). Файлы в result["files"] = {имя: путь}."""
from __future__ import annotations

import asyncio
import base64
import logging
import os
import uuid
from pathlib import Path
from typing import Any, Callable

import comfy
import llm
import montage
import tts

log = logging.getLogger(__name__)

WORK = Path(os.environ.get("WORK_DIR", "/workspace/work"))
QC_ENABLED = os.environ.get("QC_ENABLED", "1") == "1"
QC_RETRIES = int(os.environ.get("QC_RETRIES", "2"))
SECONDS_PER_SCENE = 5

Progress = Callable[[str], None]
_comfy = comfy.Comfy()


def b64_to_file(b64: str, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(base64.b64decode(b64))
    return path


def _open_image(path: Path):
    from PIL import Image

    im = Image.open(path).convert("RGB")
    im.thumbnail((768, 768))
    return im


# ---------------------------------------------------------------- сценарий
SCRIPT_SYSTEM = (
    "Ты — сценарист коротких вертикальных роликов для TikTok/Reels/Shorts. Пишешь живо, понятно и логично: "
    "у ролика есть цепляющее начало, развитие и сильный финал. Никакой воды и бессмысленных фраз. "
    "Текст озвучки — на русском, грамотный, естественный для произношения вслух. "
    "Описания картинки и движения — на английском (их читают нейросети для генерации изображений и видео)."
)

SCRIPT_FORMAT = """
Верни ТОЛЬКО JSON такого вида:
{
  "title": "короткое название ролика на русском",
  "narrator_gender": "male" или "female" (голос рассказчика, подходящий к истории и герою),
  "hero": {
    "name": "имя или роль главного героя на русском",
    "look": "English. Precise visual description of the main character for an image model: who (species/age/gender), body, face, hair, outfit, colors, distinctive details. 40-70 words. Must stay identical in every scene."
  },
  "scenes": [
    {
      "narration": "русский текст озвучки этой сцены, 6–13 слов",
      "visual": "English. What is in the frame: the character (call them 'the character'), action, setting, lighting, camera angle. 25-50 words. No text or captions in the image.",
      "motion": "English. What moves during these 5 seconds and how the camera moves. 10-25 words."
    }
  ]
}
Правила:
- Ровно {n} сцен, каждая длится около 5 секунд.
- Главный герой есть почти в каждой сцене.
- Сцены связаны в одну историю, а не набор разрозненных картинок.
- Не используй реальных знаменитостей, бренды, насилие, 18+.
"""


def _validate_script(n: int):
    def check(d: Any) -> None:
        if not isinstance(d, dict):
            raise ValueError("ожидался объект")
        for k in ("title", "narrator_gender", "hero", "scenes"):
            if k not in d:
                raise ValueError(f"нет поля {k}")
        if d["narrator_gender"] not in ("male", "female"):
            raise ValueError("narrator_gender должен быть male или female")
        if not d["hero"].get("look"):
            raise ValueError("нет hero.look")
        sc = d["scenes"]
        if not isinstance(sc, list) or not 1 <= len(sc) <= 15:
            raise ValueError("scenes: от 1 до 15")
        if abs(len(sc) - n) > 1:
            raise ValueError(f"нужно {n} сцен, а не {len(sc)}")
        for i, s in enumerate(sc):
            for k in ("narration", "visual", "motion"):
                if not str(s.get(k, "")).strip():
                    raise ValueError(f"сцена {i + 1}: пустое поле {k}")
            if len(s["narration"].split()) > 18:
                raise ValueError(f"сцена {i + 1}: озвучка длиннее 18 слов")
    return check


async def step_script(p: dict[str, Any], progress: Progress) -> dict[str, Any]:
    n = max(1, min(15, round(int(p.get("target_seconds", 30)) / SECONDS_PER_SCENE)))
    if p.get("previous") and p.get("feedback"):
        task = (f"Вот текущий сценарий (JSON):\n{p['previous']}\n\nКлиент просит изменить: «{p['feedback']}».\n"
                f"Перепиши сценарий с учётом просьбы. Остальное сохрани, если клиент не просил менять.")
    elif p.get("mode") == "own_script":
        task = (f"Клиент прислал свой сценарий. Сохрани его смысл и текст как можно ближе к оригиналу, "
                f"раздели на сцены и придумай к ним картинку и движение:\n«{p['brief']}»")
    else:
        task = f"Тема ролика от клиента: «{p['brief']}». Придумай сценарий."
    progress("пишу сценарий")
    await _comfy.free()
    script = await asyncio.to_thread(
        llm.chat_json, task + "\n" + SCRIPT_FORMAT.replace("{n}", str(n)),
        system=SCRIPT_SYSTEM, validate=_validate_script(n), temperature=0.8)
    return {"script": script}


# ---------------------------------------------------------------- герой
async def step_hero(p: dict[str, Any], progress: Progress) -> dict[str, Any]:
    llm.unload()
    out = WORK / uuid.uuid4().hex
    prompt = (f"Character reference sheet of {p['hero_look']}. Art style: {p['style']}. "
              "Three views side by side: front view, three-quarter view, side view, full body, neutral pose, "
              "plain light grey background, consistent character design, clean, high detail, no text, no labels.")
    progress("рисую героя")
    seed = int(p.get("seed") or comfy.seed())
    files = await _comfy.run(comfy.wf_text_to_image(prompt, comfy.SHEET_W, comfy.SHEET_H, seed), out)
    return {"seed": seed, "files": {"hero.png": files[0]}}


# ---------------------------------------------------------------- кадры
async def _qc_frame(hero: Path, frame: Path, visual: str) -> dict[str, Any]:
    await _comfy.free()
    prompt = (
        "Image 1 is the reference sheet of the main character. Image 2 is a generated frame for a video scene.\n"
        f"Scene description: {visual}\n"
        "Check image 2 strictly and answer ONLY JSON: {\"same_character\": bool, \"matches_scene\": bool, "
        "\"defects\": [list of serious visible defects: extra or missing limbs/fingers, deformed face, duplicated "
        "main character, broken anatomy, garbled text or watermarks], \"ok\": bool}. "
        "ok = same_character and matches_scene and no serious defects."
    )
    try:
        r = await asyncio.to_thread(llm.chat_json, prompt, images=[_open_image(hero), _open_image(frame)],
                                    temperature=0.0, max_new_tokens=400)
        return r if isinstance(r, dict) else {"ok": True}
    except Exception as e:  # noqa: BLE001 — проверка не должна ронять генерацию
        log.warning("QC кадра не удался: %s", e)
        return {"ok": True, "qc_error": str(e)}


async def step_keyframes(p: dict[str, Any], progress: Progress) -> dict[str, Any]:
    out = WORK / uuid.uuid4().hex
    hero = b64_to_file(p["hero_png"], out / "hero.png")
    hero_name = await _comfy.upload_image(hero)
    files: dict[str, Path] = {}
    qc: dict[str, Any] = {}
    scenes = p["scenes"]
    for k, sc in enumerate(scenes):
        idx = int(sc["index"])
        prompt = (f"The character from image 1, exactly the same face, hair, body and outfit. New scene: {sc['visual']} "
                  f"Art style: {p['style']}. Vertical 9:16 cinematic composition, high detail, no text, no captions.")
        best, verdict = None, None
        for attempt in range(1 + (QC_RETRIES if QC_ENABLED else 0)):
            progress(f"кадр {k + 1} из {len(scenes)}" + (f", попытка {attempt + 1}" if attempt else ""))
            llm.unload()
            frame = (await _comfy.run(comfy.wf_edit(prompt, [hero_name], comfy.seed()), out / f"f{idx}"))[0]
            best = frame
            if not QC_ENABLED:
                break
            verdict = await _qc_frame(hero, frame, sc["visual"])
            if verdict.get("ok"):
                break
        files[f"frame_{idx:02d}.png"] = best  # type: ignore[assignment]
        if verdict is not None:
            qc[str(idx)] = verdict
    llm.unload()
    return {"files": files, "qc": qc}


# ---------------------------------------------------------------- видео
async def _qc_clip(hero: Path | None, clip: Path, work: Path) -> bool:
    frames = await montage.sample_frames(clip, work / f"qc_{clip.stem}")
    await _comfy.free()
    imgs = ([_open_image(hero)] if hero else []) + [_open_image(f) for f in frames]
    prompt = ("These are frames from a short generated video" + (" (the first image is the character reference)" if hero else "")
              + ". Answer ONLY JSON {\"ok\": bool, \"defects\": [..]}: ok=false if there are serious deformations "
              "(melting faces, extra limbs, body parts merging, character turning into another person).")
    try:
        r = await asyncio.to_thread(llm.chat_json, prompt, images=imgs, temperature=0.0, max_new_tokens=300)
        return bool(r.get("ok", True)) if isinstance(r, dict) else True
    except Exception as e:  # noqa: BLE001
        log.warning("QC клипа не удался: %s", e)
        return True


async def step_render(p: dict[str, Any], progress: Progress) -> dict[str, Any]:
    """Генерирует клипы для сцен из regen (все, если regen нет), озвучку и финальный монтаж.

    Каждая сцена: {index, narration, visual, motion, frame_png?(b64), clip_mp4?(b64 — готовый клип), feedback?}
    """
    out = WORK / uuid.uuid4().hex
    scenes = sorted(p["scenes"], key=lambda s: int(s["index"]))
    regen = set(p.get("regen") or [int(s["index"]) for s in scenes])
    hero = b64_to_file(p["hero_png"], out / "hero.png") if p.get("hero_png") else None
    files: dict[str, Path] = {}
    clips: dict[int, Path] = {}
    todo = [s for s in scenes if int(s["index"]) in regen]
    for k, sc in enumerate(todo):
        idx = int(sc["index"])
        frame = b64_to_file(sc["frame_png"], out / f"frame_{idx:02d}.png")
        name = await _comfy.upload_image(frame)
        motion = f"{sc['visual']} {sc['motion']} Art style: {p['style']}. Smooth natural motion, stable consistent character."
        if sc.get("feedback"):
            motion += f" Important: {sc['feedback']}"
        clip = None
        for attempt in range(1 + (1 if QC_ENABLED else 0)):
            progress(f"видео сцены {k + 1} из {len(todo)}" + (", повтор" if attempt else ""))
            llm.unload()
            clip = (await _comfy.run(comfy.wf_image_to_video(motion, name, comfy.seed()), out / f"c{idx}", timeout=3600))[0]
            if not QC_ENABLED or await _qc_clip(hero, clip, out):
                break
        clips[idx] = clip  # type: ignore[assignment]
        files[f"clip_{idx:02d}.mp4"] = clip  # type: ignore[assignment]
    for sc in scenes:
        idx = int(sc["index"])
        if idx not in clips:
            if not sc.get("clip_mp4"):
                raise ValueError(f"Для сцены {idx} нет ни кадра для генерации, ни готового клипа")
            clips[idx] = b64_to_file(sc["clip_mp4"], out / f"old_{idx:02d}.mp4")
    llm.unload()
    progress("озвучка и монтаж")
    parts, voices = [], {}
    for sc in scenes:
        idx = int(sc["index"])
        audio, words, fresh = await tts.scene_voice(sc, p.get("gender", "male"), out)
        if fresh:
            files[f"voice_{idx:02d}.mp3"] = audio
        voices[str(idx)] = [[w.text, round(w.start, 3), round(w.end, 3)] for w in words]
        parts.append(montage.Scene(clips[idx], audio, words))
    final = out / "final.mp4"
    total = await montage.assemble(parts, out / "montage", final)
    files["final.mp4"] = final
    return {"files": files, "duration": round(total, 2), "voices": voices}


STEPS = {"script": step_script, "hero": step_hero, "keyframes": step_keyframes, "render": step_render}


async def step_noop(p: dict[str, Any], progress: Progress) -> dict[str, Any]:
    """Пустой шаг для бенчмарка PyWorker и проверки связи."""
    return {"ok": True}


STEPS["noop"] = step_noop


# Нарезка Клипов — если на машине есть Clipmaker
try:
    from clips_step import CLIPMAKER, step_clips

    async def _clips(p: dict[str, Any], progress: Progress) -> dict[str, Any]:
        # Видеокарта одна: освобождаем её от моделей Студии, нарезка поднимет свои (Whisper + Ollama)
        await _comfy.free()
        llm.unload()
        return await step_clips(p, progress)

    if (CLIPMAKER / "cs2clips").exists():
        STEPS["clips"] = _clips
except ImportError:  # pragma: no cover
    pass
