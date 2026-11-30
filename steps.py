"""Шаги Студии. Каждый шаг: payload (dict) → result (dict). Файлы в result["files"] = {имя: путь}."""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import uuid
from pathlib import Path
from typing import Any, Callable

import comfy
import llm
import montage
import tts
import writer

log = logging.getLogger(__name__)

WORK = Path(os.environ.get("WORK_DIR", "/workspace/work"))
QC_ENABLED = os.environ.get("QC_ENABLED", "1") == "1"
QC_RETRIES = int(os.environ.get("QC_RETRIES", "2"))
SECONDS_PER_SCENE = 5
# Второй проход «редактор»: на qwen3 30B текст не улучшает (замер 29.11.2026), выключен
WRITER = os.environ.get("WRITER", "1") == "1"  # пошаговый сценарист (writer.py)
SCRIPT_EDITOR = os.environ.get("SCRIPT_EDITOR", "0") == "1"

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
      "narration": "русский текст озвучки этой сцены, 9–13 слов",
      "visual": "English. What is in the frame: the character (call them 'the character'), action, setting, lighting, camera angle. 25-50 words. No text or captions in the image.",
      "motion": "English. What moves during these 5 seconds and how the camera moves. 10-25 words.",
      "hero_in_frame": true если герой виден в кадре, false если в кадре только предмет, место или крупный план
    }
  ]
}
Правила:
- Ровно {n} сцен, каждая длится около 5 секунд.
- Герой в кадре не меньше чем в двух третях сцен. В visual называй его только 'the character', без имени.
- Если сцена про предмет, место или явление, ставь hero_in_frame: false и не упоминай в visual героя и людей.
- Один цельный кадр: без split screen, коллажей и половин экрана, без вида изнутри тела и крупного рта.
- Сцены связаны в одну историю, а не набор разрозненных картинок.
- Не используй реальных знаменитостей, бренды, насилие, 18+.
- Первая фраза — крючок: конкретное странное событие или факт. Не начинай с «Жил-был», «Представьте», «Сегодня».
- В каждой фразе есть КОНКРЕТИКА: кто что сделал, предмет, место, число или причина. Зритель с закрытыми глазами должен понять сюжет только по озвучке.
- Запрещены афоризмы и пустые красивости: «он сам свет», «это не конец, а начало», «мир изменился», обороты «не X, а Y» и «X — это Y».
- Если тема познавательная — только настоящие проверяемые факты, без выдумок.
- Пример хорошей истории: «Старый почтальон десять лет носил письма в дом, где никто не жил.» → «Однажды дверь открыла девочка и протянула ему пачку всех этих писем.» → «На каждом конверте его же почерком было написано: прочти завтра.» Так же: событие → следствие → открытие.
- Каждая следующая сцена меняет ситуацию: новое препятствие, решение или открытие. Финал неожиданный, но логичный.
- visual: одно ясное действие одного-двух персонажей или один предмет, без толпы и мелких предметов в руках.
- motion: ОДНО простое медленное движение героя и спокойная камера (static или slow push-in). Без бега, прыжков,
  танцев, поворотов вокруг себя, быстрых жестов, превращений и появления новых персонажей: нейросеть их искажает.
"""

EDITOR_TASK = """Ты строгий редактор коротких роликов. Вот черновик сценария (JSON):
{draft}

Тема клиента: «{brief}».
Проверь каждую фразу озвучки и ПЕРЕПИШИ слабые, хорошие оставь:
1. В фразе нет события, факта или причины (только красивые слова) — замени на конкретное действие или факт.
2. Обороты «не X, а Y», «X — это Y», рубленые фразы короче 8 слов — перепиши обычным живым предложением, как в разговоре.
3. Пересказ одними озвучками должен быть понятной историей: завязка → помеха → решение → неожиданный финал, без провалов.
4. Ошибки русского языка, странные сочетания слов и выдуманные факты исправь.
5. visual показывает ровно то, о чём говорит фраза; motion простой и спокойный.
Сохрани тему, героя, число сцен и поле narrator_gender. hero.look не меняй.
"""


def _validate_script(n: int, min_words: int = 1):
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
            words = len(s["narration"].split())
            if words > 18:
                raise ValueError(f"сцена {i + 1}: озвучка длиннее 18 слов")
            if words < min_words:
                raise ValueError(f"сцена {i + 1}: озвучка короче {min_words} слов, допиши конкретику")
    return check


def normalize_script(script: dict[str, Any]) -> dict[str, Any]:
    """Отметка «герой в кадре» есть у каждой сцены; разделённый экран убираем (герой в нём раздваивается)."""
    for s in script["scenes"]:
        visual = re.sub(r"\bsplit[- ]?screen\b[:.,]?\s*", "", s["visual"], flags=re.I).strip()
        s["visual"] = visual or s["visual"]
        flag = s.get("hero_in_frame")
        if not isinstance(flag, bool):
            flag = True
        # Модель забыла снять отметку или, наоборот, назвала героя в сцене «без героя»
        s["hero_in_frame"] = flag or "the character" in s["visual"].lower()
    return script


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
    fmt = "\n" + SCRIPT_FORMAT.replace("{n}", str(n))
    ours = p.get("mode") != "own_script" and not (p.get("previous") and p.get("feedback"))
    check = _validate_script(n, 7 if ours else 1)
    script = None
    if ours and WRITER:
        try:
            llm.unload()
            script = await asyncio.to_thread(writer.write_script, p["brief"], n, progress, fmt, check,
                                             p.get("genre") or "")
        except Exception as e:  # noqa: BLE001 — есть запасной способ
            log.warning("Пошаговый сценарист не справился, пишу одним запросом: %s", e)
        finally:
            await asyncio.to_thread(writer.free_vram)
    if script is not None:
        log.info("Сценарий: %s", script.pop("_writer", None))
        return {"script": normalize_script(script)}
    script = await asyncio.to_thread(llm.script_json, task + fmt, SCRIPT_SYSTEM, check, 0.8)
    # Редактор правит только придуманные нами сценарии: свой текст клиента и его правки не переписываем
    if ours and SCRIPT_EDITOR:
        progress("редактирую сценарий")
        try:
            edited = await asyncio.to_thread(llm.script_json, editor_prompt(script, p.get("brief", "")) + fmt,
                                             SCRIPT_SYSTEM, check, 0.5)
            edited["hero"], edited["narrator_gender"] = script["hero"], script["narrator_gender"]
            script = edited
        except Exception as e:  # noqa: BLE001 — черновик уже годный
            log.warning("Редактор сценария не справился, оставляю черновик: %s", e)
    return {"script": normalize_script(script)}


def editor_prompt(script: dict[str, Any], brief: str) -> str:
    return EDITOR_TASK.replace("{brief}", brief).replace("{draft}", json.dumps(script, ensure_ascii=False))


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
async def _qc_frame(hero: Path | None, frame: Path, visual: str) -> dict[str, Any]:
    await _comfy.free()
    prompt = (
        "The image is a generated frame for a video scene WITHOUT the main character.\n"
        f"Scene description: {visual}\n"
        "Check it strictly and answer ONLY JSON: {\"matches_scene\": bool, \"defects\": [list of serious visible defects: "
        "people or faces that the description does not mention, broken objects, garbled text or watermarks], \"ok\": bool}. "
        "ok = matches_scene and no serious defects."
    ) if hero is None else (
        "Image 1 is the reference sheet of the main character. Image 2 is a generated frame for a video scene.\n"
        f"Scene description: {visual}\n"
        "Check image 2 strictly and answer ONLY JSON: {\"same_character\": bool, \"matches_scene\": bool, "
        "\"defects\": [list of serious visible defects: extra or missing limbs/fingers, deformed face, duplicated "
        "main character, broken anatomy, garbled text or watermarks], \"ok\": bool}. "
        "ok = same_character and matches_scene and no serious defects."
    )
    try:
        imgs = [_open_image(frame)] if hero is None else [_open_image(hero), _open_image(frame)]
        r = await asyncio.to_thread(llm.chat_json, prompt, images=imgs,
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
    # Сначала кадры с героем, потом без него: у них разные модели, лишняя перезагрузка стоит времени
    scenes = sorted(p["scenes"], key=lambda s: (not s.get("hero_in_frame", True), int(s["index"])))
    for k, sc in enumerate(scenes):
        idx = int(sc["index"])
        with_hero = bool(sc.get("hero_in_frame", True))
        prompt = (f"{sc['visual']} Art style: {p['style']}. Vertical 9:16 cinematic composition, high detail, "
                  "no people, no faces, no text, no captions.") if not with_hero else (f"The character from image 1, exactly the same face, hair, body and outfit. New scene: {sc['visual']} "
                  f"Art style: {p['style']}. Vertical 9:16 cinematic composition, high detail, no text, no captions.")
        best, verdict = None, None
        for attempt in range(1 + (QC_RETRIES if QC_ENABLED else 0)):
            progress(f"кадр {k + 1} из {len(scenes)}" + (f", попытка {attempt + 1}" if attempt else ""))
            llm.unload()
            wf = (comfy.wf_edit(prompt, [hero_name], comfy.seed()) if with_hero else
                  comfy.wf_text_to_image(prompt, comfy.FRAME_W, comfy.FRAME_H, comfy.seed()))
            frame = (await _comfy.run(wf, out / f"f{idx}"))[0]
            best = frame
            if not QC_ENABLED:
                break
            verdict = await _qc_frame(hero if with_hero else None, frame, sc["visual"])
            if verdict.get("ok"):
                break
        files[f"frame_{idx:02d}.png"] = best  # type: ignore[assignment]
        if verdict is not None:
            qc[str(idx)] = verdict
    llm.unload()
    return {"files": files, "qc": qc}


# ---------------------------------------------------------------- видео
QC_CLIP_PASS = 7  # оценка из 10, с которой клип принимается без повтора


def clip_score(r: Any) -> int:
    """Оценка 0–10 из ответа проверки. Непонятный ответ не считаем браком (повтор оплачивает клиент)."""
    if not isinstance(r, dict):
        return 10
    try:
        score = max(0, min(10, int(r["score"])))
    except (KeyError, TypeError, ValueError):
        score = 10 if r.get("ok", True) else 4
    return min(score, 5) if r.get("melting") is True else score


async def _qc_clip(start: Path, clip: Path, work: Path) -> int:
    """Сравнивает 5 кадров клипа с исходным кадром: поплыло ли лицо, тело, фон. Возвращает 0–10."""
    frames = await montage.sample_frames(clip, work / f"qc_{clip.parent.name}_{clip.stem}", n=5)
    await _comfy.free()
    imgs = [_open_image(start)] + [_open_image(f) for f in frames]
    prompt = ("Image 1 is the approved start frame of a video shot. Images 2-6 are later frames of that shot in order. "
              "Compare them with image 1. Answer ONLY JSON {\"melting\": bool, \"defects\": [..], \"score\": 0-10}. "
              "melting=true if the face, hands or body deform, merge or smear, limbs appear or vanish, or the character "
              "becomes someone else. Motion blur, camera movement and a changed pose are NOT defects. "
              "score: 10 = clean and consistent, 7 = tiny flaws, 4 = clearly visible deformation, 0 = broken.")
    same_prompt = ("Two images. Image 1: the start of a shot. Image 2: the end of the same shot. Compare the MAIN character: "
                   "species, face, hair or fur, clothes and their colors. Pose, expression and camera may differ. "
                   "Answer ONLY JSON {\"first\": \"short description\", \"second\": \"short description\", \"same\": bool}.")
    try:
        score = clip_score(await asyncio.to_thread(llm.chat_json, prompt, images=imgs, temperature=0.0,
                                                   max_new_tokens=300))
        # Подмену героя общий вопрос не замечает — спрашиваем отдельно по двум кадрам
        pair = await asyncio.to_thread(llm.chat_json, same_prompt, images=[imgs[0], imgs[-1]], temperature=0.0,
                                       max_new_tokens=200)
        if isinstance(pair, dict) and pair.get("same") is False:
            score = min(score, 3)
        return score
    except Exception as e:  # noqa: BLE001
        log.warning("QC клипа не удался: %s", e)
        return 10


async def step_render(p: dict[str, Any], progress: Progress) -> dict[str, Any]:
    """Генерирует клипы для сцен из regen (все, если regen нет), озвучку и финальный монтаж.

    Каждая сцена: {index, narration, visual, motion, frame_png?(b64), clip_mp4?(b64 — готовый клип), feedback?}
    """
    out = WORK / uuid.uuid4().hex
    scenes = sorted(p["scenes"], key=lambda s: int(s["index"]))
    regen = set(p.get("regen") or [int(s["index"]) for s in scenes])
    files: dict[str, Path] = {}
    clips: dict[int, Path] = {}
    todo = [s for s in scenes if int(s["index"]) in regen]
    for k, sc in enumerate(todo):
        idx = int(sc["index"])
        frame = b64_to_file(sc["frame_png"], out / f"frame_{idx:02d}.png")
        name = await _comfy.upload_image(frame)
        keep = ("The face, body proportions, clothes and background stay" if sc.get("hero_in_frame", True)
                else "No people appear. The objects and background stay")
        motion = (f"{sc['motion']} {sc['visual']} Art style: {p['style']}. Slow, subtle, natural motion. {keep} "
                  "stable and identical to the first frame. Steady camera.")
        if sc.get("feedback"):
            motion += f" Important: {sc['feedback']}"
        clip, best = None, -1
        for attempt in range(1 + (1 if QC_ENABLED else 0)):
            progress(f"видео сцены {k + 1} из {len(todo)}" + (", повтор" if attempt else ""))
            llm.unload()
            got = (await _comfy.run(comfy.wf_image_to_video(motion, name, comfy.seed()), out / f"c{idx}_{attempt}",
                                    timeout=3600))[0]
            score = await _qc_clip(frame, got, out) if QC_ENABLED else 10
            if score > best:  # из двух попыток берём лучшую, а не последнюю
                clip, best = got, score
            if score >= QC_CLIP_PASS:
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
    spoken = await tts.voice_all(scenes, p.get("gender", "male"), out)
    for sc in scenes:
        idx = int(sc["index"])
        audio, words, fresh = spoken[idx]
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
    from clips_step import CLIPMAKER, step_clip_edit, step_clips

    async def _clips(p: dict[str, Any], progress: Progress) -> dict[str, Any]:
        if os.environ.get("SKIP_STUDIO") != "1":
            # Видеокарта одна: освобождаем её от моделей Студии, нарезка поднимет свои (Whisper + Ollama)
            await _comfy.free()
            llm.unload()
        return await step_clips(p, progress)

    if (CLIPMAKER / "cs2clips").exists():
        STEPS["clips"] = _clips
        STEPS["clip_edit"] = step_clip_edit
except ImportError:  # pragma: no cover
    pass
