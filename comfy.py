"""Клиент ComfyUI (HTTP API) и сборщики workflow.

Имена узлов и входов сверены с исходниками ComfyUI и официальными шаблонами
(image_qwen_image.json, image_qwen_image_edit_2509.json, video_wan2_2_5B_ti2v.json).
При старте сервер сверяет каждый workflow с /object_info и пишет расхождения в лог.
"""
from __future__ import annotations

import asyncio
import logging
import os
import random
import uuid
from pathlib import Path
from typing import Any

import aiohttp

log = logging.getLogger(__name__)

COMFY_URL = os.environ.get("COMFY_URL", "http://127.0.0.1:8188")

# --- файлы моделей (кладутся download_models.py) ---
QWEN_T2I = "qwen_image_fp8_e4m3fn.safetensors"
QWEN_EDIT = "qwen_image_edit_2509_fp8_e4m3fn.safetensors"
QWEN_TE = "qwen_2.5_vl_7b_fp8_scaled.safetensors"
QWEN_VAE = "qwen_image_vae.safetensors"
QWEN_T2I_LORA = "Qwen-Image-Lightning-8steps-V1.0.safetensors"
QWEN_EDIT_LORA = "Qwen-Image-Edit-2509-Lightning-4steps-V1.0-bf16.safetensors"
WAN_UNET = "wan2.2_ti2v_5B_fp16.safetensors"
WAN_TE = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
WAN_VAE = "wan2.2_vae.safetensors"

WAN_NEGATIVE = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，"
    "丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，"
    "杂乱的背景，三条腿，背景人很多，倒着走"
)

WAN_STEPS = int(os.environ.get("WAN_STEPS", "20"))
WAN_CFG = float(os.environ.get("WAN_CFG", "5.0"))
WAN_W, WAN_H, WAN_FRAMES, WAN_FPS = 704, 1280, 121, 24.0
FRAME_W, FRAME_H = 928, 1664  # 9:16 для Qwen-Image
SHEET_W, SHEET_H = 1664, 928  # лист персонажа — горизонтальный


def seed() -> int:
    return random.randint(1, 2**31 - 1)


def wf_text_to_image(prompt: str, width: int, height: int, seed_: int, negative: str = "") -> dict[str, Any]:
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": QWEN_T2I, "weight_dtype": "default"}},
        "10": {"class_type": "LoraLoaderModelOnly",
               "inputs": {"model": ["1", 0], "lora_name": QWEN_T2I_LORA, "strength_model": 1.0}},
        "2": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["10", 0], "shift": 3.1}},
        "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": QWEN_TE, "type": "qwen_image", "device": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": QWEN_VAE}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": prompt}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": negative}},
        "7": {"class_type": "EmptySD3LatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
        "8": {"class_type": "KSampler", "inputs": {
            "model": ["2", 0], "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["7", 0],
            "seed": seed_, "steps": 8, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["4", 0]}},
        "11": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": "t2i"}},
    }


def wf_edit(prompt: str, ref_images: list[str], seed_: int, width: int = FRAME_W, height: int = FRAME_H) -> dict[str, Any]:
    """Qwen-Image-Edit-2509: новый кадр с персонажем из ref_images (1–3 загруженных в ComfyUI файла).

    Латент пустой нужного размера (кадр 9:16), а не VAEEncode первой картинки: нам нужен новый кадр,
    а не правка листа персонажа. Если качество окажется хуже — переключить KEYFRAME_LATENT=ref.
    """
    wf: dict[str, Any] = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": QWEN_EDIT, "weight_dtype": "default"}},
        "10": {"class_type": "LoraLoaderModelOnly",
               "inputs": {"model": ["1", 0], "lora_name": QWEN_EDIT_LORA, "strength_model": 1.0}},
        "2": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["10", 0], "shift": 3.0}},
        "3": {"class_type": "CFGNorm", "inputs": {"model": ["2", 0], "strength": 1.0, "pre_cfg": False}},
        "4": {"class_type": "CLIPLoader", "inputs": {"clip_name": QWEN_TE, "type": "qwen_image", "device": "default"}},
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": QWEN_VAE}},
        "9": {"class_type": "FluxKontextImageScale", "inputs": {"image": ["20", 0]}},
    }
    enc_pos: dict[str, Any] = {"clip": ["4", 0], "prompt": prompt, "vae": ["5", 0], "image1": ["9", 0]}
    enc_neg: dict[str, Any] = {"clip": ["4", 0], "prompt": "", "vae": ["5", 0], "image1": ["9", 0]}
    for i, name in enumerate(ref_images[:3]):
        nid = str(20 + i)
        wf[nid] = {"class_type": "LoadImage", "inputs": {"image": name}}
        if i > 0:
            enc_pos[f"image{i + 1}"] = [nid, 0]
            enc_neg[f"image{i + 1}"] = [nid, 0]
    wf["11"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": enc_pos}
    wf["12"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": enc_neg}
    if os.environ.get("KEYFRAME_LATENT", "empty") == "ref":
        wf["15"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["9", 0], "vae": ["5", 0]}}
    else:
        wf["15"] = {"class_type": "EmptySD3LatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}}
    wf["13"] = {"class_type": "KSampler", "inputs": {
        "model": ["3", 0], "positive": ["11", 0], "negative": ["12", 0], "latent_image": ["15", 0],
        "seed": seed_, "steps": 4, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}}
    wf["14"] = {"class_type": "VAEDecode", "inputs": {"samples": ["13", 0], "vae": ["5", 0]}}
    wf["16"] = {"class_type": "SaveImage", "inputs": {"images": ["14", 0], "filename_prefix": "edit"}}
    return wf


def wf_image_to_video(prompt: str, start_image: str, seed_: int) -> dict[str, Any]:
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": WAN_UNET, "weight_dtype": "default"}},
        "2": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["1", 0], "shift": 8.0}},
        "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": WAN_TE, "type": "wan", "device": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": WAN_VAE}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": prompt}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": WAN_NEGATIVE}},
        "7": {"class_type": "LoadImage", "inputs": {"image": start_image}},
        "8": {"class_type": "Wan22ImageToVideoLatent", "inputs": {
            "vae": ["4", 0], "width": WAN_W, "height": WAN_H, "length": WAN_FRAMES, "batch_size": 1,
            "start_image": ["7", 0]}},
        "9": {"class_type": "KSampler", "inputs": {
            "model": ["2", 0], "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["8", 0],
            "seed": seed_, "steps": WAN_STEPS, "cfg": WAN_CFG, "sampler_name": "uni_pc", "scheduler": "simple",
            "denoise": 1.0}},
        "10": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["4", 0]}},
        "11": {"class_type": "CreateVideo", "inputs": {"images": ["10", 0], "fps": WAN_FPS}},
        "12": {"class_type": "SaveVideo", "inputs": {
            "video": ["11", 0], "filename_prefix": "video/wan", "format": "mp4", "format.codec": "h264"}},
    }


class ComfyError(RuntimeError):
    pass


class Comfy:
    def __init__(self, base_url: str = COMFY_URL):
        self.base = base_url.rstrip("/")
        self.client_id = uuid.uuid4().hex

    async def wait_ready(self, timeout: float = 900) -> None:
        deadline = asyncio.get_running_loop().time() + timeout
        async with aiohttp.ClientSession() as s:
            while True:
                try:
                    async with s.get(f"{self.base}/system_stats", timeout=aiohttp.ClientTimeout(total=5)) as r:
                        if r.status == 200:
                            return
                except aiohttp.ClientError:
                    pass
                except asyncio.TimeoutError:
                    pass
                if asyncio.get_running_loop().time() > deadline:
                    raise ComfyError("ComfyUI не поднялся")
                await asyncio.sleep(2)

    async def validate(self, workflows: dict[str, dict[str, Any]]) -> list[str]:
        """Сверяет workflow с /object_info. Возвращает список проблем (пустой — всё ок)."""
        async with aiohttp.ClientSession() as s:
            async with s.get(f"{self.base}/object_info") as r:
                info = await r.json()
        problems = []
        for wf_name, wf in workflows.items():
            for nid, node in wf.items():
                ct = node["class_type"]
                if ct not in info:
                    problems.append(f"{wf_name}/{nid}: нет узла {ct}")
                    continue
                required = info[ct].get("input", {}).get("required", {})
                for key in required:
                    if key not in node["inputs"] and not any(k.startswith(key + ".") for k in node["inputs"]):
                        problems.append(f"{wf_name}/{nid} {ct}: не задан обязательный вход {key}")
        return problems

    async def upload_image(self, path: Path) -> str:
        async with aiohttp.ClientSession() as s:
            form = aiohttp.FormData()
            form.add_field("image", path.read_bytes(), filename=path.name, content_type="image/png")
            form.add_field("overwrite", "true")
            async with s.post(f"{self.base}/upload/image", data=form) as r:
                if r.status != 200:
                    raise ComfyError(f"upload {r.status}: {await r.text()}")
                data = await r.json()
        return data["name"] if not data.get("subfolder") else f"{data['subfolder']}/{data['name']}"

    async def free(self, need_gb: float = 18.0, timeout: float = 45.0) -> None:
        """Выгрузить модели ComfyUI из видеопамяти (перед запуском LLM) и дождаться, пока память освободится.

        ComfyUI выполняет /free не сразу, а в своём цикле — без ожидания LLM ловит нехватку памяти.
        """
        loop = asyncio.get_running_loop()
        async with aiohttp.ClientSession() as s:
            try:
                await s.post(f"{self.base}/free", json={"unload_models": True, "free_memory": True})
            except aiohttp.ClientError:
                log.warning("Не удалось освободить память ComfyUI")
                return
            deadline = loop.time() + timeout
            while loop.time() < deadline:
                try:
                    async with s.get(f"{self.base}/system_stats") as r:
                        dev = (await r.json())["devices"][0]
                    if dev.get("vram_free", 0) / 1e9 >= need_gb:
                        return
                except Exception:  # noqa: BLE001
                    pass
                await asyncio.sleep(1.0)
            log.warning("ComfyUI не освободил видеопамять за %.0f с", timeout)

    async def run(self, workflow: dict[str, Any], out_dir: Path, timeout: float = 1800) -> list[Path]:
        """Запускает workflow, ждёт окончания, скачивает все выходные файлы в out_dir."""
        out_dir.mkdir(parents=True, exist_ok=True)
        async with aiohttp.ClientSession() as s:
            async with s.post(f"{self.base}/prompt", json={"prompt": workflow, "client_id": self.client_id}) as r:
                body = await r.json(content_type=None)
                if r.status != 200 or "prompt_id" not in body:
                    raise ComfyError(f"/prompt {r.status}: {str(body)[:2000]}")
                pid = body["prompt_id"]
            loop = asyncio.get_running_loop()
            deadline = loop.time() + timeout
            hist = None
            while loop.time() < deadline:
                async with s.get(f"{self.base}/history/{pid}") as r:
                    data = await r.json(content_type=None)
                if pid in data:
                    hist = data[pid]
                    status = hist.get("status", {})
                    if status.get("completed") or status.get("status_str") in ("success", "error"):
                        break
                await asyncio.sleep(1.0)
            if hist is None:
                raise ComfyError(f"Таймаут workflow {pid}")
            status = hist.get("status", {})
            if status.get("status_str") == "error":
                raise ComfyError(f"Ошибка workflow: {str(status.get('messages'))[-2000:]}")
            files: list[Path] = []
            for node_out in hist.get("outputs", {}).values():
                for items in node_out.values():
                    if not isinstance(items, list):
                        continue
                    for it in items:
                        if isinstance(it, dict) and "filename" in it and it.get("type", "output") == "output":
                            params = {"filename": it["filename"], "subfolder": it.get("subfolder", ""), "type": "output"}
                            async with s.get(f"{self.base}/view", params=params) as r:
                                if r.status != 200:
                                    raise ComfyError(f"/view {r.status} для {it['filename']}")
                                dest = out_dir / f"{uuid.uuid4().hex[:8]}_{Path(it['filename']).name}"
                                dest.write_bytes(await r.read())
                                files.append(dest)
            if not files:
                raise ComfyError("Workflow ничего не сохранил")
            return files
