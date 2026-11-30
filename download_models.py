"""Скачивает модели в папки ComfyUI. Повторный запуск пропускает уже скачанное."""
from __future__ import annotations

import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

COMFY = Path(os.environ.get("COMFY_DIR", "/workspace/ComfyUI"))

FILES = [
    # (repo, путь в репозитории, папка ComfyUI)
    ("Comfy-Org/Qwen-Image_ComfyUI", "split_files/diffusion_models/qwen_image_fp8_e4m3fn.safetensors", "diffusion_models"),
    ("Comfy-Org/Qwen-Image_ComfyUI", "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors", "text_encoders"),
    ("Comfy-Org/Qwen-Image_ComfyUI", "split_files/vae/qwen_image_vae.safetensors", "vae"),
    ("Comfy-Org/Qwen-Image-Edit_ComfyUI", "split_files/diffusion_models/qwen_image_edit_2509_fp8_e4m3fn.safetensors", "diffusion_models"),
    ("lightx2v/Qwen-Image-Lightning", "Qwen-Image-Lightning-8steps-V1.0.safetensors", "loras"),
    ("lightx2v/Qwen-Image-Lightning", "Qwen-Image-Edit-2509/Qwen-Image-Edit-2509-Lightning-4steps-V1.0-bf16.safetensors", "loras"),
    ("Comfy-Org/Wan_2.2_ComfyUI_Repackaged", "split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors", "diffusion_models"),
    ("Comfy-Org/Wan_2.2_ComfyUI_Repackaged", "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors", "text_encoders"),
    ("Comfy-Org/Wan_2.2_ComfyUI_Repackaged", "split_files/vae/wan2.2_vae.safetensors", "vae"),
]


PARALLEL = int(os.environ.get("DOWNLOAD_PARALLEL", "4"))  # один поток HuggingFace не занимает весь канал


def fetch(repo: str, path: str, folder: str) -> None:
    name = Path(path).name
    dest = COMFY / "models" / folder / name
    if dest.exists() and dest.stat().st_size > 0:
        print(f"✓ {name}", flush=True)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"↓ {repo}/{path}", flush=True)
    # Качаем сразу в папку рядом и переносим: без второй копии в кэше HF (модели — десятки ГБ).
    # Папка у каждого файла своя: файлы качаются одновременно.
    tmp = dest.parent / f".dl_{name}"
    src = hf_hub_download(repo, path, local_dir=tmp)
    shutil.move(src, dest)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"✓ {name}", flush=True)


def fetch_llm(llm: str) -> None:
    print(f"↓ {llm}", flush=True)
    snapshot_download(llm, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
    print(f"✓ {llm}", flush=True)


def main() -> None:
    only = set(sys.argv[1:])  # можно ограничить: python download_models.py wan2.2
    with ThreadPoolExecutor(PARALLEL) as ex:
        jobs = [ex.submit(fetch, *f) for f in FILES if not only or any(o in Path(f[1]).name for o in only)]
        if not only or "llm" in only:
            jobs.append(ex.submit(fetch_llm, os.environ.get("LLM_MODEL", "Qwen/Qwen3-VL-8B-Instruct")))
        for j in jobs:
            j.result()


if __name__ == "__main__":
    main()
