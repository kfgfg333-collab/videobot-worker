"""Qwen3-VL (текст + картинки) через transformers: сценарии и проверка кадров.

Модель грузится лениво и выгружается перед тяжёлыми шагами ComfyUI, чтобы хватило 24 ГБ видеопамяти.
"""
from __future__ import annotations

import gc
import json
import logging
import os
import re
import threading
from typing import Any

log = logging.getLogger(__name__)

LLM_MODEL = os.environ.get("LLM_MODEL", "Qwen/Qwen3-VL-8B-Instruct")
_lock = threading.Lock()
_model = None
_processor = None


def _load():
    global _model, _processor
    if _model is None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        log.info("Загружаю LLM %s", LLM_MODEL)
        _processor = AutoProcessor.from_pretrained(LLM_MODEL)
        _model = AutoModelForImageTextToText.from_pretrained(LLM_MODEL, dtype=torch.bfloat16, device_map="cuda")
        _model.eval()
    return _model, _processor


def unload() -> None:
    global _model, _processor
    with _lock:
        if _model is None:
            return
        import torch

        _model = None
        _processor = None
        gc.collect()
        torch.cuda.empty_cache()
        log.info("LLM выгружена")


def chat(prompt: str, images: list[Any] | None = None, system: str | None = None,
         max_new_tokens: int = 2048, temperature: float = 0.7) -> str:
    """Синхронный вызов (запускать через asyncio.to_thread). images — PIL.Image."""
    import torch

    with _lock:
        model, proc = _load()
        content: list[dict[str, Any]] = [{"type": "image", "image": im} for im in (images or [])]
        content.append({"type": "text", "text": prompt})
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": [{"type": "text", "text": system}]})
        messages.append({"role": "user", "content": content})
        inputs = proc.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                          return_dict=True, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                                 temperature=max(temperature, 0.01), top_p=0.9)
        trimmed = out[:, inputs["input_ids"].shape[1]:]
        return proc.batch_decode(trimmed, skip_special_tokens=True)[0].strip()


def extract_json(text: str) -> Any:
    """Достаёт JSON из ответа модели (с ```json``` или без)."""
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1)
    start = min([i for i in (text.find("{"), text.find("[")) if i >= 0], default=-1)
    if start < 0:
        raise ValueError("В ответе нет JSON")
    end = max(text.rfind("}"), text.rfind("]"))
    return json.loads(text[start:end + 1])


def chat_json(prompt: str, images: list[Any] | None = None, system: str | None = None,
              validate=None, attempts: int = 3, **kw) -> Any:
    """chat + разбор JSON + своя проверка; при ошибке переспрашивает, показывая модели ошибку."""
    last_err = ""
    p = prompt
    for _ in range(attempts):
        raw = chat(p, images=images, system=system, **kw)
        try:
            data = extract_json(raw)
            if validate:
                validate(data)
            return data
        except Exception as e:  # noqa: BLE001
            last_err = f"{type(e).__name__}: {e}"
            log.warning("LLM вернула плохой JSON: %s", last_err)
            p = prompt + f"\n\nТвой прошлый ответ был отклонён: {last_err}. Верни ТОЛЬКО корректный JSON."
    raise ValueError(f"LLM не смогла вернуть корректный JSON: {last_err}")
