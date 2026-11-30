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


OLLAMA_URL = os.environ.get("SCRIPT_OLLAMA_URL", "http://127.0.0.1:11435")
SCRIPT_MODEL = os.environ.get("SCRIPT_MODEL", "gemma4:26b-a4b-it-qat")


def chat_big(prompt: str, system: str | None = None, max_new_tokens: int = 4096, temperature: float = 0.8) -> str:
    """Большая текстовая модель (та же, что у Клипов). Сама освобождает видеопамять (keep_alive=0)."""
    import urllib.request

    body = {"model": SCRIPT_MODEL, "prompt": prompt, "system": system or "", "stream": False, "format": "json", "think": False,
            "keep_alive": 0, "options": {"temperature": temperature, "top_p": 0.9, "num_ctx": 12288,
                                         "num_predict": max_new_tokens}}
    req = urllib.request.Request(f"{OLLAMA_URL}/api/generate", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())["response"]


def script_json(prompt: str, system: str, validate, temperature: float) -> Any:
    """JSON от большой модели; если Ollama недоступна или не справилась — от Qwen3-VL."""
    unload()
    try:
        return chat_json(prompt, system=system, validate=validate, temperature=temperature, chat_fn=chat_big)
    except Exception as e:  # noqa: BLE001 — сценарий важнее модели
        ready = os.environ.get("READY_DIR", "/workspace/ready")
        if os.path.isdir(ready) and not os.path.exists(os.path.join(ready, "studio")):
            raise  # Qwen3-VL ещё качается в фоне — второй раз тянуть 17 ГБ и мешать установке нельзя
        log.warning("Большая модель не справилась (%s), беру %s", e, LLM_MODEL)
        return chat_json(prompt, system=system, validate=validate, temperature=temperature)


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
              validate=None, attempts: int = 3, chat_fn=None, **kw) -> Any:
    """chat + разбор JSON + своя проверка; при ошибке переспрашивает, показывая модели ошибку."""
    last_err = ""
    p = prompt
    for _ in range(attempts):
        raw = chat_fn(p, system=system, **kw) if chat_fn else chat(p, images=images, system=system, **kw)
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
