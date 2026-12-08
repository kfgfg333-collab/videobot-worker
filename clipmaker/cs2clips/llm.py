from __future__ import annotations

import json
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import requests

from .config import Config
from .detect import Candidate
from .transcribe import Segment, plain_text
from .util import log, warn

TYPES = (
    "funny",
    "hype",
    "fail",
    "rage",
    "skill",
    "emotional",
    "story",
    "reaction",
    "general",
)
MOODS = ("tense", "hype", "funny", "epic", "chill")

SYSTEM = (
    "Ты редактор коротких вертикальных видео (TikTok/Shorts) из стримов и видео. "
    "Ты получаешь фрагменты с таймкодами и распознанной речью с пометками "
    "«Стример: …» и «В видео/другой: …». Главное — реакция и слова стримера, "
    "чужое видео — контекст. Твоя задача — честно оценить фрагмент, сначала одной "
    "фразой сформулировать суть происходящего и реакцию стримера (summary), а затем "
    "придумать 3 цепляющие подводки (hooks), 3 названия (titles) и описание. "
    "Опирайся строго на то, что реально звучит в речи, без выдуманных имён и фактов. "
    "Отвечай строго JSON без пояснений."
)


@dataclass
class ClipPlan:
    candidate: Candidate
    rank: float = 0.0
    kind: str = "general"
    mood: str = "hype"
    hook: str = ""
    title: str = ""
    description: str = ""
    reason: str = ""
    tags: list[str] = field(default_factory=list)
    llm_score: float | None = None
    summary: str = ""
    hook_candidates: list[tuple[str, bool, str]] = field(default_factory=list)
    title_candidates: list[tuple[str, bool, str]] = field(default_factory=list)


def _api(
    cfg: Config, path: str, payload: dict | None = None, timeout: int | None = None
):
    url = cfg.llm_base_url + path
    if payload is None:
        return requests.get(url, timeout=5)
    return requests.post(url, json=payload, timeout=timeout or cfg.llm_timeout)


def available(cfg: Config) -> bool:
    if not cfg.llm_enabled:
        return False
    try:
        response = _api(cfg, "/api/tags")
        if response.status_code != 200:
            warn(f"Ollama отвечает {response.status_code} — работаю без LLM")
            return False
        models = [m.get("name", "") for m in response.json().get("models", [])]
    except Exception:
        warn(
            f"Ollama недоступна ({cfg.llm_base_url}) — работаю без LLM, хуки будут шаблонные"
        )
        return False

    def base(name: str) -> str:
        return name.split(":")[0]

    if any(base(m) == base(cfg.llm_model) for m in models):
        return True
    warn(
        f"в Ollama нет модели {cfg.llm_model}. Установите: ollama pull {cfg.llm_model}"
    )
    return False


def preload(cfg: Config) -> None:
    """Загружает модель в видеопамять заранее, пока идёт распознавание (на машине с 24 ГБ помещаются обе)."""
    if os.environ.get("CS2CLIPS_LLM_KEEP") and cfg.llm_enabled:
        try:
            _ask(cfg, "Ответь {}", schema={"type": "object", "properties": {}}, num_predict=4)
        except Exception as exc:  # noqa: BLE001
            warn(f"модель заранее не загрузилась ({type(exc).__name__})")


def _extract_json(text: str) -> dict | None:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    blob = text[start : end + 1]
    for attempt in (blob, blob.replace(",\n}", "}").replace(",}", "}")):
        try:
            data = json.loads(attempt)
            return data if isinstance(data, dict) else None
        except ValueError:
            continue
    return None


SCHEMA = {
    "type": "object",
    "properties": {
        "keep": {"type": "boolean"},
        "score": {"type": "integer", "minimum": 0, "maximum": 10},
        "type": {"type": "string", "enum": list(TYPES)},
        "mood": {"type": "string", "enum": list(MOODS)},
        "summary": {"type": "string"},
        "hooks": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 3,
            "maxItems": 3,
        },
        "titles": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 3,
            "maxItems": 3,
        },
        "description": {"type": "string"},
        "reason": {"type": "string"},
        "tags": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "keep",
        "score",
        "type",
        "mood",
        "summary",
        "hooks",
        "titles",
        "description",
        "reason",
        "tags",
    ],
}

# То, что модель иногда копирует из описания полей вместо ответа.
PLACEHOLDERS = {
    "текст",
    "text",
    "тег",
    "tag",
    "string",
    "hook",
    "title",
    "description",
    "описание",
    "reason",
    "...",
}


BOUNDS_SYSTEM = (
    "Ты редактор коротких вертикальных видео (TikTok/Shorts) из стримов. "
    "По пронумерованным фразам речи с пометками «Стример: …» и «В видео/другой: …» "
    "ты выбираешь законченный эпизод вокруг пика: начало с завязкой, конец с развязкой "
    "или реакцией. Главное — реакция и слова стримера, чужое видео — контекст. "
    "Отвечай строго JSON без пояснений."
)

BOUNDS_SCHEMA = {
    "type": "object",
    "properties": {
        "start_idx": {"type": "integer", "minimum": 0},
        "end_idx": {"type": "integer", "minimum": 0},
        "reason": {"type": "string"},
    },
    "required": ["start_idx", "end_idx", "reason"],
}


def _ask(
    cfg: Config,
    prompt: str,
    schema: dict | None = None,
    system: str | None = None,
    temperature: float = 0.5,
    num_predict: int = 850,
    timeout: int | None = None,
) -> dict | None:
    payload = {
        "model": cfg.llm_model,
        "system": system or SYSTEM,
        "prompt": prompt,
        "stream": False,
        # Модели с режимом размышления (Gemma 4, Qwen 3.8) без этого тратят весь ответ на рассуждения
        **({"think": False} if cfg.llm_model.startswith(("gemma4", "qwen3.8", "qwen3.6")) else {}),
        "format": schema or SCHEMA,
        "keep_alive": os.environ.get("CS2CLIPS_LLM_KEEP", "2m"),
        "options": {
            "temperature": temperature,
            "top_p": 0.9,
            "num_predict": num_predict,
            "num_ctx": cfg.llm_ctx,  # одинаковый во всех запросах: смена перезагружает модель
            "num_gpu": 99,
        },
    }
    try:
        response = _api(cfg, "/api/generate", payload, timeout=timeout)
    except Exception as exc:
        warn(f"LLM: запрос не прошёл ({type(exc).__name__}: {exc})")
        return None
    if response.status_code != 200:
        warn(f"LLM: HTTP {response.status_code}: {response.text[:200]}")
        return None
    data = response.json()
    return _extract_json(data.get("response", ""))


def _phrase_bounds_info(numbered_text: str, peak_rel: float) -> tuple[int, int]:
    best_idx = 0
    best_dist = float("inf")
    last_idx = 0
    for line in numbered_text.splitlines():
        m = re.match(r"^\s*\[(\d+)\]\s*([\d.]+)[–-]([\d.]+)", line)
        if not m:
            continue
        idx = int(m.group(1))
        last_idx = max(last_idx, idx)
        s, e = float(m.group(2)), float(m.group(3))
        dist = max(0.0, s - peak_rel, peak_rel - e)
        if dist < best_dist:
            best_dist = dist
            best_idx = idx
    return best_idx, last_idx


BOUNDS_PROMPT = """Ниже пронумерованные фразы фрагмента (в квадратных скобках [N] — номер фразы, дальше — время в секундах от начала окна и кто говорит: «Стример» или «В видео/другой»):
<<<
{numbered_text}
>>>

Всего фраз: от [0] до [{last_idx}]. Главный пик на {peak_rel:.1f} с — это фраза [{peak_idx}].

Главное — реакция и слова стримера («Стример»), реплики из чужого видео («В видео/другой») — это только контекст (можно захватить в завязку, если на них отвечает стример).

Выбери законченный эпизод вокруг пика:
- start_idx: номер фразы [N] для начала (0 <= start_idx <= {peak_idx}). С этой фразы зритель решает, смотреть ли дальше: начни с самой цепляющей фразы завязки (вопрос, неожиданное заявление, конфликт, начало события), без раскачки, приветствий и «ну короче». При этом должно быть понятно, о чём речь;
- end_idx: номер фразы [N] для конца ({peak_idx} <= end_idx <= {last_idx}) — сразу после развязки или самой сильной реакции. Не обрывай мысль на полуслове и не тяни хвост, где тема уже сменилась;
- длительность от начала start_idx до конца end_idx: желательно {prefer_min:.0f}–{prefer_max:.0f} с, обязательно в пределах {min_len:.0f}–{max_len:.0f} с;
- в start_idx и end_idx пиши именно номера фраз (от 0 до {last_idx}), НЕ секунды.

Верни JSON с полями start_idx, end_idx и reason."""


def ask_bounds(
    cfg: Config,
    numbered_text: str,
    peak_rel: float,
    prefer_min: float,
    prefer_max: float,
    min_len: float,
    max_len: float,
    peak_idx: int | None = None,
) -> dict | None:
    """Просит LLM выбрать индексы начала и конца законченного эпизода вокруг пика."""
    parsed_peak, last_idx = _phrase_bounds_info(numbered_text, peak_rel)
    if peak_idx is None:
        peak_idx = parsed_peak
    prompt = BOUNDS_PROMPT.format(
        numbered_text=numbered_text,
        peak_rel=peak_rel,
        peak_idx=peak_idx,
        last_idx=last_idx,
        prefer_min=prefer_min,
        prefer_max=prefer_max,
        min_len=min_len,
        max_len=max_len,
    )
    return _ask(
        cfg,
        prompt,
        schema=BOUNDS_SCHEMA,
        system=BOUNDS_SYSTEM,
        temperature=0.2,
    )


PROMPT = """Фрагмент стрима или видео длиной {length:.0f} секунд. Из него может получиться вертикальный клип.

Распознанная речь во фрагменте с разметкой говорящих (возможны ошибки распознавания):
<<<
{speech}
>>>
Главное — реакция и слова стримера («Стример: …»), реплики из чужого видео или другого человека («В видео/другой: …») — это только контекст, на что он реагирует.

Сигналы: громкость {audio:.2f} из 1, активность чата {chat:.2f} из 1, пересматривают зрители {heat:.2f} из 1, доля живой речи {voice:.2f} из 1.
{wish}
Заполни поля ответа:
- keep: false, если ничего не происходит (пустой/спокойный момент, болтовня ни о чём,
  реклама, заставка, музыка, чтение доната); иначе true.
- score: целое 1..10, насколько клип досмотрят и перешлют. Считай честно, по пунктам: первые фразы сразу цепляют; есть событие, конфликт, признание, спор или сильная эмоция; есть развязка или панчлайн; понятно без остального видео. 9–10 — все четыре пункта, 7–8 — три, 5–6 — два, 1–4 — обычная болтовня. Большинство фрагментов — это 3–6. Крики и ругань, из которых непонятно, что случилось, — не выше 4.
- type: funny, hype, fail, rage, skill, emotional, story, reaction или general. Ставь
  fail/rage/funny только если это прямо следует из речи, иначе general.
- mood: tense, hype, funny, epic или chill.
- summary: одна ясная фраза — ЧТО именно произошло во фрагменте и КАК на это отреагировал стример.
- hooks: массив из 3 разных подводок для плашки в начале TikTok-клипа (25–70 символов каждая, без кавычек и эмодзи).
  Правила для каждой подводки:
  * одна законченная живая фраза с глаголом, передающая суть ситуации, эмоцию или интригу;
  * используй приёмы контраста ожидания и реальности, неожиданной реакции, вопроса или причины взрыва эмоций;
  * НЕ перечисляй темы через запятую и НЕ пиши набор существительных;
  * НЕ цитируй речь дословно и НЕ начинай со слов-паразитов;
  * без мата и грубых слов; можно начинать со слова «Стример …»;
  * имена пиши, только если они реально звучат в речи.
- titles: массив из 3 разных цепляющих названий для ролика (3–7 слов каждое, без кавычек, без мата, без названия канала).
- description: описание под видео по-русски, 2–3 коротких предложения, 80–260 символов:
  почему момент смешной, жёсткий или неожиданный (по сути реакции), БЕЗ канцелярского пересказа вроде «в этом видео вы увидите»;
  обязательно заканчивается вопросом зрителю, чтобы хотелось ответить в комментариях;
  без мата, без хэштегов, без названия канала и имени стримера, без ссылок и выдуманных фактов.
  Слово «стример» пиши, только если это правда игровой стрим; в интервью, подкасте, влоге — «ведущий», «гость» или без роли.
- reason: одно короткое предложение — почему ты так оценил.
- tags: 3–5 тегов по-русски или латиницей по смыслу, без решётки и без названия канала.
"""


def _wish_text(cfg: Config) -> str:
    out = ""
    if cfg.focus:
        out += (f"Клиент просит моменты: «{cfg.focus}». Если во фрагменте этого нет, score не выше 4; "
                "если есть — суди по остальным пунктам и добавь 1.\n")
    if cfg.avoid:
        out += f"Клиент НЕ хочет: «{cfg.avoid}». Если это есть во фрагменте — keep=false.\n"
    return out


def compare(cfg: Config, plans: list[ClipPlan], transcripts: dict[int, list[Segment]]) -> None:
    """Второй взгляд: модель видит лучшие моменты вместе и расставляет их по силе.

    Оценки по одному слипаются (почти всё 7–8), а сравнение рядом их разводит.
    """
    top = [p for p in sorted(plans, key=lambda p: p.rank, reverse=True) if p.rank >= 3.0][:10]
    if len(top) < 3:
        return
    room = max(250, int(cfg.llm_ctx * 2.2 / len(top)) - 160)
    cards = []
    for i, p in enumerate(top, 1):
        text = plain_text(transcripts.get(p.candidate.index, []), limit=8000)
        if len(text) > room:  # начало и конец важнее середины
            text = text[: room * 3 // 5] + " … " + text[-(room * 2 // 5):]
        cards.append(f"{i}. ({p.candidate.length:.0f} с) {p.summary}\nРечь: {text}")
    wish = _wish_text(cfg)
    prompt = (
        "Моменты одного видео. Расставь их от самого сильного к самому слабому для TikTok/Shorts.\n"
        "Смотри: цепляет ли первая фраза, есть ли событие или сильная эмоция, есть ли развязка, понятно ли без контекста, "
        "захочется ли переслать. Крики и ругань без понятной причины — в конец. Похожие моменты не ставь рядом наверху: из пары выбери лучший.\n"
        f"{wish}\n" + "\n\n".join(cards) + f"\n\nВерни JSON {{\"order\": [номера от 1 до {len(top)} по силе]}}."
    )
    schema = {
        "type": "object",
        "properties": {"order": {"type": "array", "items": {"type": "integer", "minimum": 1, "maximum": len(top)}}},
        "required": ["order"],
    }
    data = _ask(cfg, prompt, schema=schema, system="Ты главный редактор TikTok-канала. Отвечай строго JSON.",
                temperature=0.1, num_predict=200)
    order: list[int] = []
    for n in (data or {}).get("order") or []:
        if isinstance(n, int) and not isinstance(n, bool) and 1 <= n <= len(top) and n not in order:
            order.append(n)
    if len(order) < len(top) * 0.6:
        warn("сравнение моментов не удалось — остаются оценки по одному")
        return
    for place, n in enumerate(order):
        bonus = 4.0 * (1 - place / max(1, len(top) - 1))
        top[n - 1].rank += bonus
        log(f"  место {place + 1}: {top[n - 1].candidate.start:.0f} c — {top[n - 1].summary[:80]}")


SCAN_PROMPT = """Расшифровка куска видео с таймкодами [мин:сек] (распознавание могло ошибиться в словах):
<<<
{text}
>>>
{wish}Найди здесь моменты, из которых выйдет сильный короткий клип длиной {lo:.0f}–{hi:.0f} секунд. Сильный момент — это:
смешная ситуация или удачная шутка; спор, наезд, оправдание; признание, личная или неловкая история; неожиданный поворот; резкая эмоция с понятной причиной; спорное мнение; необычный факт или совет, который хочется переслать.
Не бери: болтовню ни о чём, рекламу, промокоды, чтение донатов, приветствия и прощания, набор выкриков без смысла.
Начало — фраза, с которой момент понятен и цепляет; конец — сразу после развязки или реакции.
Верни JSON: moments — от 0 до 3 моментов, у каждого start и end (мин:сек из расшифровки), strength 1..10 (9–10 — такое пересылают друзьям, 7–8 — хорошо, 5–6 — средне) и why — суть одной фразой."""

SCAN_SCHEMA = {
    "type": "object",
    "required": ["moments"],
    "properties": {"moments": {"type": "array", "maxItems": 3, "items": {
        "type": "object", "required": ["why", "start", "end", "strength"],
        "properties": {"why": {"type": "string"}, "start": {"type": "string"}, "end": {"type": "string"},
                       "strength": {"type": "integer", "minimum": 1, "maximum": 10}}}}},
}


def _clock(t: float) -> str:
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def _unclock(text: str) -> float | None:
    m = re.fullmatch(r"\[?(?:(\d+):)?(\d+):(\d{1,2})(?:[.,]\d+)?\]?", str(text).strip())
    return None if not m else int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + int(m.group(3))


def scan_moments(cfg: Config, segs: list[Segment]) -> list[tuple[float, float, float, str]]:
    """Читает весь текст видео кусками и находит моменты по смыслу: (начало, конец, сила, суть)."""
    room = int(cfg.llm_ctx * 1.45)  # знаков текста в одном запросе: русское слово ~ 2 токена
    blocks: list[list[Segment]] = []
    cur: list[Segment] = []
    size = 0
    for s in segs:
        if cur and (size + len(s.text) + 8 > room or s.start - cur[0].start > 900):
            blocks.append(cur)
            tail = [x for x in cur if x.start > cur[-1].end - 45]  # нахлёст: момент на стыке не потеряется
            cur, size = list(tail), sum(len(x.text) + 8 for x in tail)
        cur.append(s)
        size += len(s.text) + 8
    if cur:
        blocks.append(cur)

    def one(block: list[Segment]) -> list[tuple[float, float, float, str]]:
        text = "\n".join(f"[{_clock(s.start)}] {s.text.strip()}" for s in block)
        data = _ask(cfg, SCAN_PROMPT.format(text=text, wish=_wish_text(cfg), lo=max(20.0, cfg.min_len), hi=cfg.prefer_max),
                    schema=SCAN_SCHEMA, system="Ты опытный редактор TikTok-канала. Отвечай строго JSON.", temperature=0.2, num_predict=500)
        out = []
        for m in (data or {}).get("moments") or []:
            a, b = _unclock(m.get("start", "")), _unclock(m.get("end", ""))
            if a is None or b is None or not (block[0].start - 2 <= a < b <= block[-1].end + 5):
                continue
            # Таймкод модели — это начало фразы: берём границы самих фраз
            first = min(block, key=lambda s: abs(s.start - a))
            last = min(block, key=lambda s: abs(s.start - b))
            last = last if last.end > first.start + 5 else block[-1]
            try:
                out.append((first.start, max(last.end, first.end), float(m.get("strength") or 5), _clean_text(m.get("why", ""))))
            except (TypeError, ValueError):
                continue
        return out

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max(1, int(os.environ.get("CS2CLIPS_LLM_PARALLEL", "1")))) as ex:
        found = [m for part in ex.map(one, blocks) for m in part]
    found.sort(key=lambda m: -m[2])
    kept: list[tuple[float, float, float, str]] = []
    for m in found:
        if all(min(m[1], k[1]) - max(m[0], k[0]) < 12 for k in kept):
            kept.append(m)
    log(f"по смыслу найдено моментов: {len(kept)} (кусков текста {len(blocks)})")
    for a, b, strength, why in kept[:12]:
        log(f"  {_clock(a)}–{_clock(b)} [{strength:.0f}] {why[:110]}")
    return kept


HOOK_PROMPT = """Клип для TikTok. Суть: {summary}
Речь в клипе (возможны ошибки распознавания):
<<<
{speech}
>>>
Придумай 6 подводок — текст на плашке в первые секунды, который заставит досмотреть. И 3 названия ролика.

Хорошая подводка: 3–9 слов, до 60 знаков, конкретная — про то, что происходит ИМЕННО в этом клипе, и недоговаривает развязку.
Приёмы: вопрос, на который ответ в клипе («За что его чуть не забанили?»); неожиданное утверждение («Он сам признался в этом»); контраст («Хотел помочь — стало хуже»); яркая деталь из речи («Нашёл в сумке то, чего не ждал»).
Плохо: «Стример в шоке», «Неожиданная реакция», «Вот это поворот», «Эмоциональный момент», «Стример впадает в ярость» — это подходит к любому ролику. Не начинай со слова «Стример». Без мата, эмодзи и кавычек. Не выдумывай того, чего нет в речи. Имена и названия — только если они звучат. Пиши на языке речи.
Верни JSON: hooks (6), best_hook — номер лучшей от 1, titles (3), best_title — номер лучшего от 1."""

GENERIC = re.compile(r"(стример (?:в|не|впад|теря)|неожиданн\w+ реакц|в шоке|эмоциональн|накал|вот это поворот|не сдержал эмоц|"
                     r"вышел из-под контроля|вот за это|это надо видеть|смотри,? что)", re.I)


def name_visual(cfg: Config, title: str, channel: str, lyrics: list[str]) -> list[dict]:
    """Подписи к клипам из видео без разговора: по названию ролика и словам песни, если они есть."""
    n = len(lyrics)
    plain = [{"hook": "", "title": title[:80], "description": title[:200], "tags": ["shorts", "клип"]} for _ in range(n)]
    if not n or not available(cfg):
        return plain
    parts = "\n".join(f"{i}. {t or '(слов нет)'}" for i, t in enumerate(lyrics, 1))
    data = _ask(cfg, f"Из видео «{title}» (канал {channel}) вырезано {n} ярких отрывков без разговора: музыка, танец, игра или спорт. "
                f"Слова, которые удалось расслышать:\n{parts}\n\nДля каждого придумай по-русски: hook — короткая надпись на экране до 40 знаков "
                "(не выдумывай событий, можно о настроении или вопрос зрителю), title — название до 60 знаков, description — 1–2 предложения "
                "с вопросом зрителю, tags — 3–5 тегов без решётки. Без мата. Верни JSON: clips — список по порядку.",
                schema={"type": "object", "required": ["clips"], "properties": {"clips": {"type": "array", "minItems": n, "maxItems": n, "items": {
                    "type": "object", "required": ["hook", "title", "description", "tags"], "properties": {
                        "hook": {"type": "string"}, "title": {"type": "string"}, "description": {"type": "string"},
                        "tags": {"type": "array", "items": {"type": "string"}}}}}}},
                system="Ты редактор TikTok-канала. Отвечай строго JSON.", temperature=0.6, num_predict=220 * n)
    items = (data or {}).get("clips") or []
    for i, it in enumerate(items[:n]):
        for k, limit in (("hook", 60), ("title", 90), ("description", 300)):
            v = re.sub(r"\s+", " ", str(it.get(k) or "")).strip(" \"«»")
            if v and not _has_profanity(v) and len(v) <= limit:
                plain[i][k] = v
        tags = [re.sub(r"[#\s]+", "", str(t))[:30] for t in it.get("tags") or [] if str(t).strip()]
        plain[i]["tags"] = list(dict.fromkeys(["shorts", *tags]))[:8]
    return plain


def polish(cfg: Config, plans: list[ClipPlan], transcripts: dict[int, list[Segment]], ch_patterns) -> None:
    """Подводки и названия для уже отобранных клипов: отдельным запросом, по полной речи, с выбором лучшей."""

    def ok(text: str, speech: str, limit: int) -> str:
        t = _normalize_hook_text(text)
        if not (8 <= len(t) <= limit) or t.count(" ") < 1 or _has_profanity(t) or _contains_channel(t, ch_patterns):
            return ""
        return "" if GENERIC.search(t) or not _names_in_speech(t, speech) else t[:1].upper() + t[1:]

    def one(plan: ClipPlan) -> None:
        speech = plain_text(transcripts.get(plan.candidate.index, []), limit=cfg.llm_speech_chars)
        data = _ask(cfg, HOOK_PROMPT.format(summary=plan.summary or "—", speech=speech), schema={
            "type": "object", "required": ["hooks", "best_hook", "titles", "best_title"], "properties": {
                "hooks": {"type": "array", "items": {"type": "string"}, "minItems": 6, "maxItems": 6}, "best_hook": {"type": "integer"},
                "titles": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 3}, "best_title": {"type": "integer"}}},
            system="Ты редактор TikTok-канала с миллионными просмотрами. Отвечай строго JSON.", temperature=0.8, num_predict=500)
        if not data:
            return
        for key, best, limit, attr in (("hooks", "best_hook", 75, "hook"), ("titles", "best_title", 80, "title")):
            items = [str(x) for x in data.get(key) or []]
            b = data.get(best)
            if isinstance(b, int) and 1 <= b <= len(items):
                items.insert(0, items[b - 1])
            good = next((t for t in (ok(x, speech, limit) for x in items) if t), "")
            if good:
                setattr(plan, attr, good)
        log(f"  подводка {plan.candidate.start:.0f}c: {plan.hook}")

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max(1, int(os.environ.get("CS2CLIPS_LLM_PARALLEL", "1")))) as ex:
        list(ex.map(one, plans))
    for plan in plans:
        if plan.title in TITLES.values() and len(plan.hook) <= 80:
            plan.title = plan.hook  # «Момент со стрима» — не название
    seen: set[str] = set()
    for plan in plans:  # одинаковых подводок в одном заказе не бывает
        if plan.hook.lower() in seen:
            plan.hook = plan.title
        seen.add(plan.hook.lower())


def dialogue_text(segments: list[Segment], limit: int = 900) -> str:
    """Форматирует транскрипт с пометками реплик «Стример: …» и «В видео/другой: …»."""
    turns: list[tuple[str, list[str]]] = []
    for seg in segments:
        text = (seg.text or "").strip()
        if not text:
            continue
        label = "Стример" if seg.speaker == "streamer" else "В видео/другой"
        if turns and turns[-1][0] == label:
            turns[-1][1].append(text)
        else:
            turns.append((label, [text]))
    joined = "\n".join(f"{label}: {' '.join(parts)}" for label, parts in turns).strip()
    return joined[:limit]


def _extract_pick_best(
    cfg: Config,
    kind_label: str,
    summary: str,
    options: list[str],
) -> str:
    """Второй короткий запрос: выбирает лучший вариант из прошедших фильтр."""
    if len(options) <= 1:
        return options[0] if options else ""
    numbered = "\n".join(f"{i}. {opt}" for i, opt in enumerate(options, 1))
    prompt = (
        f"Суть момента: {summary or 'эмоциональный фрагмент стрима'}\n\n"
        f"Варианты ({kind_label}) для TikTok/Shorts:\n{numbered}\n\n"
        f"Какой вариант лучше для TikTok (самый живой, цепляющий и точный)? "
        f"Верни JSON {{\"best\": N}}, где N — номер от 1 до {len(options)}."
    )
    schema = {
        "type": "object",
        "properties": {"best": {"type": "integer", "minimum": 1, "maximum": len(options)}},
        "required": ["best"],
    }
    data = _ask(
        cfg,
        prompt,
        schema=schema,
        system="Ты редактор TikTok/Shorts. Выбираешь один лучший вариант по номеру. Отвечай строго JSON.",
        temperature=0.1,
        num_predict=60,
    )
    if data and isinstance(data.get("best"), int) and not isinstance(data.get("best"), bool):
        idx = data["best"] - 1
        if 0 <= idx < len(options):
            return options[idx]
    return options[0]


def plan_clips(
    cfg: Config,
    candidates: list[Candidate],
    transcripts: dict[int, list[Segment]],
    limit: int,
    channel: str = "",
    channel_aliases: tuple[str, ...] | list[str] = (),
) -> list[ClipPlan]:
    plans = [ClipPlan(candidate=c) for c in candidates]
    ch_patterns, ch_keys = _channel_variants(channel, channel_aliases)

    if available(cfg):
        log(f"LLM оценивает {len(candidates)} фрагментов по одному…")
        def _one(idx: int, plan: ClipPlan) -> None:
            cand = plan.candidate
            cand_segs = transcripts.get(cand.index, [])
            prompt_speech = (
                dialogue_text(cand_segs, limit=cfg.llm_speech_chars)
                or "(речи нет — только игра и звук)"
            )
            raw_speech = plain_text(cand_segs, limit=max(1200, cfg.llm_speech_chars))
            prompt = PROMPT.format(
                length=cand.length,
                speech=prompt_speech,
                audio=cand.audio_score,
                chat=cand.chat_score,
                heat=max(0.0, cand.heat),
                voice=cand.speech,
                wish=_wish_text(cfg),
            )
            fast = bool(os.environ.get("CS2CLIPS_FULL_SCAN"))  # подводки и названия позже придумает polish
            if fast:
                prompt = prompt[: prompt.index("- hooks:")] + prompt[prompt.index("- description:"):]
                schema = {**SCHEMA, "properties": {k: v for k, v in SCHEMA["properties"].items() if k not in ("hooks", "titles")},
                          "required": [k for k in SCHEMA["required"] if k not in ("hooks", "titles")]}
            data = _ask(cfg, prompt, schema=schema if fast else None)
            if not data:
                warn(f"фрагмент {idx}: LLM не ответила, останутся шаблоны")
                return
            if data.get("keep") is False:
                plan.rank = -5.0
                plan.reason = _clean_text(data.get("reason", ""))
                log(f"  {idx}: LLM отклонила фрагмент ({plan.reason or 'без причины'})")
                return
            try:
                plan.llm_score = float(data.get("score"))
            except (TypeError, ValueError):
                plan.llm_score = None
            plan.rank = plan.llm_score or 0.0
            kind = str(data.get("type", "general")).strip().lower()
            plan.kind = kind if kind in TYPES else "general"
            mood = str(data.get("mood", "hype")).strip().lower()
            plan.mood = mood if mood in MOODS else "hype"
            plan.summary = _clean_text(data.get("summary", ""))
            if cand.by_text:  # сила момента из чтения всего текста: 5 — середина
                plan.rank += cand.score * 10 - 5
                plan.summary = f"{cand.why} {plan.summary}".strip()[:300]

            raw_hooks = data.get("hooks")
            if not isinstance(raw_hooks, list):
                single_h = data.get("hook")
                raw_hooks = [single_h] if single_h else []
            valid_hooks: list[str] = []
            rejected_hooks: list[str] = []
            for h in raw_hooks[:5]:
                raw_h = str(h or "").strip()
                if not raw_h:
                    continue
                cleaned_h, err = _validate_hook_candidate(raw_h, raw_speech, ch_patterns)
                if cleaned_h:
                    plan.hook_candidates.append((cleaned_h, True, "ok"))
                    if cleaned_h not in valid_hooks:
                        valid_hooks.append(cleaned_h)
                else:
                    plan.hook_candidates.append((raw_h, False, err))
                    rejected_hooks.append(f"«{raw_h[:70]}» ({err})")

            if valid_hooks:
                plan.hook = valid_hooks[0] if os.environ.get("CS2CLIPS_FULL_SCAN") else _extract_pick_best(cfg, "подводка", plan.summary, valid_hooks)
            elif rejected_hooks:
                log(f"  {cand.start:.0f}c: все хуки отклонены ({'; '.join(rejected_hooks[:3])})")
                retried = [] if os.environ.get("CS2CLIPS_FULL_SCAN") else _retry_hooks(cfg, prompt, rejected_hooks, raw_speech, ch_patterns)
                if retried:
                    plan.hook = _extract_pick_best(cfg, "подводка", plan.summary, retried)
                    if plan.hook:
                        log(f"  {cand.start:.0f}c: переписанный хук принят: {plan.hook}")

            raw_titles = data.get("titles")
            if not isinstance(raw_titles, list):
                single_t = data.get("title")
                raw_titles = [single_t] if single_t else []
            valid_titles: list[str] = []
            rejected_titles: list[str] = []
            for t in raw_titles[:5]:
                raw_t = str(t or "").strip()
                if not raw_t:
                    continue
                cleaned_t, err = _validate_title_candidate(raw_t, raw_speech, ch_patterns)
                if cleaned_t:
                    plan.title_candidates.append((cleaned_t, True, "ok"))
                    if cleaned_t not in valid_titles:
                        valid_titles.append(cleaned_t)
                else:
                    plan.title_candidates.append((raw_t, False, err))
                    rejected_titles.append(f"«{raw_t[:60]}» ({err})")

            if valid_titles:
                plan.title = valid_titles[0] if os.environ.get("CS2CLIPS_FULL_SCAN") else _extract_pick_best(cfg, "название", plan.summary, valid_titles)
            elif rejected_titles:
                retried_t = [] if os.environ.get("CS2CLIPS_FULL_SCAN") else _retry_titles(cfg, prompt, rejected_titles, raw_speech, ch_patterns)
                if retried_t:
                    plan.title = _extract_pick_best(cfg, "название", plan.summary, retried_t)

            plan.description = _clean_description(data.get("description", ""))
            plan.reason = _clean_text(data.get("reason", ""))
            tags = data.get("tags")
            if isinstance(tags, list):
                plan.tags = _clean_tags(tags, ch_keys)
            log(f"  {idx}: {plan.rank:.1f} [{plan.kind}] {plan.hook or '(шаблон)'}")

        # Фрагменты независимы: Ollama обслуживает несколько запросов сразу (OLLAMA_NUM_PARALLEL).
        workers = max(1, int(os.environ.get("CS2CLIPS_LLM_PARALLEL", "1")))
        if workers > 1:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(workers) as ex:
                list(ex.map(lambda a: _one(*a), enumerate(plans)))
        else:
            for idx, plan in enumerate(plans):
                _one(idx, plan)
        log("LLM закончила, планы клипов готовы")
    else:
        warn("LLM недоступна — хуки будут шаблонные")

    used_hooks: set[str] = set()

    def _key(text: str) -> str:
        return re.sub(r"\W+", " ", text.lower()).strip()

    for position, plan in enumerate(plans):
        speech = plain_text(transcripts.get(plan.candidate.index, []), limit=2000)
        # LLM любит приписать конкретный тип там, где его нет: без подтверждения
        # в речи понижаем до общего момента, чтобы хук не врал.
        if not _evidence(speech, plan.kind):
            if plan.kind != "general":
                log(
                    f"  {plan.candidate.start:.0f}c: тип {plan.kind} не подтверждён речью → general"
                )
            plan.kind = "general"
            plan.hook = plan.hook if _neutral_hook(plan.hook) else ""
        if _contains_channel(plan.hook, ch_patterns):
            plan.hook = ""
        if plan.hook and _key(plan.hook) in used_hooks:
            plan.hook = ""
        if not plan.hook:
            plan.hook = _pick_unused_hook(plan, position, used_hooks)
        used_hooks.add(_key(plan.hook))
        log(f"  хук {plan.candidate.start:.0f}c [{plan.kind}]: {plan.hook}")

        # Заголовок тоже должен опираться на речь и не содержать название канала.
        if _contains_channel(plan.title, ch_patterns) or (
            plan.title
            and not (_title_grounded(plan.title, speech) and _grounded(plan.title, speech))
        ):
            plan.title = ""
        if not plan.title:
            plan.title = template_title(plan)

        if _contains_channel(plan.description, ch_patterns):
            stripped = _strip_channel_sentences(plan.description, ch_patterns)
            plan.description = stripped if len(stripped) >= 40 else ""
        if plan.description and not _description_grounded(plan.description, speech):
            plan.description = ""

        base_tags = ["shorts", "нарезка"]
        llm_tags = [
            t
            for t in plan.tags
            if t not in base_tags and re.sub(r"[\W_]+", "", t.lower()) not in ch_keys
        ][:5]
        plan.tags = list(dict.fromkeys(base_tags + llm_tags))[:8]
        if plan.mood == "hype" and plan.candidate.audio_score > 0.6:
            plan.mood = "epic"
        if plan.llm_score is None and plan.rank > -1:
            # Нет оценки LLM — опираемся на детектор (0..1 → 0..10).
            plan.rank = plan.candidate.score * 10
        plan.rank += 0.0 if plan.candidate.by_text else plan.candidate.score * (1.0 if os.environ.get("CS2CLIPS_FULL_SCAN") else 2.5)

    if any(p.llm_score is not None for p in plans):
        compare(cfg, plans, transcripts)
    plans.sort(key=lambda p: (p.candidate.forced, p.rank), reverse=True)  # моменты клиента — всегда в отборе
    selected = plans[:limit]
    if os.environ.get("CS2CLIPS_FULL_SCAN") and any(p.llm_score is not None for p in selected):
        polish(cfg, selected, transcripts, ch_patterns)
    for clip_num, plan in enumerate(selected):
        if not plan.description:
            plan.description = template_description(plan, clip_num)
    return selected


RETRY_HOOKS = """{prompt}

Прошлые варианты подводки не подошли:
{bad}

Исправь ошибки и верни JSON с полем hooks (3 новых варианта):
- одна законченная живая фраза с глаголом (25–70 символов), НЕ перечень тем через запятую;
- своими словами, НЕ цитата из речи (не повторяй подряд 4 слова из речи);
- без мата и без названия канала;
- только факты и имена, которые реально звучат в речи."""

RETRY_TITLES = """{prompt}

Прошлые варианты названия не подошли:
{bad}

Исправь ошибки и верни JSON с полем titles (3 новых варианта):
- 3–7 слов, цепляюще, опирается на слова из речи;
- без мата, без кавычек и без названия канала."""


def _retry_hooks(
    cfg: Config,
    prompt: str,
    rejected: list[str],
    speech: str,
    ch_patterns: list[re.Pattern[str]],
) -> list[str]:
    """Одна попытка переписать отклонённые подводки с объяснением ошибок."""
    schema = {
        "type": "object",
        "properties": {
            "hooks": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 3,
                "maxItems": 3,
            }
        },
        "required": ["hooks"],
    }
    data = _ask(
        cfg,
        RETRY_HOOKS.format(prompt=prompt, bad="\n".join(f"- {r}" for r in rejected[:3])),
        schema=schema,
        num_predict=300,
    )
    if not data or not isinstance(data.get("hooks"), list):
        return []
    out: list[str] = []
    for h in data["hooks"][:5]:
        cleaned, _ = _validate_hook_candidate(str(h or ""), speech, ch_patterns)
        if cleaned and cleaned not in out:
            out.append(cleaned)
    return out


def _retry_titles(
    cfg: Config,
    prompt: str,
    rejected: list[str],
    speech: str,
    ch_patterns: list[re.Pattern[str]],
) -> list[str]:
    """Одна попытка переписать отклонённые названия с объяснением ошибок."""
    schema = {
        "type": "object",
        "properties": {
            "titles": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 3,
                "maxItems": 3,
            }
        },
        "required": ["titles"],
    }
    data = _ask(
        cfg,
        RETRY_TITLES.format(prompt=prompt, bad="\n".join(f"- {r}" for r in rejected[:3])),
        schema=schema,
        num_predict=250,
    )
    if not data or not isinstance(data.get("titles"), list):
        return []
    out: list[str] = []
    for t in data["titles"][:5]:
        cleaned, _ = _validate_title_candidate(str(t or ""), speech, ch_patterns)
        if cleaned and cleaned not in out:
            out.append(cleaned)
    return out


NOUN_FALSE_VERBS = frozenset(
    {
        "канал", "финал", "металл", "скандал", "сериал", "портал", "провал",
        "сигнал", "журнал", "вокзал", "прикол", "укол", "файл", "скилл", "фейл",
        "ствол", "угол", "орёл", "орел", "козёл", "козел", "осёл", "осел", "чел",
        "предел", "отдел", "раздел", "беспредел", "расстрел", "прицел", "обстрел",
        "накал", "аврал", "шквал", "пенал", "бокал", "момент", "клиент",
        "процент", "контент", "акцент", "агент", "сюжет", "секрет", "запрет",
        "билет", "пакет", "привет", "ответ", "совет", "букет", "интернет",
        "кабинет", "туалет", "скелет", "пистолет", "рулет", "берет", "кадет",
        "авторитет", "университет", "иммунитет", "силуэт", "дуэт", "поэт",
        "квест", "свет", "цвет", "кредит", "бандит", "визит", "лимит", "магнит",
        "вердикт", "конфликт", "факт", "текст", "пост", "чат", "брат", "мат",
        "халат", "салат", "фанат", "донат", "автомат", "формат", "результат",
        "квадрат", "депутат", "аппарат", "кандидат", "адвокат", "солдат",
        "пират", "канат", "закат", "прокат", "откат", "возврат", "плакат",
        "томат", "азарт", "старт", "март", "сорт", "торт", "спорт", "порт",
        "борт", "чёрт", "черт", "спрут", "маршрут", "кнут", "парашют", "салют",
        "дебют", "уют", "приют", "мать", "ночь", "дочь", "печь", "вещь", "речь",
        "путь", "смерть", "часть", "власть", "страсть", "месть", "честь",
        "весть", "сеть", "суть", "плоть", "нефть", "кровать", "печать", "память",
        "тетрадь", "стол", "стул", "пол", "бал", "вал", "зал", "гол",
        "школа", "сила", "пила", "игла", "скала", "пчела", "стрела", "смола",
        "мгла", "зола", "хвала", "метла", "дело", "тело", "крыло", "стекло",
        "число", "масло", "село", "кресло", "русло", "мыло", "горло", "шило",
    }
)

SHORT_VERBS = frozenset(
    {
        "есть", "нет", "было", "была", "были", "будет", "будут", "стал",
        "стала", "стало", "стали", "идёт", "идет", "едет", "ждёт", "ждет",
        "ржёт", "ржет", "орёт", "орет", "врёт", "врет", "прёт", "прет",
        "бьёт", "бьет", "поёт", "поет", "даёт", "дает", "берёт", "берет",
        "несёт", "несет", "везёт", "везет", "ведёт", "ведет", "зовёт", "зовет",
        "живёт", "живет", "ушёл", "ушел", "ушла", "ушли", "пошёл", "пошел",
        "пошла", "пошли", "вышел", "вышла", "вышли", "зашёл", "зашел",
        "зашла", "зашли", "пришёл", "пришел", "пришла", "пришли", "нашёл",
        "нашел", "нашла", "нашли", "прошёл", "прошел", "прошла", "прошли",
        "смог", "смогла", "смогли", "помог", "помогла", "помогли",
        "упал", "попал", "пропал", "понял", "принял", "снял", "начал", "узнал",
        "выдал", "отдал", "может", "хочет", "надо", "нужно", "можно", "нельзя",
        "взял", "дал", "сел", "лёг", "лег", "сжёг", "сжег",
    }
)

_VERB_END_RE = re.compile(
    r"(?:ать|ять|еть|ить|уть|ыть|ться|ти|"
    r"ает|яет|еет|оет|ует|юет|ивает|ывает|"
    r"ают|яют|еют|оют|уют|юют|"
    r"ится|ятся|атся|ется|ётся|утся|ются|"
    r"[аяеиоуызсгкбпртч]л(?:а|о|и|ся|ась|ось|ись)?|"
    r"ит|ет|ёт|ут|ют|ят|ат)(?:сь|ся)?$"
)


def _has_verb(text: str) -> bool:
    """Эвристика наличия глагола/предикатива в русской фразе."""
    for w in re.findall(r"[а-яё]+", text.lower()):
        if w in SHORT_VERBS:
            return True
        if len(w) < 4 or w in NOUN_FALSE_VERBS or w.endswith(("ость", "есть")):
            continue
        if _VERB_END_RE.search(w):
            return True
    return False


def _is_topic_list(text: str) -> bool:
    """Отсекает перечень тем через запятую/«и» без глагола."""
    if _has_verb(text):
        return False
    if text.count(",") >= 2:
        return True
    parts = [p for p in re.split(r"\s*,\s*|\s+\bи\b\s+", text.lower()) if p.strip()]
    return len(parts) >= 2


def _normalize_hook_text(text: str) -> str:
    text = re.sub(r"[\"'«»]", "", str(text or "")).strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\sа-яА-ЯёЁ0-9,.!?—\-:;()/]", "", text)
    if len(text) > 100:
        text = text[:97].rstrip(" ,.;") + "…"
    return text


def _hook_error(
    text: str, speech: str = "", ch_patterns: list[re.Pattern[str]] | None = None
) -> str:
    text = text.strip()
    if len(text) < 18 or text.count(" ") < 2:
        return "слишком короткий"
    if len(text) > 95:
        return "слишком длинный"
    first = re.split(r"[\s,!.?—:;]+", text.lower(), maxsplit=1)[0]
    if first in FILLERS:
        return "начинается со слова-паразита"
    normalized = re.sub(r"\W+", " ", text.lower()).strip()
    if normalized in PLACEHOLDERS or any(
        banned in normalized for banned in BANNED_HOOKS
    ):
        return "пустое клише"
    if _has_profanity(text):
        return "мат"
    if ch_patterns and _contains_channel(text, ch_patterns):
        return "название канала"
    if _is_topic_list(text):
        return "перечень тем без глагола"
    if speech:
        hook_words = re.findall(r"\w+", text.lower())
        speech_words = re.findall(r"\w+", speech.lower())
        joined = " " + " ".join(speech_words) + " "
        for size in (6, 5, 4):
            for i in range(len(hook_words) - size + 1):
                if " " + " ".join(hook_words[i : i + size]) + " " in joined:
                    return "цитата из речи"
        if not _grounded(text, speech):
            return "не опирается на речь"
    return ""


def _validate_hook_candidate(
    raw: str, speech: str = "", ch_patterns: list[re.Pattern[str]] | None = None
) -> tuple[str, str]:
    text = _normalize_hook_text(raw)
    err = _hook_error(text, speech, ch_patterns)
    if err:
        return "", err
    return text[:1].upper() + text[1:], ""


def _clean_hook(text: str, speech: str = "") -> str:
    cleaned, _ = _validate_hook_candidate(text, speech)
    return cleaned


FILLERS = (
    "ну",
    "блин",
    "э",
    "ээ",
    "эм",
    "вот",
    "ой",
    "ага",
    "так",
    "да",
    "нет",
    "короче",
    "типа",
)

BANNED_HOOKS = (
    "смотри что тут начинается",
    "это надо видеть",
    "такое не каждый день",
    "смотри до конца",
    "это нужно увидеть",
)


def _valid_hook(text: str, speech: str = "") -> bool:
    """Отсекает обрывки речи, перечни и пустые клише вместо связной подводки."""
    return not _hook_error(text, speech)


def _stems(text: str, size: int) -> set[str]:
    return {w[:size] for w in re.findall(r"\w+", text.lower()) if len(w) >= size}


def _names_in_speech(text: str, speech: str) -> bool:
    """Проверяет, что имена собственные (не в начале предложения) звучат в речи."""
    speech_stems4 = _stems(speech, 4)
    at_start = True
    for token in re.findall(r"[.!?…]+|\w+", text):
        if not token[0].isalnum():
            at_start = True
            continue
        if (
            not at_start
            and len(token) >= 3
            and token[0].isupper()
            and not token.isupper()
            and token.lower() != "стример"
            and token.lower()[:4] not in speech_stems4
        ):
            return False
        at_start = False
    return True


def _grounded(hook: str, speech: str) -> bool:
    """Хук опирается на речь: имена из хука звучат в речи, есть хотя бы одно общее
    значимое слово. Иначе модель, скорее всего, сочинила сюжет."""
    if not _names_in_speech(hook, speech):
        return False
    content = _stems(hook, 5) - {"котор", "потом", "тольк", "очень", "когда", "после"}
    if not content:
        return True
    return bool(content & _stems(speech, 5))


DESC_STOP_STEMS = {
    "котор",
    "потом",
    "тольк",
    "очень",
    "когда",
    "после",
    "видео",
    "момен",
    "стрим",
    "комме",
    "пишит",
    "напиш",
    "смотр",
    "вопро",
    "думае",
    "посту",
    "проис",
    "такое",
    "такой",
    "прост",
    "здесь",
    "тепер",
    "вообщ",
    "короч",
}


def _description_grounded(desc: str, speech: str) -> bool:
    """Описание опирается на речь: без выдуманных имён и с общим значимым словом."""
    if not speech or not _names_in_speech(desc, speech):
        return False
    content = _stems(desc, 5) - DESC_STOP_STEMS
    if content:
        return bool(content & _stems(speech, 5))
    content4 = _stems(desc, 4) - DESC_STOP_STEMS
    return bool(content4 & _stems(speech, 4)) if content4 else False


def _channel_variants(
    channel: str, aliases: tuple[str, ...] | list[str] = ()
) -> tuple[list[re.Pattern[str]], set[str]]:
    """Паттерны и нормализованные ключи для фильтрации названия канала/стримера."""
    raw = [channel, *aliases]
    patterns: list[re.Pattern[str]] = []
    keys: set[str] = set()
    seen: set[str] = set()
    for item in raw:
        clean = str(item or "").strip().lstrip("@").strip()
        if len(clean) < 2:
            continue
        low = clean.lower()
        if low not in seen:
            seen.add(low)
            patterns.append(
                re.compile(rf"(?<!\w)@?{re.escape(clean)}(?!\w)", re.IGNORECASE)
            )
            words = re.findall(r"\w+", clean)
            if len(words) >= 2:
                joined = r"[\W_]*".join(re.escape(w) for w in words)
                patterns.append(
                    re.compile(rf"(?<!\w)@?{joined}(?!\w)", re.IGNORECASE)
                )
        key = re.sub(r"[\W_]+", "", low)
        if len(key) >= 2:
            keys.add(key)
    return patterns, keys


def _contains_channel(text: str, patterns: list[re.Pattern[str]]) -> bool:
    return bool(text and any(p.search(text) for p in patterns))


def _strip_channel_sentences(text: str, patterns: list[re.Pattern[str]]) -> str:
    if not text or not patterns:
        return text
    sentences = re.split(r"(?<=[.!?…])\s+", text.strip())
    kept = [
        s.strip()
        for s in sentences
        if s.strip() and not _contains_channel(s, patterns)
    ]
    return " ".join(kept)


PROFANITY = re.compile(
    r"(?<!\w)(бля\w*|хуй\w*|хуе\w*|хуё\w*|хун\w*|хуя\w*|хуи\w*|оху\w*|поху\w*|наху\w*|"
    r"пизд\w*|еба\w*|ёба\w*|ебл\w*|заеб\w*|выеб\w*|уеб\w*|уёб\w*|проеб\w*|разъеб\w*|разеб\w*|"
    r"съеб\w*|отъеб\w*|наеб\w*|поеб\w*|доеб\w*|въеб\w*|объеб\w*|"
    r"сука|суки|нахер\w*|гандон\w*|мудак\w*|долбо\w*|жоп\w*)(?!\w)",
    re.IGNORECASE,
)

LINK_RE = re.compile(
    r"(?:https?://|www\.)\S+|\b(?:t\.me|youtu\.be|youtube\.com|twitch\.tv)/\S+",
    re.IGNORECASE,
)
HASHTAG_RE = re.compile(r"#[\w-]+")


def _has_profanity(text: str) -> bool:
    return bool(PROFANITY.search(text or ""))


def _clean_text(text) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    if text.lower().strip(" .") in PLACEHOLDERS:
        return ""
    return text[:200]


def _clean_tags(tags: list, channel_keys: set[str] | None = None) -> list[str]:
    result: list[str] = []
    blocked = channel_keys or set()
    for t in tags[:12]:
        tag = re.sub(r"[^\w\s-]", "", str(t)).strip().lower()
        tag_key = re.sub(r"[\W_]+", "", tag)
        if (
            not tag
            or tag in PLACEHOLDERS
            or tag in TYPES + MOODS
            or _has_profanity(tag)
            or (blocked and tag_key in blocked)
        ):
            continue
        result.append(tag[:24])
    return result


def _clean_title(text: str) -> str:
    text = re.sub(r"[\"'«»]", "", str(text or "")).strip()
    text = re.sub(r"\s+", " ", text)
    if text.lower().strip(" .") in PLACEHOLDERS or _has_profanity(text):
        return ""
    if len(text) > 60:
        text = text[:60].rsplit(" ", 1)[0].rstrip(" ,.;—-")
    return text[:1].upper() + text[1:]


def _validate_title_candidate(
    raw: str, speech: str = "", ch_patterns: list[re.Pattern[str]] | None = None
) -> tuple[str, str]:
    text = _clean_title(raw)
    if not text:
        return "", "пусто или мат"
    words = re.findall(r"\w+", text)
    if len(words) < 2 or len(words) > 9:
        return "", "длина не 3–7 слов"
    if ch_patterns and _contains_channel(text, ch_patterns):
        return "", "название канала"
    if text.count(",") >= 2 and not _has_verb(text):
        return "", "перечень тем"
    if speech and not (_title_grounded(text, speech) and _grounded(text, speech)):
        return "", "не опирается на речь"
    return text, ""


BAD_DESC_OPENERS = (
    "в этом видео вы",
    "в данном видео",
    "в этом ролике вы",
    "в этом клипе вы",
    "на этом видео",
    "вы увидите",
    "вы видите",
    "мы видим",
    "здесь показано",
    "в фрагменте показано",
    "в ролике показано",
)


def _clean_description(text: str) -> str:
    text = str(text or "")
    text = LINK_RE.sub("", text)
    text = HASHTAG_RE.sub("", text)
    if _has_profanity(text):
        return ""
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.!?;:…])", r"\1", text)
    text = re.sub(r"([.!?…])\s*[,.]+", r"\1", text)
    text = re.sub(r",\s*,+", ",", text)
    text = re.sub(r"^[,.;:!?—\-\s]+", "", text).strip()
    if text.lower().strip(" .!?") in PLACEHOLDERS or len(text) < 40:
        return ""
    low = text.lower()
    if any(bad in low for bad in BAD_DESC_OPENERS):
        return ""
    if len(text) > 300:
        cut = text[:300]
        end = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"))
        if end >= 80:
            text = cut[: end + 1]
        else:
            text = cut.rsplit(" ", 1)[0].rstrip(" ,.;—-") + "…"
    # Описание должно заканчиваться вопросом зрителю.
    if "?" not in text or not text.rstrip().endswith(("?", "?!")):
        return ""
    return text[:1].upper() + text[1:]


FALLBACK = {
    "funny": (
        "Тут стало смешно даже ему",
        "Момент, после которого не сдержаться",
    ),
    "hype": (
        "Тут стало жарко",
        "Смотри, что происходит",
    ),
    "fail": (
        "Это не должно было так закончиться",
        "Не получилось — но как эпично",
    ),
    "rage": (
        "Терпение лопнуло",
        "Тут нервы не выдержали",
    ),
    "skill": (
        "Смотри, как это делается",
        "Чистая работа, без лишних движений",
    ),
    "emotional": (
        "Момент, который тронул",
        "Эмоции, которые не скрыть",
    ),
    "story": (
        "История, которую стоит услышать",
        "Он рассказал, как всё было",
    ),
    "reaction": (
        "Реакция говорит сама за себя",
        "Такого он не ожидал",
    ),
}

GENERAL_HOOKS = (
    "Момент, на котором чат завис",
    "Тут стало жарко",
    "Смотри, что происходит",
    "Один момент — и всё поменялось",
    "Такое лучше увидеть самому",
    "Стрим вышел из-под контроля",
    "Вот за это и смотрят стримы",
    "Момент, который запомнится",
    "Держи ещё один момент",
    "Здесь всё пошло не по плану",
)


EVIDENCE = {
    "fail": r"фейл\w*|зафейл\w*|промаз\w*|промахнул\w*|(?<!\w)не получилось|"
    r"(?<!\w)не получил\w*|(?<!\w)облом\w*|(?<!\w)провал\w*|(?<!\w)мисс\w*|"
    r"(?<!\w)не попал\w*|(?<!\w)как так(?!\w)",
    "funny": r"смешн\w*|(?<!\w)ха-ха\w*|(?<!\w)ахах\w*|(?<!\w)ору(?!\w)|(?<!\w)ржак\w*|"
    r"(?<!\w)угар\w*|(?<!\w)лол(?!\w)|(?<!\w)прикол\w*|(?<!\w)умираю(?!\w)",
    "rage": r"твою мать|заеба\w*|(?<!\w)достал\w*|(?<!\w)бесит(?!\w)|(?<!\w)да [её]б\w*|"
    r"(?<!\w)злит(?!\w)|(?<!\w)ненавижу(?!\w)|(?<!\w)выбесил\w*",
}

# Что нельзя утверждать в хуке без подтверждения в речи.
CLAIMS = r"\b(выиграл|выиграла|победил|победила|проиграл|проиграла|рекорд|впервые|лучший|худший)\b"


def _evidence(text: str, kind: str) -> bool:
    """Проверяет, есть ли в речи подтверждение типа момента."""
    pattern = EVIDENCE.get(kind)
    if pattern is None:
        return True  # для остальных типов подтверждение речью не требуется
    return bool(re.search(pattern, text.lower()))


def _neutral_hook(hook: str) -> bool:
    """Хук не утверждает конкретный исход (выиграл, рекорд…)."""
    return not re.search(CLAIMS, hook.lower())


TITLES = {
    "funny": "Смешной момент со стрима",
    "hype": "Хайповый момент",
    "fail": "Фейл на стриме",
    "rage": "Нервы сдали",
    "skill": "Мастерство на стриме",
    "emotional": "Эмоциональный момент",
    "story": "История со стрима",
    "reaction": "Реакция на стриме",
    "general": "Момент со стрима",
}


def template_hook(plan: ClipPlan, seed: int = 0) -> str:
    variants = FALLBACK.get(plan.kind)
    if variants:
        return variants[seed % len(variants)]
    return GENERAL_HOOKS[seed % len(GENERAL_HOOKS)]


def _pick_unused_hook(plan: ClipPlan, seed: int, used: set[str]) -> str:
    def key(text: str) -> str:
        return re.sub(r"\W+", " ", text.lower()).strip()

    pool = list(FALLBACK.get(plan.kind, ())) + list(GENERAL_HOOKS)
    for offset in range(len(pool)):
        option = pool[(seed + offset) % len(pool)]
        if key(option) not in used:
            return option
    # Пул исчерпан: лучше осмысленная повторная подводка, чем пустая строка.
    return template_hook(plan, seed)


def _title_grounded(title: str, speech: str) -> bool:
    """Заголовок должен опираться на реальные слова (основы) из фрагмента."""
    if not speech:
        return True
    s5 = _stems(speech, 5)
    t5 = _stems(title, 5) - DESC_STOP_STEMS
    if t5 and (t5 & s5):
        return True
    s4 = _stems(speech, 4)
    t4 = _stems(title, 4) - DESC_STOP_STEMS
    return bool(t4 and (t4 & s4))


def template_title(plan: ClipPlan) -> str:
    return TITLES.get(plan.kind, TITLES["general"])


DESC_QUESTIONS = (
    "А ты бы как поступил?",
    "Было смешно? Пиши в комментариях!",
    "Как тебе такой поворот?",
    "Ожидал такого исхода? Делись в комментах!",
    "Что думаешь об этом моменте?",
    "Согласен с такой реакцией? Напиши ниже!",
)


def template_description(plan: ClipPlan, seed: int = 0) -> str:
    hook = (plan.hook or template_hook(plan, seed)).strip()
    if hook and hook[-1] not in ".!?…":
        hook += "."
    question = DESC_QUESTIONS[seed % len(DESC_QUESTIONS)]
    return f"{hook} {question}".strip()


def ensure_server(cfg: Config) -> bool:
    """Поднимает свою Ollama для cs2clips, если она не отвечает.

    cs2clips работает со своей копией Ollama на отдельном порту (llm.base_url, по
    умолчанию 11435) и со своими моделями из models/ollama. Так она не зависит от
    Ollama других проектов и от системной переменной OLLAMA_MODELS.
    Возвращает True, если сервер отвечает.
    """
    import os
    import subprocess
    import time
    from urllib.parse import urlparse

    def alive() -> bool:
        try:
            return (
                requests.get(cfg.llm_base_url + "/api/tags", timeout=2).status_code
                == 200
            )
        except Exception:
            return False

    if not cfg.llm_enabled:
        return False
    if alive():
        return True
    url = urlparse(cfg.llm_base_url)
    if url.hostname not in ("127.0.0.1", "localhost"):
        return False  # удалённый сервер не запускаем
    exe = (
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
    )
    if not exe.exists():
        found = shutil.which("ollama")
        if not found:
            warn("Ollama не установлена — хуки будут шаблонные")
            return False
        exe = Path(found)
    env = dict(os.environ)
    env["OLLAMA_HOST"] = f"127.0.0.1:{url.port or 11434}"
    env["OLLAMA_MODELS"] = str(cfg.models / "ollama")
    log(
        f"запускаю Ollama для cs2clips на {env['OLLAMA_HOST']} (модели: {env['OLLAMA_MODELS']})"
    )
    log_path = cfg.state / "ollama.log"
    try:
        cfg.state.mkdir(parents=True, exist_ok=True)
        with open(log_path, "ab") as out:
            subprocess.Popen(
                [str(exe), "serve"],
                env=env,
                stdout=out,
                stderr=out,
                stdin=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
                | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
            )
    except OSError as exc:
        warn(f"Ollama не запустилась: {exc}")
        return False
    for _ in range(40):
        time.sleep(0.5)
        if alive():
            return True
    warn(f"Ollama не ответила за 20 с — подробности в {log_path}")
    return False
