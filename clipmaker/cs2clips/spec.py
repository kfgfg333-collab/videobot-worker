"""Пожелания и правки клиента словами → настройки клипа.

Модель (LLM) переводит фразу в JSON-правку, а здесь она проверяется: всё, чего мы не умеем,
отбрасывается и честно возвращается клиенту в unsupported.
"""

from __future__ import annotations

import dataclasses
import json
import re
from typing import Any

from .config import Config
from .util import log, parse_color, parse_timecode

ASPECTS = {"9:16": (1080, 1920), "4:5": (1080, 1350), "1:1": (1080, 1080), "16:9": (1920, 1080)}
FONTS = {"montserrat": "Montserrat Black", "russo": "Russo One"}

# Настройки вида: ключ → (тип, допустимое, описание для модели)
STYLE: dict[str, tuple[str, Any, str]] = {
    "subs": ("bool", None, "показывать субтитры"),
    "subs_color": ("color", None, "цвет букв субтитров"),
    "subs_accent": ("color", None, "цвет подсветки произносимого слова"),
    "subs_size": ("num", (0.6, 1.7), "размер субтитров, 1 — обычный, 1.3 — крупнее"),
    "subs_pos": ("enum", ("auto", "top", "middle", "bottom"), "место субтитров"),
    "subs_upper": ("bool", None, "ЗАГЛАВНЫМИ буквами"),
    "subs_font": ("enum", tuple(FONTS), "шрифт: montserrat — жирный, russo — рубленый"),
    "subs_words": ("int", (1, 5), "сколько слов на экране сразу"),
    "subs_all": ("bool", None, "субтитры всех говорящих (иначе только главного)"),
    "hook_on": ("bool", None, "текст-заголовок на плашке в начале"),
    "hook_seconds": ("num", (1, 8), "сколько секунд висит плашка"),
    "hook_color": ("color", None, "цвет текста плашки-заголовка в начале"),
    "hook_box": ("bool", None, "тёмный фон под плашкой-заголовком; false — без фона, только буквы с обводкой"),
    "music": ("bool", None, "фоновая музыка"),
    "music_mood": ("enum", ("tense", "hype", "funny", "epic", "chill"), "настроение музыки"),
    "music_db": ("num", (-40, -8), "громкость музыки относительно речи: -26 обычная, -18 громче, -34 тише"),
    "framing": ("enum", ("auto", "split", "full", "cover", "pad_blur", "duo"),
                "кадр: split — вебка сверху, видео снизу; full — видео на весь экран; cover — на весь экран по лицу; "
                "pad_blur — видео целиком, размытый фон сверху и снизу; duo — оба собеседника сразу (один сверху, другой снизу)"),
    "framing_alt": ("enum", ("split", "full", "cover", "pad_blur", "duo"),
                    "вторая раскладка, если клиент хочет часть клипов одной раскладкой, часть другой: клипы чередуются framing / framing_alt"),
    "zoom": ("num", (1.0, 1.6), "увеличение видео в раскладке pad_blur"),
    "split_ratio": ("num", (0.35, 0.6), "доля вебки в раскладке split"),
    "aspect": ("enum", tuple(ASPECTS), "формат кадра"),
    "pace": ("enum", ("off", "normal", "tight"), "вырезка пауз: off — не резать, tight — очень плотно"),
    "speed": ("num", (0.75, 1.6), "скорость видео и речи"),
    "punch_zoom": ("bool", None, "наезды камеры на громких моментах"),
    "brightness": ("num", (-0.3, 0.3), "яркость, 0 — как есть"),
    "contrast": ("num", (0.6, 1.6), "контраст, 1 — как есть"),
    "saturation": ("num", (0.0, 2.0), "насыщенность, 1 — как есть, 0 — чёрно-белое"),
    "volume_db": ("num", (-20, 15), "громкость звука видео, дБ; 0 — как есть"),
    "mirror": ("bool", None, "отразить по горизонтали"),
    "progress_bar": ("bool", None, "полоса прогресса внизу"),
    "censor": ("bool", None, "заглушить мат в звуке и скрыть в субтитрах"),
    "watermark_text": ("str", 40, "подпись внизу кадра (ник, канал); пустая строка — убрать"),
    "cta_text": ("str", 60, "надпись в последние 3 секунды (призыв подписаться и т.п.); пустая строка — убрать"),
}
WISH: dict[str, tuple[str, Any, str]] = {
    "count": ("int", (1, 10), "сколько клипов сделать"),
    "min_len": ("num", (8, 150), "клипы не короче, секунд"),
    "max_len": ("num", (12, 180), "клипы не длиннее, секунд"),
    "focus": ("str", 200, "какие моменты искать (тема, слова, эмоции, люди) — словами клиента"),
    "avoid": ("str", 200, "чего в клипах быть не должно"),
    "range_from": ("time", None, "брать видео начиная с этого времени (чч:мм:сс)"),
    "range_to": ("time", None, "брать видео до этого времени (чч:мм:сс)"),
    "moment_at": ("time", None, "КОНКРЕТНЫЙ момент, который клиент хочет в клипе (таймкод; не путать с «с … до …»)"),
    "moment_quote": ("str", 200, "фраза, которую клиент помнит из нужного момента (может быть неточной) — его словами"),
    "language": ("enum", ("auto", "ru", "en", "uk", "kk", "es", "de", "fr", "it", "pt", "tr"), "язык речи в видео"),
}
EDIT: dict[str, tuple[str, Any, str]] = {
    "start_earlier": ("num", (0, 60), "начать на столько секунд РАНЬШЕ"),
    "cut_start": ("num", (0, 60), "убрать столько секунд в НАЧАЛЕ"),
    "end_later": ("num", (0, 60), "закончить на столько секунд ПОЗЖЕ"),
    "cut_end": ("num", (0, 60), "убрать столько секунд в КОНЦЕ"),
    "start_at": ("time", None, "точное время начала в исходном видео (чч:мм:сс)"),
    "end_at": ("time", None, "точное время конца в исходном видео (чч:мм:сс)"),
    "target_len": ("num", (8, 180), "уложить клип в столько секунд"),
    "drop": ("ints", None, "номера фраз, которые вырезать"),
    "replace": ("pairs", None, "исправить слова в субтитрах: было => стало; было => стало"),
    "hook": ("str", 90, "новый текст плашки в начале"),
    "title": ("str", 100, "новое название"),
    "description": ("str", 500, "новое описание"),
    "tags": ("strs", None, "новые теги"),
    "new_moment": ("bool", None, "клиент хочет ДРУГОЙ момент вместо этого"),
    "moment_query": ("str", 200, "какой именно другой момент, если сказал"),
}


def _one(kind: str, rule: Any, v: Any) -> Any:
    """Значение в допустимом виде или None. Модель присылает значения строками."""
    if v is None:
        return None
    t = str(v).strip()
    low = t.lower()
    if kind == "bool":
        return {"true": True, "1": True, "да": True, "yes": True, "on": True,
                "false": False, "0": False, "нет": False, "no": False, "off": False}.get(low)
    if kind in ("num", "int"):
        m = re.match(r"^[+]?(-?\d+(?:[.,]\d+)?)", low)
        if not m:
            return None
        x = max(rule[0], min(rule[1], float(m.group(1).replace(",", "."))))
        return int(round(x)) if kind == "int" else x
    if kind == "enum":
        return low if low in rule else None
    if kind == "color":
        t = t if t.startswith("#") else "#" + t
        try:
            parse_color(t)
        except ValueError:
            return None
        return t
    if kind == "str":
        return re.sub(r"\s+", " ", t)[:rule]
    if kind == "time":
        try:
            return float(parse_timecode(t))
        except ValueError:
            return None
    if kind == "ints":
        return [int(x) for x in re.findall(r"\d+", t)][:200] or None
    if kind == "strs":
        return [x for x in (re.sub(r"[#\s\[\]\"']+", "", x)[:30] for x in t.split(",")) if x][:10] or None
    if kind == "pairs":
        out = []
        for part in re.split(r"[;\n]", t):
            a, sep, b = part.partition("=>")
            if sep and a.strip(" \"'«»"):
                out.append({"from": a.strip(" \"'«»")[:60], "to": b.strip(" \"'«»")[:60]})
        return out[:30] or None
    return None


def clean(changes: Any, *groups: dict) -> dict[str, Any]:
    """Список изменений от модели → только известные поля с допустимыми значениями."""
    if isinstance(changes, dict):
        pairs = list(changes.items())
    elif isinstance(changes, list):
        pairs = [(str(c.get("field")), c.get("value")) for c in changes if isinstance(c, dict)]
    else:
        return {}
    out: dict[str, Any] = {}
    for key, value in pairs:
        for group in groups:
            if key in group:
                v = _one(group[key][0], group[key][1], value)
                if v is None:
                    continue
                out[key] = out[key] + v if isinstance(v, list) and key in out else v
    return out


LABEL = {"subs": "субтитры", "subs_color": "цвет субтитров", "subs_accent": "цвет выделения", "subs_size": "размер субтитров",
         "subs_pos": "место субтитров", "subs_upper": "заглавные буквы", "subs_font": "шрифт", "subs_words": "слов на экране",
         "subs_all": "субтитры всех голосов", "hook_on": "плашка в начале", "hook_seconds": "секунд плашка", "hook_color": "цвет плашки", "hook_box": "фон плашки", "framing_alt": "вторая раскладка", "music": "музыка",
         "music_mood": "настроение музыки", "music_db": "громкость музыки", "framing": "раскладка", "zoom": "увеличение",
         "split_ratio": "размер вебки", "aspect": "формат", "pace": "вырезка пауз", "speed": "скорость", "punch_zoom": "наезды",
         "brightness": "яркость", "contrast": "контраст", "saturation": "насыщенность", "volume_db": "громкость",
         "mirror": "отражение", "progress_bar": "полоса прогресса", "censor": "мат заглушён", "watermark_text": "подпись",
         "cta_text": "надпись в конце", "count": "клипов", "min_len": "не короче", "max_len": "не длиннее", "focus": "ищу",
         "avoid": "без", "range_from": "с", "range_to": "до", "language": "язык", "moments": "ваши моменты", "start_earlier": "начало раньше на", "cut_start": "срезано в начале",
         "end_later": "конец позже на", "cut_end": "срезано в конце", "start_at": "начало", "end_at": "конец", "target_len": "длина", "drop": "вырезано фраз",
         "replace": "исправлено слов", "hook": "текст плашки", "title": "название", "description": "описание", "tags": "теги"}
NAMES = {"duo": "оба в кадре", "split": "вебка сверху", "full": "на весь экран", "cover": "на весь экран по лицу", "pad_blur": "размытый фон", "auto": "авто",
         "top": "сверху", "middle": "по центру", "bottom": "снизу", "off": "выключена", "normal": "обычная", "tight": "плотная",
         "tense": "напряжённая", "hype": "заводная", "funny": "смешная", "epic": "эпичная", "chill": "спокойная",
         "#FFD400": "жёлтый", "#FF3B30": "красный", "#34C759": "зелёный", "#32ADE6": "голубой", "#FF2D92": "розовый",
         "#AF52DE": "фиолетовый", "#FFFFFF": "белый", "#FF8A1F": "оранжевый"}
SECONDS = {"min_len", "max_len", "start_earlier", "cut_start", "end_later", "cut_end", "target_len"}


def describe(changes: dict[str, Any]) -> str:
    """Что сделано на самом деле — из применённых настроек, а не со слов модели."""
    from .util import hhmmss

    out = []
    for k, v in changes.items():
        name = LABEL.get(k)
        if not name:
            continue
        if k == "moments":
            out.append("ваши моменты: " + ", ".join(hhmmss(m["at"]) if "at" in m else f"«{m['quote'][:40]}»" for m in v))
            continue
        if k == "censor":
            out.append("мат заглушён" if v else "мат без цензуры")
        elif isinstance(v, bool):
            out.append(f"{name}: {'да' if v else 'нет'}")
        elif k in ("start_at", "end_at", "range_from", "range_to"):
            out.append(f"{name} {hhmmss(v)}")
        elif k in ("drop", "replace"):
            out.append(f"{name}: {len(v)}")
        elif k in ("description", "tags"):
            out.append(f"{name} обновлено" if k == "description" else "теги обновлены")
        elif k in SECONDS:
            out.append(f"{name} {v:.0f} с")
        elif isinstance(v, float):
            out.append(f"{name}: {v:g}")
        else:
            out.append(f"{name}: {NAMES.get(v, v)}" if v != "" else f"{name}: убрано")
    return ", ".join(out)


def apply(cfg: Config, style: dict[str, Any]) -> Config:
    """Копия настроек с учётом стиля клиента."""
    cfg = dataclasses.replace(cfg)
    direct = {"subs": "subs_enabled", "hook_on": "hook_enabled", "hook_seconds": "hook_seconds", "music": "music_enabled",
              "music_db": "music_level_db", "framing": "framing", "hook_color": "hook_color", "hook_box": "hook_box", "zoom": "zoom", "split_ratio": "split_ratio",
              "punch_zoom": "punch_zoom", "progress_bar": "style_progress_bar", "subs_upper": "style_subtitle_upper",
              "subs_color": "style_text", "subs_accent": "style_accent", "subs_size": "subs_scale", "subs_pos": "subs_pos",
              "subs_words": "subs_words", "pace": "pace", "speed": "speed", "brightness": "brightness",
              "contrast": "contrast", "saturation": "saturation", "volume_db": "volume_db", "mirror": "mirror",
              "censor": "censor", "watermark_text": "watermark_text", "cta_text": "cta_text"}
    for key, attr in direct.items():
        if key in style:
            setattr(cfg, attr, style[key])
    if style.get("subs_font") in FONTS:
        cfg.style_font_text = FONTS[style["subs_font"]]
    if "subs_all" in style:
        cfg.subtitles_speakers = "all" if style["subs_all"] else "streamer"
    if style.get("aspect") in ASPECTS:
        cfg.width, cfg.height = ASPECTS[style["aspect"]]
        # В квадрате и горизонтали вебка сверху не нужна: она и так видна в кадре
        if style["aspect"] == "16:9" and cfg.framing != "pad_blur" or style["aspect"] == "1:1" and cfg.framing == "auto":
            cfg.framing = "full"
    return cfg


def apply_wish(cfg: Config, wish: dict[str, Any]) -> None:
    """Пожелания ко всему заказу: количество, длина, отрезок, тема."""
    if "count" in wish:
        cfg.count_per_stream = min(cfg.count_per_stream, wish["count"])  # больше, чем входит в заказ, не делаем
    lo, hi = wish.get("min_len"), wish.get("max_len")
    if lo or hi:
        hi = hi or max(lo * 1.6, lo + 20)
        lo = lo or max(8.0, hi * 0.45)
        if hi - lo < 4:
            lo = max(8.0, hi - 4)
        cfg.min_len, cfg.max_len = max(8.0, min(lo, hi - 1)), min(180.0, hi)
        cfg.prefer_min, cfg.prefer_max = cfg.min_len, cfg.max_len
        cfg.target_len = (cfg.min_len + cfg.max_len) / 2
    if wish.get("range_from") is not None:
        cfg.range_start = wish["range_from"]
    if wish.get("range_to") and wish["range_to"] > (cfg.range_start or 0) + 60:
        cfg.range_end = wish["range_to"]
    if wish.get("language"):
        cfg.language = wish["language"]
    cfg.focus, cfg.avoid = wish.get("focus", ""), wish.get("avoid", "")
    # Названных моментов не больше, чем клипов в заказе (в пробе — два)
    cfg.moments = tuple(wish.get("moments") or ())[: cfg.count_per_stream]


# ---------------------------------------------------------------- разговор с моделью
def _keys(*groups: dict) -> str:
    lines = []
    for g in groups:
        for k, (kind, rule, text) in g.items():
            hint = {"bool": "true/false", "color": "#RRGGBB", "enum": " | ".join(rule) if kind == "enum" else "",
                    "num": f"{rule[0]}..{rule[1]}" if kind == "num" else "", "int": f"{rule[0]}..{rule[1]}" if kind == "int" else "",
                    "str": "текст", "time": "чч:мм:сс", "ints": "числа через запятую", "strs": "слова через запятую",
                    "pairs": "было => стало"}[kind]
            lines.append(f"- {k} ({hint}): {text}")
    return "\n".join(lines)


RULES = (
    "Верни changes — список {field, value} ТОЛЬКО для того, о чём клиент прямо просит. Ничего не добавляй от себя: "
    "одна просьба — обычно одно поле. Если просьба общая («сделай красиво») — changes пустой.\n"
    "Примеры: «субтитры жёлтые» → subs_color #FFD400; «выделяй слова красным» → subs_accent #FF3B30; «без музыки» → music false; «музыка громкая, мешает, сделай тише» → music_db -34; «музыку погромче» → music_db -18; "
    "«субтитры побольше» → subs_size 1.3; «ускорь немного» → speed 1.15; «без вебки, на весь экран» → framing full; "
    "«чтобы были видны оба / оба собеседника в кадре / двое сразу» → framing duo; "
    "«только он, без игры» → framing cover; «он сверху, игра снизу» → framing split; "
    "«пару клипов только он без игры, а пару с игрой» → framing cover и framing_alt split; "
    "«неоновые субтитры» → subs_color #39FFDF и subs_accent #FF3BF0 (если «не сильно яркие» — приглуши: #7FE8D8 и #E07BE0); "
    "«заголовок/хук/надпись в начале без фона / без чёрной плашки» → hook_box false; «хук такого же цвета» → hook_color тем же цветом; "
    "«чёрно-белое» → saturation 0; «квадрат» → aspect 1:1; «по одному слову» → subs_words 1; «запикай мат» → censor true; "
    "«с 10 минуты» → range_from 00:10:00; «до 40 секунд» → max_len 40; «убери заголовок» → hook_on false; "
    "«момент на 1:23:40» → moment_at 01:23:40; «где он говорит типа "
    "я в шоке с этой игры» → moment_quote я в шоке с этой игры; "
    "«внизу мой ник @abc» → watermark_text @abc; «в конце напиши подпишись» → cta_text Подпишись.\n"
    "Цвета: жёлтый #FFD400, красный #FF3B30, зелёный #34C759, голубой #32ADE6, розовый #FF2D92, фиолетовый #AF52DE, белый #FFFFFF, "
    "оранжевый #FF8A1F.\n"
    "Просьбу, для которой поля нет (перевод или переозвучка, чужие картинки, замена лица и т.п.), назови одной фразой в unsupported; "
    "если таких нет — пустая строка."
)


def _schema(*groups: dict) -> dict:
    fields = [k for g in groups for k in g]
    return {"type": "object", "required": ["changes", "unsupported"], "properties": {
        "changes": {"type": "array", "maxItems": 20, "items": {
            "type": "object", "required": ["field", "value"],
            "properties": {"field": {"type": "string", "enum": fields}, "value": {"type": "string"}}}},
        "unsupported": {"type": "string"}}}


SYSTEM = "Ты переводишь просьбу клиента видеомонтажа в настройки. Отвечай строго JSON."


def _cant(data: dict) -> str:
    text = str(data.get("unsupported") or "").strip()
    return "" if text.lower().strip(" .-") in ("", "нет", "none", "null", "-") else text[:300]


_TC = re.compile(r"(?<![\d:])(\d{1,2}:\d{2}:\d{2}|\d{1,3}:\d{2})(?![\d:])")


def client_moments(text: str, wish: dict[str, Any]) -> list[dict[str, Any]]:
    """Моменты, которые клиент назвал сам: таймкоды (кроме «с … до …») и фраза, которую он помнит."""
    out: list[dict[str, Any]] = []
    ranges = {wish.get("range_from"), wish.get("range_to")}
    for m in _TC.finditer(text):
        before = text[max(0, m.start() - 6):m.start()].lower()
        if re.search(r"(?:^|\s)(?:с|со|от|до|по)\s*$", before):
            continue  # это границы отрезка, а не момент
        try:
            t = float(parse_timecode(m.group(1)))
        except ValueError:
            continue
        if t in ranges or any(abs(t - o.get("at", -1e9)) < 20 for o in out):
            continue
        out.append({"at": t})
    if wish.get("moment_at") is not None and wish["moment_at"] not in ranges \
            and all(abs(wish["moment_at"] - o.get("at", -1e9)) >= 20 for o in out):
        out.append({"at": float(wish["moment_at"])})
    quote = ""
    if m := re.search(r"[«\"“„']([^«»\"“”„']{6,200})[»\"”']", text):
        quote = m.group(1)
    quote = quote or str(wish.get("moment_quote") or "")
    quote = re.sub(r"\s+", " ", quote).strip(" .,!?")
    if len(quote) >= 6 and not _TC.search(quote):
        out.append({"quote": quote[:200]})
    return out[:10]


def plain_numbers(text: str) -> dict[str, Any]:
    """Количество и длина, написанные цифрами: их модель иногда теряет среди других просьб."""
    low, out = text.lower().replace(",", "."), {}
    if m := re.search(r"(?<!\d)(\d{1,4})\s*(?:штук\w*|шт\.?)?\s*(?:клип|видео|ролик|момент|shorts|шортс)", low):
        out["count"] = max(1, min(10, int(m.group(1))))
    elif m := re.search(r"(один|два|две|три|четыре|пять)\s+(?:клип|ролик|момент)", low):
        out["count"] = {"один": 1, "два": 2, "две": 2, "три": 3, "четыре": 4, "пять": 5}[m.group(1)]

    def sec(n: str, unit: str) -> float:
        return float(n) * (60 if unit.startswith("м") else 1)
    unit = r"\s*(сек\w*|с|мин\w*|м)"
    if m := re.search(r"(?:до|не длиннее|не больше|максимум|макс\.?)\s*(\d+(?:\.\d+)?)" + unit, low):
        out["max_len"] = max(12.0, min(180.0, sec(*m.groups())))
    if m := re.search(r"(?:от|не короче|не меньше|минимум|длиннее)\s*(\d+(?:\.\d+)?)" + unit.replace(r"м)", r"м)?"), low):
        if m.group(2):
            out["min_len"] = max(8.0, min(150.0, sec(*m.groups())))
    if m := re.search(r"(?:по|на)\s*(\d+(?:\.\d+)?)" + unit, low):
        n = sec(*m.groups())
        if 10 <= n <= 180:
            out.setdefault("min_len", max(8.0, n * 0.7))
            out.setdefault("max_len", min(180.0, n * 1.15))
    return out


def _ask_patient(cfg: Config, prompt: str, **kw: Any) -> dict | None:
    """Просьбу клиента не пропускаем: если модель не ответила (на новой машине она ещё прогревается),
    ждём её и спрашиваем ещё раз с большим запасом времени."""
    from . import llm

    data = llm._ask(cfg, prompt, **kw)
    if data is None:
        log("модель не ответила — похоже, ещё загружается; спрашиваю ещё раз")
        llm.ensure_server(cfg)
        data = llm._ask(cfg, prompt, timeout=max(cfg.llm_timeout * 2, 480), **kw)
    return data


def parse_wish(cfg: Config, text: str) -> tuple[dict[str, Any], dict[str, Any], str, str]:
    """Пожелание к заказу → (стиль, заказ, чего не умеем, что поняли)."""
    from . import llm

    prompt = (f"Поля:\n{_keys(WISH, STYLE)}\n\n{RULES}\n\n"
              f"Клиент прислал видео на нарезку клипов и написал пожелание:\n<<<\n{text[:1200]}\n>>>")
    data = _ask_patient(cfg, prompt, schema=_schema(WISH, STYLE), system=SYSTEM, temperature=0.0, num_predict=500)
    if data is None:
        return {}, {}, "не получилось разобрать пожелание, сделал как обычно", ""
    style, wish = clean(data.get("changes"), STYLE), clean(data.get("changes"), WISH)
    wish = {**wish, **plain_numbers(text)}
    moments = client_moments(text, wish)
    for k in ("moment_at", "moment_quote"):
        wish.pop(k, None)
    if moments:
        wish["moments"] = moments
    if style.get("music") is False:
        style.pop("music_mood", None)
    return style, wish, _cant(data), describe({**wish, **style})


def parse_edit(cfg: Config, request: str, recipe: dict[str, Any], phrases: list[tuple[int, float, float, str]]) -> dict[str, Any]:
    """Правка готового клипа → {style, edit, unsupported, summary}."""
    from . import llm

    now = {**(recipe.get("style") or {}), "hook": recipe.get("hook"), "title": recipe.get("title")}
    start = recipe["start"]
    lines = "\n".join(f"[{i}] {a - start:.1f}–{b - start:.1f} с: {t}" for i, a, b, t in phrases)
    prompt = (f"Поля:\n{_keys(EDIT, STYLE)}\n\n{RULES}\n"
              "«Короче» без числа — target_len примерно на треть меньше текущей длины. «Убери, где он говорит про X» — drop с номерами этих фраз. "
              "«Исправь слово» — replace. «Заголовок», «плашка», «текст в начале» — это hook; «название ролика» — title. Просит другой заголовок, название или описание без точного текста — придумай сам по фразам клипа "
              "(заголовок до 60 знаков, без кавычек). Просит «другой момент» — new_moment true.\n\n"
              f"Готовый клип, длина {recipe['end'] - start:.0f} с, в исходном видео начинается с "
              f"{int(start) // 3600}:{int(start) % 3600 // 60:02d}:{int(start) % 60:02d}. Сейчас: {json.dumps(now, ensure_ascii=False)}\n"
              f"Фразы клипа (номер, время от начала клипа):\n{lines[: cfg.llm_ctx]}\n\n"
              f"Клиент просит:\n<<<\n{request[:1200]}\n>>>")
    data = _ask_patient(cfg, prompt, schema=_schema(EDIT, STYLE), system=SYSTEM, temperature=0.0, num_predict=900)
    if data is None:
        raise RuntimeError("модель не разобрала просьбу")
    style, edit = clean(data.get("changes"), STYLE), clean(data.get("changes"), EDIT)
    if re.search(r"заголов|плашк|подводк", request.lower()) and "title" in edit and "hook" not in edit:
        edit["hook"] = edit["title"][:90]
    return {"style": style, "edit": edit, "unsupported": _cant(data),
            "summary": describe({**{k: v for k, v in edit.items() if k not in ("new_moment", "moment_query")}, **style})}


_OTHER = re.compile(r"(друг(?:ой|ую|ое|ие)\s+(?:момент|кусок|отрывок|фрагмент|сцен)|(?:найди|выбери|возьми|поменяй|замени)\s+(?:мне\s+)?"
                    r"(?:другой\s+)?(?:момент|кусок|отрывок|фрагмент|сцен))", re.I)


def wants_other(request: str) -> bool:
    """Просят другой момент вместо этого клипа — понятно и без модели."""
    return bool(_OTHER.search(request))


# ---------------------------------------------------------------- мат
_BAD = re.compile(
    r"пизд|муда[кч]|пид[оа]р|гандон|залуп|долбоеб|"
    r"^(?:на|по|ни|о|до|за|а|не)?ху(?:й|е|я|ю|и$)|^(?:о|а)?бля(?:$|д|т|х$)|^сук(?:а|и|е|у|ой)$|^суч(?:к|ар)|"
    r"^(?:за|на|вы|про|у|от|по|съ|с|объ|до|под|пере|разъ|раз|при|въ)?еб(?:а|л|у|н|ы|и|е|о|ш|$)")


def is_bad(word: str) -> bool:
    w = re.sub(r"[^а-я]", "", word.lower().replace("ё", "е"))
    return bool(w) and bool(_BAD.search(w)) and not w.startswith("себе")


def mask(word: str) -> str:
    return word[:1] + "*" * max(1, len(word) - 2) + word[-1:] if len(word) > 2 else "***"
