"""Пошаговый сценарист на локальной модели (Ollama).

Одна просьба «придумай сюжет, картинки и строгий JSON сразу» даёт слабый текст. Здесь — как у живого автора:
факты → несколько разных сюжетов → выбор лучшего → текст в нескольких вариантах → проверка кодом и редактором →
и только потом описания картинок. Текст пишется обычными строками, без JSON.
"""
from __future__ import annotations

import json
import logging
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable

import llm

log = logging.getLogger(__name__)
IDEAS = int(os.environ.get("WRITER_IDEAS", "6"))
DRAFTS = int(os.environ.get("WRITER_DRAFTS", "3"))
THINK = os.environ.get("WRITER_THINK", "0") == "1"

AUTHOR = ("Ты опытный русский сценарист коротких роликов. Пишешь простыми живыми фразами, как рассказывают историю другу. "
          "Любишь конкретику: предметы, поступки, причины. Не любишь пафос, афоризмы и красивые пустые слова.")

EXAMPLES = """Примеры хорошего текста (учись манере, сюжеты не копируй):

Тема «старый почтальон»:
1. Десять лет почтальон носил письма в дом, где давно никто не жил.
2. Соседи смеялись, а он каждое утро опускал конверт в ржавый ящик.
3. Однажды ящик оказался пуст, и на крыльце сидела девочка с рюкзаком.
4. Она достала пачку его писем и спросила, кто такая Вера.
5. Почтальон снял фуражку: так звали жену, которая ждала его с войны.
6. Девочка показала паспорт бабушки. Вера прожила долго и письма сохранила все.

Тема «почему кошки мурлыкают»:
1. Кошка мурлычет, даже когда ей больно, и вот почему.
2. Мышцы гортани дрожат примерно двадцать пять раз в секунду.
3. Такую же частоту врачи применяют, чтобы быстрее срастались кости.
4. Поэтому раненая кошка забивается в угол и мурлычет часами.
5. Котёнок начинает мурчать на второй день: так мать находит его вслепую.
6. Так что у вас на коленях сидит маленький прибор для физиотерапии."""

BAD = [
    (re.compile(r"\bне\b[^.!?]{1,40}[—–-]\s*(а\s|он|она|это)", re.I), "оборот «не X — а Y»"),
    (re.compile(r"\w+\s+[—–]\s+это\b", re.I), "оборот «X — это Y»"),
    (re.compile(r"мир (изменился|замер|остановился)|сам(а|о)? (стал|свет)|взорвал|не поверил своим глазам|"
                r"навсегда изменил|и тогда он понял|это было только начало|часть чего-то большего", re.I), "штамп"),
    (re.compile(r"[A-Za-z]{3,}"), "латиница"),
]


def line_problems(line: str) -> list[str]:
    words = len(line.split())
    out = []
    if words < 8:
        out.append(f"слишком коротко ({words} слов, нужно 10–13)")
    if words > 14:
        out.append(f"слишком длинно ({words} слов, нужно 10–13)")
    return out + [name for rx, name in BAD if rx.search(line)]


def parse_lines(text: str, n: int) -> list[str]:
    """Строки «1. текст» из ответа модели. Ошибка, если их не ровно n."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    found = re.findall(r"^\s*\**(\d+)[.)]\**\s*(.+?)\s*$", text, re.M)
    lines: list[str] = []
    for num, t in found:
        if int(num) == 1:
            lines = []  # модель могла сначала набросать черновик — берём последний список
        lines.append(t.strip().strip("*").strip("«»\"").strip())
    if len(lines) != n or not all(lines):
        raise ValueError(f"нужно {n} строк, получено {len(lines)}")
    return lines


def ask(prompt: str, temperature: float, max_tokens: int = 1500, think: bool = False, as_json: bool = False) -> str:
    body: dict[str, Any] = {
        "model": llm.SCRIPT_MODEL, "stream": False, "keep_alive": "2m", "think": think,
        "messages": [{"role": "system", "content": AUTHOR}, {"role": "user", "content": prompt}],
        "options": {"temperature": temperature, "top_p": 0.95, "num_ctx": 8192,
                    "num_predict": max_tokens + (3000 if think else 0)}}
    if as_json:
        body["format"] = "json"

    def post() -> dict:
        req = urllib.request.Request(f"{llm.OLLAMA_URL}/api/chat", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=420) as r:
            return json.loads(r.read())

    try:
        data = post()
    except urllib.error.HTTPError as e:
        if e.code != 400 or "think" not in body:
            raise
        body.pop("think")  # модель без режима размышления
        data = post()
    return data["message"]["content"].strip()


def free_vram() -> None:
    """Сразу выгрузить модель: дальше видеопамять нужна ComfyUI."""
    try:
        req = urllib.request.Request(f"{llm.OLLAMA_URL}/api/generate",
                                     json.dumps({"model": llm.SCRIPT_MODEL, "keep_alive": 0}).encode(),
                                     {"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=30).read()
    except Exception as e:  # noqa: BLE001
        log.warning("Не удалось выгрузить модель сценариев: %s", e)


def retry(fn: Callable[[], Any], attempts: int = 3) -> Any:
    last: Exception | None = None
    for _ in range(attempts):
        try:
            return fn()
        except (ValueError, KeyError, TypeError) as e:
            last = e
    raise ValueError(f"модель не справилась: {last}")


def _wiki_api(**params: Any) -> dict:
    q = urllib.parse.urlencode({"action": "query", "format": "json", **params})
    req = urllib.request.Request("https://ru.wikipedia.org/w/api.php?" + q, headers={"User-Agent": "script-worker/1.0"})
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read()).get("query", {})


def wiki(brief: str, query: str, limit: int = 3500) -> str:
    """Выдержка из русской Википедии, чтобы модель не выдумывала факты. Нет подходящей статьи — пусто."""
    try:
        seen: dict[str, str] = {}
        for q in dict.fromkeys((query, brief)):
            for h in _wiki_api(list="search", srsearch=q, srlimit=5).get("search", []):
                seen.setdefault(h["title"], re.sub(r"<[^>]+>|&\w+;", "", h.get("snippet", "")))
        titles = list(seen)[:8]
        if not titles:
            return ""
        listed = "\n".join(f"{i}. {t}: {seen[t][:150]}" for i, t in enumerate(titles, 1))
        pick = int(json.loads(ask(
            f"Тема ролика: «{brief}». Статьи энциклопедии:\n{listed}\n\nКакая статья прямо отвечает на тему? Название-тёзка "
            "(сериал, фильм, песня, другой предмет) не подходит. Если подходящей нет, верни 0. "
            'Верни JSON {"reason": "одно предложение", "best": номер}.', 0.1, 400, as_json=True))["best"])
        if not 1 <= pick <= len(titles):
            return ""
        pages = _wiki_api(prop="extracts", explaintext=1, titles=titles[pick - 1])["pages"]
        page = next(iter(pages.values()))
        words = {x[:5] for x in re.findall(r"\w{5,}", f"{brief} {query}".lower())}
        paras = [p for p in re.sub(r"\n{2,}", "\n", page.get("extract", "")).split("\n") if len(p) > 80]
        # Начало статьи + абзацы, где больше слов из темы
        paras = paras[:2] + sorted(paras[2:], key=lambda p: -sum(x in p.lower() for x in words))
        return f"{page['title']}:\n" + "\n".join(paras)[:limit]
    except Exception as e:  # noqa: BLE001
        log.warning("Википедия недоступна: %r", e)
        return ""


def write_script(brief: str, n: int, progress: Callable[[str], None], storyboard_format: str,
                 validate: Callable[[Any], None]) -> dict[str, Any]:
    progress("разбираюсь в теме")
    kind = retry(lambda: json.loads(ask(
        f"Тема ролика: «{brief}». Верни JSON {{\"kind\": \"facts\" или \"story\", \"search\": \"2–4 слова для поиска в энциклопедии\"}}. "
        "facts — если зритель ждёт правду (почему, как устроено, история, наука), story — если это выдуманная история.",
        0.1, 120, as_json=True)))
    facts = wiki(brief, str(kind.get("search") or brief)) if kind.get("kind") == "facts" else ""
    rule = (f"Опирайся на эти факты, относящиеся к теме, ничего не выдумывай и от темы не уходи:\n{facts}\n" if facts else
            "Если нужны факты, бери только общеизвестные.\n" if kind.get("kind") == "facts" else "")

    progress("придумываю сюжеты")
    what = ("подачи фактов: с какого удивительного факта начать, как он объясняется, чем закончить"
            if kind.get("kind") == "facts" else
            "сюжетов: чего хочет герой, что мешает, что он делает, какой неожиданный, но логичный финал. "
            "Финал должен объяснять загадку из начала")
    ideas = retry(lambda: parse_lines(ask(
        f"Тема ролика: «{brief}».\n{rule}Придумай {IDEAS} совсем разных {what}. Без магии, снов и пафоса, если их нет в теме. "
        f"Каждый вариант — 2–3 предложения одной строкой. Формат: «1. ...» … «{IDEAS}. ...».", 1.0, 1600), IDEAS))
    listed = "\n".join(f"{i}. {t}" for i, t in enumerate(ideas, 1))

    def choose(prompt: str, limit: int) -> int:
        d = json.loads(ask(prompt, 0.3, 1200, think=THINK, as_json=True))
        k = int(d["best"])
        if not 1 <= k <= limit:
            raise ValueError("номер вне списка")
        return k - 1

    def choose_safe(prompt: str, limit: int) -> int:
        """Сбой выбора не должен губить сценарий — берём первый вариант."""
        try:
            return retry(lambda: choose(prompt, limit))
        except ValueError as e:
            log.warning("Выбор варианта не удался: %s", e)
            return 0

    best = choose_safe(
        f"Тема: «{brief}». Варианты:\n{listed}\n\nСначала коротко сравни их: понятно ли с первого раза, есть ли загадка в начале, "
        "вытекает ли финал из событий, легко ли показать картинками с одним героем. "
        'Верни JSON {"compare": "одно предложение", "best": номер}.', IDEAS)
    idea = ideas[best]
    progress("пишу текст")

    def draft() -> list[str]:
        return parse_lines(ask(
            f"{EXAMPLES}\n\nТеперь твоя тема: «{brief}».\nЗамысел: {idea}\n{rule}"
            f"Напиши текст рассказчика: ровно {n} строк «1. ...» … «{n}. ...», в каждой 10–13 слов.\n"
            "Строка 1 сразу показывает странное событие или факт. Каждая следующая вытекает из прошлой. Последняя даёт разгадку "
            "или поворот. Пиши полными предложениями, в каждом кто-то что-то делает. Только строки, без пояснений.", 0.8, 700), n)

    drafts: list[list[str]] = []
    for _ in range(DRAFTS):
        try:
            drafts.append(retry(draft, 2))
        except ValueError as e:
            log.warning("Черновик не получился: %s", e)
    if not drafts:
        raise ValueError("ни один черновик не получился")
    drafts.sort(key=lambda d: sum(len(line_problems(x)) for x in d))
    drafts = drafts[:4]  # меньше всего замечаний у первых
    if len(drafts) > 1:
        shown = "\n\n".join(f"Вариант {i}:\n" + "\n".join(d) for i, d in enumerate(drafts, 1))
        k = choose_safe(
                f"Тема: «{brief}». Выбери текст, который интереснее и логичнее, с грамотным русским языком и сильным финалом.\n{shown}\n\n"
                'Верни JSON {"compare": "одно предложение", "best": номер}.', len(drafts))
        lines = drafts[k]
    else:
        lines = drafts[0]

    progress("редактирую текст")
    for _ in range(2):
        notes = [f"строка {i}: {', '.join(p)}" for i, x in enumerate(lines, 1) if (p := line_problems(x))]
        text = "\n".join(f"{i}. {x}" for i, x in enumerate(lines, 1))
        try:
            fixed = parse_lines(ask(
                f"Ты придирчивый редактор. Тема: «{brief}». Текст рассказчика:\n{text}\n\n{rule}"
                + (f"Обязательно исправь: {'; '.join(notes)}.\n" if notes else "")
                + "Прочитай как зритель, который слышит это впервые: всё ли понятно, кто что делает, нет ли провала между строками, "
                f"ошибок и неестественных слов. Исправь только плохое, хорошее оставь дословно. Верни все {n} строк «1. ...», "
                "в каждой 10–13 слов, без пояснений.", 0.4, 700, think=THINK), n)
        except ValueError:
            break
        if sum(len(line_problems(x)) for x in fixed) <= sum(len(line_problems(x)) for x in lines):
            lines = fixed
        if not notes:
            break

    progress("придумываю картинки")
    fixed_text = "\n".join(f"{i}. {x}" for i, x in enumerate(lines, 1))

    def board() -> dict[str, Any]:
        d = json.loads(ask(
            f"Вот готовый текст ролика на тему «{brief}»:\n{fixed_text}\n\nПридумай к нему название, главного героя и картинки. "
            "Текст не меняй: поле narration скопируй дословно. Картинка сцены показывает именно то, о чём её строка.\n"
            + storyboard_format, 0.5, 3000, as_json=True))
        if isinstance(d.get("scenes"), list) and len(d["scenes"]) == n:
            for s, line in zip(d["scenes"], lines):
                s["narration"] = line
        validate(d)
        return d

    result = retry(board)
    result["_writer"] = {"kind": kind.get("kind"), "ideas": ideas, "best": best + 1, "drafts": drafts}
    return result
