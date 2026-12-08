from __future__ import annotations

import re
from pathlib import Path

from . import spec
from .config import Config
from .transcribe import Word
from .util import ass_color, ass_time

HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}
WrapStyle: 2
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Sub,{font},{sub_size},{text},{text},{dark},{dark},-1,0,0,0,100,100,1,0,1,{sub_outline},0,2,{sub_margin},{sub_margin},50,1
Style: SubOther,{font},{other_size},{other_col},{other_col},{dark},{dark},0,-1,0,0,100,100,1,0,1,{other_outline},0,2,{sub_margin},{sub_margin},50,1
Style: Hook,{font},{hook_size},&H00FFFFFF,&H00FFFFFF,{hook_box},{hook_box},-1,0,0,0,100,100,0,0,{hook_border},8,60,60,60,1
Style: Mark,{font},40,&H00DDDDDD,&H000000FF,&H00101010,&H80000000,-1,0,0,0,100,100,2,0,1,4,1,2,40,40,20,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


_NO_GLYPH = re.compile("[\U0001F000-\U0001FAFF☀-➿️‍⬀-⯿\U000E0000-\U000E007F]")


def _clean(text: str) -> str:
    # Эмодзи в шрифте плашки нет — вместо них были бы пустые квадратики
    text = _NO_GLYPH.sub("", text)
    return re.sub(r"\s{2,}", " ", text.replace("{", "(").replace("}", ")").replace("\n", " ")).strip()


def _display(text: str) -> str:
    """Слово для субтитра: без запятых и точек по краям, «?» и «!» оставляем."""
    word = _clean(text).strip(",.;:…«»\"'")
    return word or _clean(text)


def _wrap(text: str, max_chars: int, max_lines: int) -> list[str]:
    words = _clean(text).split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) <= max_chars or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
        if len(lines) >= max_lines:
            break
    if current and len(lines) < max_lines:
        lines.append(current)
    if not lines:
        return []
    # Если текст не влез — подрезаем хвост последней строки.
    if len(lines) == max_lines and len(" ".join(words)) > sum(
        len(l) for l in lines
    ) + len(lines):
        lines[-1] = lines[-1][: max(4, max_chars - 1)].rstrip() + "…"
    return lines


def _group_words(
    words: list[Word], max_words: int = 4, max_chars: int = 20
) -> list[list[Word]]:
    groups: list[list[Word]] = []
    current: list[Word] = []
    for word in words:
        text = _clean(word.text)
        if not any(ch.isalnum() for ch in text):  # тире и многоточие отдельным «словом» не показываем
            continue
        if not current:
            current = [word]
            continue
        if getattr(word, "speaker", "streamer") != getattr(current[0], "speaker", "streamer"):
            groups.append(current)
            current = [word]
            continue
        if word.start - min(current[-1].end, current[-1].start + 1.2) > 0.9:  # пауза — новая строка, старая не висит
            groups.append(current)
            current = [word]
            continue
        joined = " ".join(w.text for w in current + [word])
        if len(current) >= max_words or len(joined) > max_chars:
            groups.append(current)
            current = [word]
        else:
            current.append(word)
    if current:
        groups.append(current)
    return groups


def build(
    cfg: Config,
    out_path: Path,
    *,
    duration: float,
    hook: str,
    hook_dur: float,
    words: list[Word],
    channel: str,
    hook_y: int | None = None,
    subs_y: int | None = None,
    mode: str = "pad_blur",
    people: bool = False,
) -> Path:
    width, height = cfg.width, cfg.height
    full_frame = mode != "pad_blur"
    hook_y = hook_y if hook_y is not None else max(150, height // 7)
    subs_y = subs_y if subs_y is not None else int(height * 0.845)
    sub_size = int(round((78 if full_frame else cfg.subtitle_size) * cfg.subs_scale))
    if cfg.subs_pos == "top":
        subs_y = int(height * 0.14)
    elif cfg.subs_pos == "middle":
        subs_y = height // 2
    elif cfg.subs_pos == "bottom":
        subs_y = int(height * 0.82)
    if cfg.subs_pos != "auto" and abs(hook_y - subs_y) < 260:  # плашка и субтитры не должны накладываться
        hook_y = subs_y + 420 if subs_y < height // 2 else max(160, subs_y - 420)
    sub_outline = 8 if full_frame else 7
    other_size = max(36, int(round(sub_size * 0.85)))
    other_outline = max(4, sub_outline - 1)
    sub_margin = 90 if full_frame else 50
    text_col = ass_color(cfg.style_text)
    other_col = ass_color("#B8B8C8")
    dark_col = ass_color(cfg.style_dark)
    accent_col = ass_color(cfg.style_accent)
    hook_box_col = ass_color(cfg.style_dark, alpha=38)  # плашка ~15% прозрачности
    # Без фона: буквы с тёмной обводкой и лёгкой тенью вместо подложки
    hook_border = "3,20,0" if cfg.hook_box else "1,7,3"
    if not cfg.hook_box:
        hook_box_col = ass_color(cfg.style_dark)
    accent_tag = r"{\c" + accent_col + r"&}"
    white_tag = r"{\c" + text_col + r"&}"
    lines: list[str] = [
        HEADER.format(
            w=width,
            h=height,
            font=cfg.style_font_text,
            sub_size=sub_size,
            sub_outline=sub_outline,
            other_size=other_size,
            other_col=other_col,
            other_outline=other_outline,
            sub_margin=sub_margin,
            hook_size=cfg.hook_size,
            text=text_col,
            dark=dark_col,
            hook_box=hook_box_col,
            hook_border=hook_border,
        )
    ]

    # --- хук ---
    hook_lines = _wrap(hook, max_chars=17, max_lines=4)
    if hook_lines:
        cleaned = [_clean(line) for line in hook_lines]
        # Первая строка — цветом акцента, остальные белым (стиль Hook).
        if cfg.hook_color:  # клиент выбрал цвет плашки — весь текст им
            cleaned[0] = r"{\c" + ass_color(cfg.hook_color) + r"&}" + cleaned[0]
        else:
            cleaned[0] = accent_tag + cleaned[0] + r"{\c&H00FFFFFF&}"
        text = r"\N".join(cleaned)
        start = 0.0
        end = max(1.2, min(duration - 0.1, hook_dur))
        anim = r"{\fad(0,260)\t(0,220,\fscx104\fscy104)}"  # видна с первого кадра: он же обложка
        lines.append(
            f"Dialogue: 1,{ass_time(start)},{ass_time(end)},Hook,,0,0,0,,"
            f"{anim}{{\\an5\\pos({width // 2},{hook_y})}}{text}"
        )

    # --- субтитры (по словам, с подсветкой текущего) ---
    # События идут строго друг за другом: соседние группы не пересекаются по времени,
    # иначе две строки рисуются одна поверх другой.
    if people:  # разговор: цвет один на всех, поэтому и строки не делим по говорящим
        words = [Word(start=w.start, end=w.end, text=w.text) for w in words]
    sub_words = (
        [w for w in words if getattr(w, "speaker", "streamer") == "streamer"]
        if cfg.subtitles_speakers == "streamer" and not people
        else words
    )
    grouped = (
        _group_words(sub_words, max_words=cfg.subs_words, max_chars=max(10, int(24 / max(1.0, cfg.subs_scale))))
        if cfg.subs_words
        else _group_words(sub_words, max_words=3, max_chars=max(10, int(18 / max(1.0, cfg.subs_scale))))
        if full_frame
        else _group_words(sub_words, max_chars=max(10, int(20 / max(1.0, cfg.subs_scale))))
    )
    groups = [[w for w in g if 0.0 <= w.start < duration] for g in grouped]
    groups = [g for g in groups if g]
    pos = f"{{\\pos({width // 2},{subs_y})}}"
    prev_end = 0.0
    for gi, group in enumerate(groups):
        last = group[-1]
        # Whisper иногда растягивает последнее слово на всю паузу — не держим строку дольше 1.4 с.
        group_end = min(last.end, last.start + 1.2) + 0.2
        if gi + 1 < len(groups):
            group_end = min(group_end, groups[gi + 1][0].start)
        group_end = min(group_end, duration)
        rendered = [_display(w.text) for w in group]
        if cfg.censor:
            rendered = [spec.mask(r) if spec.is_bad(r) else r for r in rendered]
        if cfg.style_subtitle_upper:
            rendered = [r.upper() for r in rendered]
        if getattr(group[0], "speaker", "streamer") != "streamer":
            start = max(group[0].start, prev_end)
            end = min(group_end, duration)
            if end - start >= 0.04:
                text = "«" + " ".join(rendered) + "»"
                lines.append(
                    f"Dialogue: 2,{ass_time(start)},{ass_time(end)},SubOther,,0,0,0,,{{\\fad(60,0)}}{pos}{text}"
                )
                prev_end = end
            continue
        for i, word in enumerate(group):
            start = max(word.start, prev_end)
            end = group[i + 1].start if i + 1 < len(group) else group_end
            end = min(max(end, start + 0.08), group_end)
            if end - start < 0.04:
                continue
            pieces = [
                (
                    accent_tag
                    + r"{\fscx112\fscy112}"
                    + rendered[j]
                    + r"{\fscx100\fscy100}"
                    + white_tag
                )
                if j == i
                else rendered[j]
                for j in range(len(group))
            ]
            fade = r"{\fad(60,0)}" if i == 0 else ""
            lines.append(
                f"Dialogue: 2,{ass_time(start)},{ass_time(end)},Sub,,0,0,0,,{fade}{pos}{' '.join(pieces)}"
            )
            prev_end = end

    # --- подпись канала (по умолчанию выключена: render.watermark; в split/switch не ставим) ---
    if channel and getattr(cfg, "watermark", False) and mode not in ("split", "switch"):
        mark = _clean("@" + channel.replace("@", ""))
        lines.append(
            f"Dialogue: 0,{ass_time(0.2)},{ass_time(max(1.0, duration - 0.2))},Mark,,0,0,0,,"
            f"{{\\pos({width // 2},{height - 60})\\alpha&H60&}}{mark}"
        )

    if cfg.watermark_text:
        lines.append(
            f"Dialogue: 0,{ass_time(0.2)},{ass_time(max(1.0, duration - 0.2))},Mark,,0,0,0,,"
            f"{{\\an5\\pos({width // 2},{height - 70})\\alpha&H40&}}{_clean(cfg.watermark_text)}"
        )
    if cfg.cta_text:
        cta = [_clean(x) for x in _wrap(cfg.cta_text, max_chars=20, max_lines=3)]
        lines.append(
            f"Dialogue: 3,{ass_time(max(0.0, duration - 3.0))},{ass_time(duration)},Hook,,0,0,0,,"
            f"{{\\fad(200,0)\\an5\\pos({width // 2},{int(height * 0.3)})}}" + r"\N".join(cta)
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
