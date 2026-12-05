from __future__ import annotations

import json
import re
import shutil
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .config import Config
from .facecam import FaceCam
from .util import ffmpeg, ffmpeg_color, log, media_duration, run, warn

LayoutMode = Literal["split", "switch", "full", "cover", "pad_blur"]


@dataclass
class Layout:
    """Где на вертикальном кадре стоит игровое видео (для субтитров и хука)."""

    fg_top: int
    fg_bottom: int
    width: int
    height: int
    mode: LayoutMode = "pad_blur"

    people: bool = False

    @property
    def hook_y(self) -> int:
        if self.people:
            return int(self.height * 0.555)  # под лицом, над субтитрами
        if self.mode in ("full", "cover"):
            return max(150, int(self.height * 0.15))
        if self.mode != "pad_blur":
            # Чуть выше шва: подводка в 3 строки не должна наезжать на субтитры.
            return self.fg_top - 90
        # Хук — по центру верхней размытой полосы, но не выше 140 px.
        return max(140, self.fg_top // 2)

    @property
    def subs_y(self) -> int:
        if self.people:
            return int(self.height * 0.73)  # на груди: лицо и губы видны
        if self.mode != "pad_blur":
            return min(self.height - 320, self.fg_top + 230)
        # Субтитры — чуть ниже видео, в верхней трети нижней полосы.
        free = self.height - self.fg_bottom
        return min(self.height - 220, self.fg_bottom + max(110, int(free * 0.30)))


def _no_cam_mode(cfg: Config) -> LayoutMode:
    return "pad_blur" if cfg.no_cam_layout == "blur" else "full"


def _resolve_mode(
    cfg: Config,
    cam: FaceCam | None,
    cam_timeline: list[tuple[float, float, bool]] | None = None,
) -> LayoutMode:
    if cfg.framing == "full":
        return "full"
    if cfg.framing == "pad_blur":
        return "pad_blur"
    if cfg.framing == "cover":
        return "cover"
    if cfg.framing == "split":
        return "split" if cam is not None else _no_cam_mode(cfg)
    if cam is None:
        return _no_cam_mode(cfg)
    if cam.kind != "overlay":
        return "cover"
    if cam.second is not None or not cam_timeline:
        return "split"
    total = sum(max(0.0, e - s) for s, e, _ in cam_timeline)
    if total <= 0:
        return "split"
    share = sum(max(0.0, e - s) for s, e, on in cam_timeline if on) / total
    if share >= 0.90:
        return "split"
    if share <= 0.10:
        return _no_cam_mode(cfg)
    return "switch"


def _split_top_height(cfg: Config) -> int:
    top_h = round(cfg.height * cfg.split_ratio)
    top_h -= top_h % 2
    return max(2, min(cfg.height - 2, top_h))


MIN_CAM_SHARE = 0.30  # вебка занимает не меньше 30% высоты кадра


def _dual_crops(cfg: Config, cam: FaceCam) -> tuple[int, list[tuple[int, int, int, int]]]:
    """Две вебки рядом в верхней полосе: высота полосы и вырезки (cw, ch, cx, cy) — левая, правая."""
    top_h = round(cfg.height * 0.34)
    top_h -= top_h % 2
    ar = (cfg.width / 2) / top_h
    out = []
    for c in sorted([cam, cam.second], key=lambda c: c.box[0]):  # type: ignore[list-item]
        bx, by, bw, bh = c.box
        fx, fy, fw, fh = c.face
        cw = min(bw, int(round(bh * ar)))
        ch = min(bh, int(round(cw / ar)))
        cw, ch = max(2, cw - cw % 2), max(2, ch - ch % 2)
        cx = max(bx, min(bx + bw - cw, int(round(fx + fw / 2 - cw / 2))))
        cy = max(by, min(by + bh - ch, int(round(fy + fh / 2 - 0.42 * ch))))
        out.append((cw, ch, cx, cy))
    return top_h, out


def _cam_crop(cfg: Config, cam: FaceCam) -> tuple[int, int, int, int, int]:
    if cam.second is not None:
        top_h, crops = _dual_crops(cfg, cam)
        return (top_h, *crops[0])
    """Верхняя полоса раскладки «вебка + игра»: (высота полосы, cw, ch, cx, cy вырезки).

    Раньше вебку всегда обрезали под полосу 1080x960 (почти квадрат): у вебки 16:9
    отрезались бока, и лицо увеличивалось в 3.5-5 раз — мыло, «растянутое» лицо.
    Теперь полоса подстраивается под форму вебки (от 30% до split_ratio высоты кадра):
    вебка 16:9 показывается целиком, увеличение примерно вдвое меньше, игре больше места.
    Пропорции картинки сохраняются всегда (вырезка и полоса одной формы).
    """
    w = cfg.width
    bx, by, bw, bh = cam.box
    fx, fy, fw, fh = cam.face
    max_h = _split_top_height(cfg)
    min_h = round(cfg.height * MIN_CAM_SHARE)
    min_h -= min_h % 2
    top_h = round(w * bh / max(1, bw))
    top_h -= top_h % 2
    top_h = max(min(min_h, max_h), min(max_h, top_h))
    top_ar = w / top_h
    if bw / bh > top_ar:
        ch = bh
        cw = min(bw, max(2, int(round(bh * top_ar))))
    else:
        cw = bw
        ch = min(bh, max(2, int(round(bw / top_ar))))
    fcx, fcy = fx + fw / 2.0, fy + fh / 2.0
    cx = max(bx, min(bx + bw - cw, int(round(fcx - cw / 2.0))))
    cy = max(by, min(by + bh - ch, int(round(fcy - 0.40 * ch))))
    return top_h, cw, ch, cx, cy


def layout(
    cfg: Config,
    src_w: int,
    src_h: int,
    cam: FaceCam | None = None,
    cam_timeline: list[tuple[float, float, bool]] | None = None,
) -> Layout:
    w, h = cfg.width, cfg.height
    mode = _resolve_mode(cfg, cam, cam_timeline)
    if mode != "pad_blur":
        top_h = _cam_crop(cfg, cam)[0] if (mode in ("split", "switch") and cam is not None) \
            else _split_top_height(cfg)
        return Layout(fg_top=top_h, fg_bottom=h, width=w, height=h, mode=mode)
    fg_h = _fg_height(cfg, src_w, src_h)
    top = (h - fg_h) // 2
    return Layout(fg_top=top, fg_bottom=top + fg_h, width=w, height=h, mode="pad_blur")


def _fg_height(cfg: Config, src_w: int, src_h: int) -> int:
    """Высота игрового окна: видео увеличено в cfg.zoom раз и обрезано по бокам."""
    aspect = (src_h / src_w) if src_w and src_h else 9 / 16
    fg_h = round(cfg.width * cfg.zoom * aspect)
    fg_h = min(fg_h, cfg.height)
    return fg_h - fg_h % 2


def _pulse_expr(cfg: Config, pulses: list[float]) -> str | None:
    """Выражение 0..1 «удара» зума на пиках (по времени t)."""
    peaks = [p for p in pulses if p > 0.3][:3]
    if not cfg.punch_zoom or not peaks:
        return None
    parts = []
    for t in peaks:
        a, b, c = max(0.0, t - 0.12), t, t + 0.7
        # Быстрый наезд за 0.12 с и плавный отъезд за 0.7 с.
        parts.append(
            f"if(between(t,{a:.3f},{b:.3f}),(t-{a:.3f})/{max(0.01, b - a):.3f},"
            f"if(between(t,{b:.3f},{c:.3f}),({c:.3f}-t)/{c - b:.3f},0))"
        )
    return "+".join(parts)


def _split_graph(
    cfg: Config,
    src_w: int,
    src_h: int,
    cam: FaceCam,
    pulse: str | None,
    cam_label: str = "[cam]",
    game_label: str = "[game]",
    out_label: str = "[base]",
    split_input: bool = True,
) -> str:
    w, h, fps = cfg.width, cfg.height, cfg.fps
    amount = 0.08

    bx, by, bw, bh = cam.box
    top_h, cw, ch, cx, cy = _cam_crop(cfg, cam)
    bot_h = h - top_h
    if cam.second is not None:  # два стримера: две вебки рядом
        _, crops = _dual_crops(cfg, cam)
        hw = (w // 2) // 2 * 2
        (aw, ah, ax, ay), (bw2, bh2, bx2, by2) = crops
        top_chain = (
            f"{cam_label}fps={fps},split=2[c1][c2];"
            f"[c1]crop={aw}:{ah}:{ax}:{ay},scale={hw}:{top_h}:flags=lanczos,setsar=1[t1];"
            f"[c2]crop={bw2}:{bh2}:{bx2}:{by2},scale={w - hw}:{top_h}:flags=lanczos,setsar=1[t2];"
            f"[t1][t2]hstack=inputs=2,drawbox=x={hw - 3}:y=0:w=6:h={top_h}:color=black@0.85:t=fill,"
            f"unsharp=5:5:0.4:3:3:0.0[top]"
        )
    else:
        top_chain = (
            f"{cam_label}fps={fps},crop={cw}:{ch}:{cx}:{cy},"
            f"scale={w}:{top_h}:flags=lanczos,unsharp=5:5:0.4:3:3:0.0,setsar=1[top]"
        )

    bot_ar = w / bot_h
    gh = src_h
    gw = int(round(src_h * bot_ar))
    if gw > src_w:
        gw = src_w
        gh = min(src_h, max(2, int(round(src_w / bot_ar))))
    gx = (src_w - gw) // 2
    gy = (src_h - gh) // 2

    ix = max(0, min(gx + gw, bx + bw) - max(gx, bx))
    iy = max(0, min(gy + gh, by + bh) - max(gy, by))
    # Любой кусок вебки в игровой половине заметен (дублирует лицо сверху) —
    # сдвигаем кадр игры в сторону от вебки, насколько позволяет ширина кадра.
    if (ix * iy) / max(1, gw * gh) > 0.002:
        if (bx + bw / 2.0) < src_w / 2.0:
            gx = max(gx, min(src_w - gw, bx + bw))
        else:
            gx = min(gx, max(0, bx - gw))

    if pulse:
        sw = f"trunc({w}*(1+{amount}*({pulse}))/2)*2"
        sh = f"trunc({bot_h}*(1+{amount}*({pulse}))/2)*2"
        bot_scale = (
            f"scale=w='{sw}':h='{sh}':eval=frame:flags=bicubic,crop={w}:{bot_h}"
        )
    else:
        bot_scale = f"scale={w}:{bot_h}:flags=lanczos"
    bot_chain = f"{game_label}fps={fps},crop={gw}:{gh}:{gx}:{gy},{bot_scale},setsar=1[bot]"

    prefix = f"[0:v]split=2{cam_label}{game_label};" if split_input else ""
    return f"{prefix}{top_chain};{bot_chain};[top][bot]vstack=inputs=2{out_label}"


def _steps(shots, value, default: float) -> str:
    """Ступенчатое выражение по времени: значение своё для каждого плана."""
    vals = [value(s) for s in shots]
    expr = f"{vals[-1]:.3f}"
    for s, v in list(zip(shots, vals))[-2::-1]:
        expr = f"if(lt(t,{s.end - 0.004:.4f}),{v:.3f},{expr})"
    return expr


def _crop_steps(cfg: Config, shots, w: int, h: int, src_label: str, out_label: str) -> str:
    """Окно w×h по плану режиссёра: у каждого плана своё место и крупность."""
    k = lambda s: h / s.height  # noqa: E731 — во сколько раз увеличить
    # Ширину задаём чётной и считаем положение от неё же: иначе соседние планы плывут на пиксель
    scale = _steps(shots, k, 1.0)
    x = _steps(shots, lambda s: max(0.0, s.cx * k(s) - w / 2), 0.0)
    y = _steps(shots, lambda s: max(0.0, s.cy * k(s) - h / 2), 0.0)
    return (f"{src_label}fps={cfg.fps},scale=w='trunc(iw*({scale})/2)*2+2':h='trunc(ih*({scale})/2)*2+2':eval=frame:flags=bicubic,"
            f"crop={w}:{h}:x='{x}':y='{y}',setsar=1{out_label}")


def _people_graph(cfg: Config, shots, src_label: str = "[0:v]", out_label: str = "[base]") -> str:
    """Кадр по плану режиссёра: у каждого плана своё место и крупность (director.py)."""
    return _crop_steps(cfg, shots, cfg.width, cfg.height, src_label, out_label)


def _duo_graph(cfg: Config, duo) -> str:
    """Оба собеседника: левый сверху, правый снизу, тонкая полоса между ними; одного — на весь кадр."""
    w, h = cfg.width, cfg.height
    half = (h // 2) // 2 * 2
    parts = 3 if duo.spans else 2
    g = (f"[0:v]split={parts}[da][db]{'[ds]' if duo.spans else ''};"
         f"{_crop_steps(cfg, duo.top, w, half, '[da]', '[dt]')};"
         f"{_crop_steps(cfg, duo.bottom, w, h - half, '[db]', '[dd]')};"
         f"[dt][dd]vstack=inputs=2,drawbox=x=0:y={half - 3}:w={w}:h=6:color=black@0.85:t=fill"
         f"{'[duo]' if duo.spans else '[base]'}")
    if duo.spans:
        enable = "+".join(f"between(t,{a:.3f},{b:.3f})" for a, b in duo.spans)
        g += f";{_crop_steps(cfg, duo.single, w, h, '[ds]', '[sg]')};[duo][sg]overlay=0:0:enable='{enable}'[base]"
    return g


def _cover_graph(
    cfg: Config,
    src_w: int,
    src_h: int,
    cam: FaceCam | None,
    pulse: str | None,
    src_label: str = "[0:v]",
    out_label: str = "[base]",
) -> str:
    w, h, fps = cfg.width, cfg.height, cfg.fps
    amount = 0.08
    cover_ar = w / h
    ch = src_h
    cw = int(round(src_h * cover_ar))
    if cw > src_w:
        cw = src_w
        ch = min(src_h, max(2, int(round(src_w / cover_ar))))
    if cam is not None:
        fcx = cam.face[0] + cam.face[2] / 2.0
        cx = max(0, min(src_w - cw, int(round(fcx - cw / 2.0))))
    else:
        cx = (src_w - cw) // 2
    cy = (src_h - ch) // 2
    if pulse:
        sw = f"trunc({w}*(1+{amount}*({pulse}))/2)*2"
        sh = f"trunc({h}*(1+{amount}*({pulse}))/2)*2"
        scale_part = f"scale=w='{sw}':h='{sh}':eval=frame:flags=bicubic,crop={w}:{h}"
    else:
        scale_part = f"scale={w}:{h}:flags=lanczos"
    return f"{src_label}fps={fps},crop={cw}:{ch}:{cx}:{cy},{scale_part},setsar=1{out_label}"


def _switch_graph(
    cfg: Config,
    src_w: int,
    src_h: int,
    cam: FaceCam,
    pulse: str | None,
    cam_timeline: list[tuple[float, float, bool]],
) -> str:
    on_intervals = [(s, e) for s, e, on in cam_timeline if on and e > s]
    if not on_intervals:
        return _cover_graph(cfg, src_w, src_h, None, pulse)
    enable = "+".join(f"between(t,{s:.3f},{e:.3f})" for s, e in on_intervals)
    full_chain = _cover_graph(
        cfg, src_w, src_h, None, pulse, src_label="[full_in]", out_label="[full]"
    )
    split_chain = _split_graph(
        cfg,
        src_w,
        src_h,
        cam,
        pulse,
        cam_label="[cam]",
        game_label="[game]",
        out_label="[split]",
        split_input=False,
    )
    return (
        f"[0:v]split=3[full_in][cam][game];"
        f"{full_chain};{split_chain};"
        f"[full][split]overlay=0:0:enable='{enable}':eof_action=pass[base]"
    )


def _video_graph(
    cfg: Config,
    src_w: int,
    src_h: int,
    pulse: str | None,
    cam: FaceCam | None = None,
    mode: LayoutMode | None = None,
    cam_timeline: list[tuple[float, float, bool]] | None = None,
    shots=None,
    duo=None,
) -> str:
    w, h, fps = cfg.width, cfg.height, cfg.fps
    if duo is not None:
        return _duo_graph(cfg, duo)
    if shots:
        return _people_graph(cfg, shots)
    amount = 0.08  # насколько сильный «удар» зума
    mode = mode or _resolve_mode(cfg, cam, cam_timeline)

    if mode == "switch" and cam is not None and cam_timeline:
        return _switch_graph(cfg, src_w, src_h, cam, pulse, cam_timeline)
    if mode in ("split", "switch") and cam is not None:
        return _split_graph(cfg, src_w, src_h, cam, pulse)
    if mode == "full":
        return _cover_graph(cfg, src_w, src_h, None, pulse)
    if mode == "cover":
        return _cover_graph(cfg, src_w, src_h, cam, pulse)

    # pad_blur: игровое видео крупно по центру, фон — размытая копия.
    fg_h = _fg_height(cfg, src_w, src_h)
    top = (h - fg_h) // 2
    scaled_w = w * cfg.zoom
    if pulse:
        sw = f"trunc({scaled_w:.1f}*(1+{amount}*({pulse}))/2)*2"
        fg = (
            f"[fg]fps={fps},scale=w='{sw}':h=-2:eval=frame:flags=bicubic,"
            f"crop={w}:{fg_h},setsar=1[fgs]"
        )
    else:
        sw = int(round(scaled_w / 2) * 2)
        fg = f"[fg]fps={fps},scale={sw}:-2:flags=bicubic,crop={w}:{fg_h},setsar=1[fgs]"
    return (
        f"[0:v]split=2[bg][fg];"
        f"[bg]fps={fps},scale={w // 4}:{h // 4}:force_original_aspect_ratio=increase,"
        f"crop={w // 4}:{h // 4},gblur=sigma=10,scale={w}:{h},"
        f"eq=brightness=-0.18:saturation=0.5[bgb];"
        f"{fg};[bgb][fgs]overlay=0:{top}[base]"
    )


def _ensure_fonts(cfg: Config, cwd: Path) -> None:
    """Копирует шрифты из assets/fonts в cwd/fonts, чтобы libass нашла их по имени."""
    src = cfg.root / "assets" / "fonts"
    dst = cwd / "fonts"
    if not src.is_dir():
        warn(f"папка шрифтов не найдена: {src}")
        return
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.suffix.lower() == ".ttf" and not (dst / f.name).exists():
            shutil.copy2(f, dst / f.name)


def _frame_filter(cfg: Config, src_w: int, src_h: int) -> str:
    """Тонкая рамка цвета акцента вокруг игрового окна (только pad_blur)."""
    fg_h = _fg_height(cfg, src_w, src_h)
    top = (cfg.height - fg_h) // 2
    color = ffmpeg_color(cfg.style_accent)
    return (
        f"drawbox=x=0:y={top}:w={cfg.width}:h={fg_h}:"
        f"color={color}:t={cfg.style_frame_px}"
    )


def _progress_filter(cfg: Config, duration: float) -> str:
    """Полоса прогресса внизу кадра: тёмная подложка + растущая полоса акцента."""
    w, h, px = cfg.width, cfg.height, cfg.style_progress_px
    y = h - px
    accent = ffmpeg_color(cfg.style_accent)
    dark = ffmpeg_color(cfg.style_dark)
    return (
        f";[vid]drawbox=x=0:y={y}:w={w}:h={px}:color={dark}@0.6:t=fill[vidb];"
        f"color=c={accent}:s={w}x{px}:r={cfg.fps}:d={duration:.3f}[bar];"
        f"[vidb][bar]overlay=x='-w+w*t/{duration:.3f}':y={y}[v]"
    )


def _duck(
    gain: float, start: float, end: float, attack: float = 0.15, release: float = 0.35
) -> str:
    """Плавное приглушение (до gain) на участке [start, end] по времени t."""
    ramp = (
        f"clip(min((t-{start - attack:.3f})/{attack:.3f},"
        f"({end + release:.3f}-t)/{release:.3f}),0,1)"
    )
    return f"volume='1-{1 - gain:.3f}*{ramp}':eval=frame"


def _audio_graph(
    cfg: Config,
    duration: float,
    voice_idx: int | None,
    music_idx: int | None,
    voice_delay: float,
    voice_dur: float,
    measured: dict | None = None,
    music_gain_db: float | None = None,
) -> str:
    fmt = "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo"
    v_start, v_end = voice_delay, voice_delay + voice_dur
    parts: list[str] = []

    stream_chain = f"[0:a]{fmt},apad,atrim=0:{duration:.3f}"
    if voice_idx is not None and voice_dur > 0:
        # Под озвучку хука стрим приглушаем, а не режем: после хука звук остаётся.
        stream_chain += "," + _duck(0.30, v_start, v_end)
    if music_idx is not None:
        # Копия звука стрима управляет приглушением музыки: говорят — музыка тише.
        parts.append(stream_chain + ",asplit=2[st][stsc]")
    else:
        parts.append(stream_chain + "[st]")
    mix = ["[st]"]

    if voice_idx is not None:
        delay_ms = int(max(0.0, voice_delay) * 1000)
        parts.append(
            f"[{voice_idx}:a]{fmt},volume=1.15,adelay={delay_ms}|{delay_ms},"
            f"apad,atrim=0:{duration:.3f}[vo]"
        )
        mix.append("[vo]")

    if music_idx is not None:
        fade_out = max(0.0, duration - 1.2)
        gain = (
            f"{music_gain_db:.1f}dB"
            if music_gain_db is not None
            else f"{cfg.music_volume:.3f}"
        )
        chain = (
            f"[{music_idx}:a]{fmt},atrim=0:{duration:.3f},asetpts=N/SR/TB,"
            f"volume={gain},afade=t=in:st=0:d=0.8,"
            f"afade=t=out:st={fade_out:.3f}:d=1.2"
        )
        if voice_idx is not None and voice_dur > 0:
            chain += "," + _duck(0.35, v_start, v_end)
        parts.append(chain + "[mus0]")
        parts.append(
            "[mus0][stsc]sidechaincompress=threshold=0.02:ratio=4:attack=30:"
            "release=600:makeup=1[mus]"
        )
        mix.append("[mus]")

    if len(mix) > 1:
        parts.append(
            "".join(mix) + f"amix=inputs={len(mix)}:duration=first:"
            f"normalize=0:dropout_transition=0[mix]"
        )
        label = "[mix]"
    else:
        label = "[st]"

    target = max(-40.0, min(-8.0, cfg.loudness_lufs + cfg.volume_db))
    loud = f"loudnorm=I={target:.1f}:TP=-1.5:LRA=11"
    if measured:
        loud += (
            f":measured_I={measured['input_i']}:measured_TP={measured['input_tp']}"
            f":measured_LRA={measured['input_lra']}"
            f":measured_thresh={measured['input_thresh']}"
            f":offset={measured['target_offset']}:linear=true"
        )
    fade_out = max(0.0, duration - 0.12)
    parts.append(
        f"{label}{loud},aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,alimiter=limit=0.95,"
        f"afade=t=out:st={fade_out:.3f}:d=0.12[a]"
    )
    return ";".join(parts)


_LUFS_CACHE: dict[str, float] = {}


def _integrated_lufs(
    path: Path, start: float = 0.0, length: float | None = None
) -> float | None:
    """Интегральная громкость (LUFS) файла или его участка."""
    key = f"{path}|{start:.2f}|{length}"
    if key in _LUFS_CACHE:
        return _LUFS_CACHE[key]
    cmd = [ffmpeg(), "-hide_banner", "-nostats", "-nostdin"]
    if start > 0.01:
        cmd += ["-ss", f"{start:.3f}"]
    if length:
        cmd += ["-t", f"{length:.3f}"]
    cmd += ["-i", str(path), "-vn", "-af", "ebur128=framelog=verbose", "-f", "null", "-"]
    proc = run(cmd, check=False, timeout=180)
    value = None
    # Итог — после последнего «Integrated loudness»; раньше по тексту идут мгновенные значения
    found = re.findall(r"Integrated loudness:\s*I:\s*(-?\d+(?:\.\d+)?) LUFS", proc.stderr or "")
    if found:
        value = float(found[-1])
    if value is not None and not -70 < value < -0.5:
        value = None  # тишина или измерить не вышло
    _LUFS_CACHE[key] = value
    return value


def music_gain(
    cfg: Config, video: Path, music: Path, trim_start: float, duration: float
) -> float | None:
    """На сколько дБ изменить трек, чтобы он был на cfg.music_level_db тише стрима."""
    music_i = _integrated_lufs(music, 0.0, 90.0)
    stream_i = _integrated_lufs(video, trim_start, duration)
    if music_i is None:
        return None
    if stream_i is None:
        stream_i = cfg.loudness_lufs
    gain = (stream_i + cfg.music_level_db) - music_i
    gain = max(-45.0, min(0.0, gain))
    log(f"музыка: трек {music_i:.1f} LUFS, стрим {stream_i:.1f} LUFS → {gain:+.1f} дБ")
    return gain


def _cut_graph(cfg: Config, pieces: list[tuple[float, float]], speed: float) -> tuple[str, str]:
    """Цепочки, которые вырезают пустоту: [0:v]→[vc] и [0:a]→[ac]. Резы по границам кадров, звук по сэмплам."""
    fps = cfg.fps
    keep = "+".join(f"gte(t,{a - 0.004:.4f})*lt(t,{b - 0.004:.4f})" for a, b in pieces)
    video = f"[0:v]fps={fps}:start_time=0,select='{keep}',setpts=round(N/({fps}*{speed:.4f})/TB),fps={fps}[vc]"
    n = len(pieces)
    base = "aresample=48000:async=1:first_pts=0,aformat=sample_fmts=fltp:channel_layouts=stereo"
    parts = [f"[0:a]{base}" + (f",asplit={n}" if n > 1 else "") + "".join(f"[x{i}]" for i in range(n))]
    for i, (a, b) in enumerate(pieces):
        fade = f",afade=t=in:st=0:d=0.012,afade=t=out:st={max(0.0, b - a - 0.012):.4f}:d=0.012" if n > 1 else ""
        parts.append(f"[x{i}]atrim={a:.4f}:{b:.4f},asetpts=PTS-STARTPTS{fade}[y{i}]")
    tempo = f",atempo={speed:.4f}" if abs(speed - 1) > 0.005 else ""
    parts.append("".join(f"[y{i}]" for i in range(n)) + f"concat=n={n}:v=0:a=1{tempo}[ac]")
    return video, ";".join(parts)


_NVENC: bool | None = None
# Скачивать можно сразу несколько клипов (упирается в сеть), а кодировать — не больше двух разом
_RENDER_SLOTS = threading.Semaphore(2)


def nvenc() -> bool:
    """Умеет ли машина кодировать видео видеокартой (проверяем делом, один раз)."""
    global _NVENC
    if _NVENC is None:
        try:
            proc = run([ffmpeg(), "-v", "error", "-f", "lavfi", "-i", "color=s=256x256:d=0.2", "-c:v", "h264_nvenc",
                        "-f", "null", "-"], check=False, timeout=30)
            _NVENC = proc.returncode == 0
        except Exception:  # noqa: BLE001
            _NVENC = False
        log(f"кодирование видеокартой: {'да' if _NVENC else 'нет'}")
    return _NVENC


def _video_codec(cfg: Config, duration: float, gpu: bool) -> list[str]:
    # Потолок битрейта: готовый клип сразу влезает в 45 МБ Telegram, второй раз пережимать не нужно
    cap = int(max(1200, min(6500, 44 * 8 * 1024 / max(1.0, duration) * 0.92 - 200)))
    limit = ["-maxrate", f"{cap}k", "-bufsize", f"{cap}k"]
    if gpu:
        return ["-c:v", "h264_nvenc", "-preset", "p5", "-tune", "hq", "-rc", "vbr", "-cq", str(cfg.crf + 2), "-b:v", "0",
                *limit, "-spatial-aq", "1", "-temporal-aq", "1"]
    return ["-c:v", "libx264", "-preset", cfg.preset, "-crf", str(cfg.crf), "-level", "4.2", *limit]


def _measure_loudness(
    cfg: Config, inputs: list[str], graph: str, cwd: Path, duration: float
) -> dict | None:
    """Первый проход loudnorm: узнаём реальную громкость микса."""
    target = max(-40.0, min(-8.0, cfg.loudness_lufs + cfg.volume_db))
    marker = f"loudnorm=I={target:.1f}:TP=-1.5:LRA=11"
    measure_graph = graph.replace(marker, marker + ":print_format=json", 1)
    cmd = [
        ffmpeg(),
        "-v",
        "info",
        "-nostdin",
        *inputs,
        "-filter_complex",
        measure_graph,
        "-map",
        "[a]",
        "-t",
        f"{duration:.3f}",
        "-f",
        "null",
        "-",
    ]
    proc = run(cmd, cwd=cwd, timeout=int(duration * 6 + 120), check=False)
    text = proc.stderr or ""
    start, end = text.rfind("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start : end + 1])
        result = {
            k: data[k]
            for k in (
                "input_i",
                "input_tp",
                "input_lra",
                "input_thresh",
                "target_offset",
            )
        }
    except (ValueError, KeyError):
        return None
    # На полной тишине loudnorm отдаёт -inf — второй проход с ним падает.
    if any("inf" in str(v) for v in result.values()):
        return None
    return result


def _encode(
    cfg: Config, inputs: list[str], graph: str, out: Path, duration: float, cwd: Path
) -> None:
    global _NVENC
    tmp = out.with_name(out.stem + ".part.mp4")
    # На сервере (preset fast) кодирует видеокарта, процессор занят фильтрами
    gpu = cfg.preset != "medium" and nvenc()
    cmd = lambda on_gpu: [  # noqa: E731
        ffmpeg(),
        "-v",
        "error",
        "-nostdin",
        "-y",
        *inputs,
        "-filter_complex",
        graph,
        "-map",
        "[v]",
        "-map",
        "[a]",
        "-t",
        f"{duration:.3f}",
        *_video_codec(cfg, duration, on_gpu),
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(cfg.fps),
        "-profile:v",
        "high",
        "-g",
        str(cfg.fps * 2),
        "-bf",
        "2",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    try:
        run(cmd(gpu), cwd=cwd, timeout=int(duration * 4 + 90) if gpu else int(duration * 15 + 240))
    except (RuntimeError, subprocess.TimeoutExpired):
        if not gpu:
            raise
        _NVENC = False  # кончились сеансы кодировщика видеокарты — дальше процессором
        warn("видеокарта не кодирует — перехожу на процессор")
        run(cmd(False), cwd=cwd, timeout=int(duration * 15 + 240))
    tmp.replace(out)


def _prep_audio(cfg: Config, graph: str, pieces, speed: float, mute) -> str:
    """Звук клипа до сведения: вырезанные паузы, скорость, заглушённые слова, громкость."""
    head, label = "", "[0:a]"
    if pieces:
        head, label = _cut_graph(cfg, pieces, speed)[1] + ";", "[ac]"
    chain = []
    if mute:
        when = "+".join(f"between(t,{a:.3f},{b:.3f})" for a, b in mute)
        chain.append(f"volume=0:enable='{when}'")
    if chain:
        head += f"{label}{','.join(chain)}[ap];"
        label = "[ap]"
    return head + graph.replace("[0:a]", label)


def render(
    cfg: Config,
    *,
    video: Path,
    duration: float,
    ass: Path,
    voice: Path | None,
    music: Path | None,
    peaks: list[float],
    out: Path,
    src_w: int = 1920,
    src_h: int = 1080,
    trim_start: float = 0.0,
    voice_delay: float = 0.25,
    cam: FaceCam | None = None,
    cam_timeline: list[tuple[float, float, bool]] | None = None,
    pieces: list[tuple[float, float]] | None = None,
    speed: float = 1.0,
    mute: list[tuple[float, float]] | None = None,
    shots=None,
    duo=None,
) -> Path:
    """Собирает вертикальный клип. Время 0 выхода = trim_start исходника."""
    out.parent.mkdir(parents=True, exist_ok=True)
    cwd = video.parent
    _ensure_fonts(cfg, cwd)
    voice_dur = media_duration(voice) if voice else 0.0

    def build_inputs(
        with_voice: bool, with_music: bool
    ) -> tuple[list[str], int | None, int | None]:
        inputs = (["-ss", f"{trim_start:.3f}"] if trim_start > 0.01 else []) + [
            "-i",
            video.name,
        ]
        index = 1
        v_idx = m_idx = None
        if with_voice and voice:
            inputs += ["-i", voice.name]
            v_idx, index = index, index + 1
        if with_music and music:
            inputs += ["-stream_loop", "-1", "-i", str(music)]
            m_idx = index
        return inputs, v_idx, m_idx

    # Каждая следующая попытка проще предыдущей: без зума, потом без музыки.
    attempts = [("full", True, True, True)]
    if cfg.punch_zoom and peaks:
        attempts.append(("no_zoom", False, True, True))
    if music:
        attempts.append(("no_music", False, True, False))
    if voice:
        attempts.append(("plain", False, False, False))

    mode = _resolve_mode(cfg, cam, cam_timeline)
    errors: list[str] = []
    for name, zoom_on, with_voice, with_music in attempts:
        inputs, v_idx, m_idx = build_inputs(with_voice, with_music)
        pulse = _pulse_expr(cfg, peaks) if zoom_on else None
        graph = _video_graph(
            cfg, src_w, src_h, pulse, cam=cam, mode=mode, cam_timeline=cam_timeline, shots=shots, duo=duo
        )
        if pieces:
            cut_v, cut_a = _cut_graph(cfg, pieces, speed)
            # Кадры уже ровные: второй fps в ветках раскладки на ffmpeg 4.4 зависает намертво (проверено 30.11)
            graph = cut_v + ";" + graph.replace("[0:v]", "[vc]").replace(f"]fps={cfg.fps},", "]")
        post = "[base]"
        if cfg.style_frame and mode == "pad_blur":
            graph += f";[base]{_frame_filter(cfg, src_w, src_h)}[framed]"
            post = "[framed]"
        graph += (
            f";{post}{'hflip,' if cfg.mirror else ''}"
            f"eq=contrast={1.06 * cfg.contrast:.3f}:saturation={1.12 * cfg.saturation:.3f}:gamma=1.02"
            f":brightness={cfg.brightness:.3f},"
            f"unsharp=5:5:0.5:3:3:0.0,ass={ass.name}:fontsdir=fonts[vid]"
        )
        graph += (
            _progress_filter(cfg, duration)
            if cfg.style_progress_bar
            else ";[vid]copy[v]"
        )
        vd = voice_dur if v_idx is not None else 0.0
        mg = (
            music_gain(cfg, video, music, trim_start, duration)
            if m_idx is not None and music
            else None
        )
        audio = _audio_graph(
            cfg, duration, v_idx, m_idx, voice_delay, vd, music_gain_db=mg
        )
        measured = _measure_loudness(cfg, inputs, _prep_audio(cfg, audio, pieces, speed, mute), cwd, duration)
        if measured:
            audio = _audio_graph(
                cfg, duration, v_idx, m_idx, voice_delay, vd, measured, music_gain_db=mg
            )
        audio = _prep_audio(cfg, audio, pieces, speed, mute)
        log(f"рендер ({name}): {out.name}")
        try:
            with _RENDER_SLOTS:
                _encode(cfg, inputs, graph + ";" + audio, out, duration, cwd)
            log(f"готово: {out} ({media_duration(out):.1f} c)")
            return out
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            errors.append(f"{name}: {exc}")
            warn(f"рендер '{name}' не удался, пробую упрощённый вариант")

    raise RuntimeError("рендер не удался:\n" + "\n".join(errors[-2:]))
