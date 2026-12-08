from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from .util import ROOT, die, parse_color


@dataclass
class Config:
    raw: dict
    root: Path = ROOT

    # --- clips ---
    count_per_stream: int = 5
    min_source_minutes: int = 3
    target_len: float = 90.0
    min_len: float = 30.0
    max_len: float = 150.0
    prefer_min: float = 60.0
    prefer_max: float = 120.0
    framing: str = "auto"
    no_cam_layout: str = "full"
    split_ratio: float = 0.5
    zoom: float = 1.25
    quality: int = 1080
    subs_enabled: bool = True
    hook_enabled: bool = True
    hook_color: str = ""  # цвет текста плашки; пусто — акцент + белый
    hook_box: bool = True  # тёмная подложка под плашкой
    range_start: float | None = None
    range_end: float | None = None

    # --- правки клиента (spec.py) ---
    subs_scale: float = 1.0
    subs_pos: str = "auto"
    subs_words: int = 0  # 0 — по раскладке
    pace: str = "normal"
    speed: float = 1.0
    brightness: float = 0.0
    contrast: float = 1.0
    saturation: float = 1.0
    volume_db: float = 0.0
    mirror: bool = False
    censor: bool = False
    watermark_text: str = ""
    cta_text: str = ""
    focus: str = ""
    avoid: str = ""
    moments: tuple = ()  # моменты клиента: ({"at": сек} | {"quote": "фраза"}, ...)

    # --- detect ---
    window: float = 60.0
    hop: float = 4.0
    min_gap: float = 120.0
    audio_weight: float = 1.0
    chat_weight: float = 0.9
    heat_weight: float = 1.3
    candidates: int = 14
    min_speech: float = 0.25
    min_words_per_sec: float = 0.45

    # --- transcribe ---
    whisper_model: str = "medium"
    whisper_device: str = "auto"
    compute_type: str = "int8_float16"
    language: str = "ru"
    window_pad: float = 5.0
    context_before: float = 75.0
    context_after: float = 105.0
    transcribe_prompt: str = ""

    # --- llm ---
    llm_enabled: bool = True
    llm_base_url: str = "http://127.0.0.1:11434"
    llm_model: str = "qwen2.5:3b-instruct"
    llm_timeout: int = 180
    llm_ctx: int = 3072
    llm_speech_chars: int = 900

    # --- tts ---
    tts_enabled: bool = False
    tts_voice: str = "ru_RU-dmitri-medium"
    tts_rate: float = 1.05
    tts_expressiveness: float = 0.75
    tts_fx: str = "radio"

    # --- music ---
    music_enabled: bool = True
    music_dir: Path = ROOT / "assets" / "music"
    music_volume: float = 0.16
    music_level_db: float = -26.0

    # --- render ---
    width: int = 1080
    height: int = 1920
    fps: int = 30
    crf: int = 20
    preset: str = "medium"
    punch_zoom: bool = True
    loudness_lufs: float = -14.0
    hook_seconds: float = 3.2
    font: str = "Arial"
    subtitle_size: int = 68
    hook_size: int = 96
    watermark: bool = False

    # --- style ---
    style_font_text: str = "Montserrat Black"
    style_font_title: str = "Russo One"
    style_accent: str = "#FF8A1F"
    style_text: str = "#FFFFFF"
    style_dark: str = "#0B0B0F"
    style_subtitle_upper: bool = True
    style_frame: bool = True
    style_frame_px: int = 6
    style_progress_bar: bool = False
    style_progress_px: int = 10

    # --- subtitles ---
    subtitles_speakers: str = "streamer"

    # --- paths ---
    work: Path = ROOT / "work"
    output: Path = ROOT / "output"
    state: Path = ROOT / "state"
    models: Path = ROOT / "models"

    # --- network ---
    proxy: str | None = None
    cookies_from_browser: str | None = None
    cookies_file: str | None = None


def _section(raw: dict, name: str) -> dict:
    value = raw.get(name) or {}
    if not isinstance(value, dict):
        die(f"секция '{name}' в config.yaml должна быть словарём")
    return value


def load_config(path: Path | None = None) -> Config:
    cfg_path = Path(path) if path else ROOT / "config.yaml"
    if not cfg_path.exists():
        die(f"не найден конфиг: {cfg_path}")
    try:
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        die(f"config.yaml не парсится: {exc}")
    if not isinstance(raw, dict):
        die("config.yaml должен содержать словарь верхнего уровня")

    cfg = Config(raw=raw)
    clips = _section(raw, "clips")
    det = _section(raw, "detect")
    tr = _section(raw, "transcribe")
    llm = _section(raw, "llm")
    tts = _section(raw, "tts")
    mus = _section(raw, "music")
    ren = _section(raw, "render")
    paths = _section(raw, "paths")

    def num(section: dict, key: str, default, target: str, cast=float):
        value = section.get(key, default)
        try:
            return cast(value)
        except (TypeError, ValueError):
            die(f"{target}.{key}: ожидалось число, получено {value!r}")

    def color(section: dict, key: str, default: str, target: str = "style") -> str:
        value = str(section.get(key) or default).strip()
        try:
            parse_color(value)
        except ValueError as exc:
            die(f"{target}.{key}: {exc}")
        return value

    cfg.count_per_stream = num(clips, "count_per_stream", 5, "clips", int)
    cfg.min_source_minutes = num(clips, "min_source_minutes", 3, "clips", int)
    cfg.target_len = num(clips, "target_len", 90, "clips")
    cfg.min_len = num(clips, "min_len", 30, "clips")
    cfg.max_len = num(clips, "max_len", 150, "clips")
    cfg.prefer_min = num(clips, "prefer_min", 60, "clips")
    cfg.prefer_max = num(clips, "prefer_max", 120, "clips")
    cfg.framing = str(clips.get("framing", "auto"))
    if cfg.framing not in ("auto", "split", "full", "pad_blur", "cover", "duo"):
        die("clips.framing: допустимо 'auto', 'split', 'full', 'pad_blur' или 'cover'")
    cfg.no_cam_layout = str(clips.get("no_cam_layout", "full"))
    if cfg.no_cam_layout not in ("full", "blur"):
        die("clips.no_cam_layout: допустимо 'full' или 'blur'")
    cfg.split_ratio = num(clips, "split_ratio", 0.5, "clips")
    if not 0.35 <= cfg.split_ratio <= 0.6:
        die("clips.split_ratio должен быть в диапазоне 0.35..0.6")
    cfg.zoom = num(clips, "zoom", 1.25, "clips")
    cfg.pace = str(clips.get("pace", "normal"))
    if cfg.pace not in ("off", "normal", "tight"):
        die("clips.pace: допустимо off, normal или tight")
    if not 1.0 <= cfg.zoom <= 1.6:
        die("clips.zoom должен быть в диапазоне 1.0..1.6")

    cfg.window = num(det, "window", 60, "detect")
    cfg.hop = num(det, "hop", 4, "detect")
    cfg.min_gap = num(det, "min_gap", 120, "detect")
    cfg.audio_weight = num(det, "audio_weight", 1.0, "detect")
    cfg.chat_weight = num(det, "chat_weight", 0.9, "detect")
    cfg.heat_weight = num(det, "heat_weight", 1.3, "detect")
    cfg.candidates = num(det, "candidates", 14, "detect", int)
    cfg.min_speech = num(det, "min_speech", 0.25, "detect")
    if not 0.0 <= cfg.min_speech <= 0.9:
        die("detect.min_speech должен быть в диапазоне 0..0.9")
    cfg.min_words_per_sec = num(det, "min_words_per_sec", 0.45, "detect")

    cfg.whisper_model = str(tr.get("model", "small"))
    cfg.whisper_device = str(tr.get("device", "auto"))
    cfg.compute_type = str(tr.get("compute_type", "int8"))
    cfg.language = str(tr.get("language", "ru"))
    cfg.window_pad = num(tr, "window_pad", 5, "transcribe")
    if not 0 <= cfg.window_pad <= 30:
        die("transcribe.window_pad должен быть в диапазоне 0..30 секунд")
    cfg.context_before = num(tr, "context_before", 75, "transcribe")
    if not 0 <= cfg.context_before <= 300:
        die("transcribe.context_before должен быть в диапазоне 0..300 секунд")
    cfg.context_after = num(tr, "context_after", 105, "transcribe")
    if not 0 <= cfg.context_after <= 300:
        die("transcribe.context_after должен быть в диапазоне 0..300 секунд")
    cfg.transcribe_prompt = str(tr.get("prompt") or "")

    cfg.llm_enabled = bool(llm.get("enabled", True))
    cfg.llm_base_url = str(llm.get("base_url", "http://127.0.0.1:11434")).rstrip("/")
    cfg.llm_model = str(llm.get("model", "qwen2.5:3b-instruct"))
    cfg.llm_timeout = num(llm, "timeout", 180, "llm", int)
    cfg.llm_ctx = num(llm, "ctx", 3072, "llm", int)
    cfg.llm_speech_chars = num(llm, "speech_chars", 900, "llm", int)

    cfg.tts_enabled = bool(tts.get("enabled", False))
    cfg.tts_voice = str(tts.get("voice", "ru_RU-dmitri-medium"))
    cfg.tts_rate = num(tts, "rate", 1.05, "tts")
    cfg.tts_expressiveness = num(tts, "expressiveness", 0.75, "tts")
    if not 0.1 <= cfg.tts_expressiveness <= 1.2:
        die("tts.expressiveness должен быть в диапазоне 0.1..1.2")
    cfg.tts_fx = str(tts.get("fx", "radio"))
    if cfg.tts_fx not in ("clean", "radio", "deep"):
        die("tts.fx: допустимо clean, radio или deep")

    cfg.music_enabled = bool(mus.get("enabled", True))
    cfg.music_dir = ROOT / str(mus.get("dir", "assets/music"))
    cfg.music_volume = num(mus, "volume", 0.16, "music")
    cfg.music_level_db = num(mus, "level_db", -26, "music")
    if not -45 <= cfg.music_level_db <= -6:
        die(
            "music.level_db должен быть в диапазоне -45..-6 (дБ относительно звука стрима)"
        )

    cfg.width = num(ren, "width", 1080, "render", int)
    cfg.height = num(ren, "height", 1920, "render", int)
    cfg.fps = num(ren, "fps", 30, "render", int)
    cfg.crf = num(ren, "crf", 20, "render", int)
    cfg.preset = str(ren.get("preset", "medium"))
    cfg.punch_zoom = bool(ren.get("punch_zoom", True))
    cfg.loudness_lufs = num(ren, "loudness_lufs", -14, "render")
    cfg.hook_seconds = num(ren, "hook_seconds", 3.2, "render")
    cfg.font = str(ren.get("font", "Arial"))
    cfg.subtitle_size = num(ren, "subtitle_size", 68, "render", int)
    cfg.hook_size = num(ren, "hook_size", 96, "render", int)
    cfg.watermark = bool(ren.get("watermark", False))

    st = _section(raw, "style")
    cfg.style_font_text = str(st.get("font_text") or "").strip() or cfg.font
    cfg.style_font_title = str(st.get("font_title") or "").strip() or "Russo One"
    cfg.style_accent = color(st, "accent", "#FF8A1F")
    cfg.style_text = color(st, "text", "#FFFFFF")
    cfg.style_dark = color(st, "dark", "#0B0B0F")
    cfg.style_subtitle_upper = bool(st.get("subtitle_upper", True))
    cfg.style_frame = bool(st.get("frame", True))
    cfg.style_frame_px = num(st, "frame_px", 6, "style", int)
    if not 1 <= cfg.style_frame_px <= 40:
        die("style.frame_px должен быть в диапазоне 1..40")
    cfg.style_progress_bar = bool(st.get("progress_bar", False))
    cfg.style_progress_px = num(st, "progress_px", 10, "style", int)
    if not 1 <= cfg.style_progress_px <= 60:
        die("style.progress_px должен быть в диапазоне 1..60")

    subs = _section(raw, "subtitles")
    cfg.subtitles_speakers = str(subs.get("speakers", "streamer")).strip().lower()
    if cfg.subtitles_speakers not in ("streamer", "all"):
        die("subtitles.speakers: допустимо 'streamer' или 'all'")

    cfg.work = ROOT / str(paths.get("work", "work"))
    cfg.output = ROOT / str(paths.get("output", "output"))
    cfg.state = ROOT / str(paths.get("state", "state"))
    cfg.models = ROOT / str(paths.get("models", "models"))

    net = _section(raw, "network")
    proxy = str(net.get("proxy") or "").strip()
    cfg.proxy = proxy or None
    browser = str(net.get("cookies_from_browser") or "").strip()
    cfg.cookies_from_browser = browser or None
    cookies_file = str(net.get("cookies_file") or "").strip()
    if cookies_file and not Path(cookies_file).is_absolute():
        cookies_file = str(ROOT / cookies_file)
    cfg.cookies_file = cookies_file or None
    if cfg.min_len < 8 or cfg.max_len > 180 or cfg.min_len >= cfg.max_len:
        die("clips: нужно 8 <= min_len < max_len <= 180")
    if cfg.prefer_min < cfg.min_len or cfg.prefer_max > cfg.max_len or cfg.prefer_min > cfg.prefer_max:
        die("clips: нужно min_len <= prefer_min <= prefer_max <= max_len")
    if cfg.width % 2 or cfg.height % 2:
        die("render: width/height должны быть чётными")
    return cfg
