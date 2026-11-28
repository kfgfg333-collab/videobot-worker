from __future__ import annotations

import random
from pathlib import Path

from .config import Config
from .util import log, warn

AUDIO_EXT = (".mp3", ".wav", ".m4a", ".ogg", ".opus", ".flac")
MOODS = ("tense", "hype", "funny", "epic", "chill")
RELATED: dict[str, tuple[str, ...]] = {
    "hype": ("epic", "tense"),
    "epic": ("hype", "tense"),
    "tense": ("epic", "hype"),
    "funny": ("chill", "hype"),
    "chill": ("funny", "hype"),
}


def library(cfg: Config) -> list[Path]:
    if not cfg.music_enabled:
        return []
    if not cfg.music_dir.exists():
        return []
    return sorted(p for p in cfg.music_dir.rglob("*") if p.suffix.lower() in AUDIO_EXT)


def _mood_of(path: Path) -> str | None:
    stem = path.stem.lower()
    for mood in MOODS:
        if stem.startswith(mood) or f"_{mood}" in stem or f"[{mood}]" in stem:
            return mood
    return None


def pick(cfg: Config, mood: str, exclude: set[str] | None = None) -> Path | None:
    tracks = library(cfg)
    if not tracks:
        if cfg.music_enabled:
            warn(f"папка {cfg.music_dir} пуста — музыка не добавляется "
                 f"(положите бесплатные треки, имена вида hype_*.mp3)")
        return None
    exclude = exclude or set()
    candidates = [p for p in tracks if _mood_of(p) == mood and str(p) not in exclude]
    if not candidates:
        for rel in RELATED.get(mood, ()):
            candidates = [
                p for p in tracks if _mood_of(p) == rel and str(p) not in exclude
            ]
            if candidates:
                break
    if not candidates:
        candidates = [p for p in tracks if _mood_of(p) is None and str(p) not in exclude]
    if not candidates:
        candidates = [p for p in tracks if str(p) not in exclude] or tracks
    choice = random.choice(candidates)
    picked_mood = _mood_of(choice) or "без префикса"
    log(f"музыка: {choice.name} (настроение: {mood}, выбрано: {picked_mood})")
    return choice
