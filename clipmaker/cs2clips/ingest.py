from __future__ import annotations

import datetime as dt
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from .config import Config
from .util import ROOT, ffmpeg, log, run, slug

try:
    import yt_dlp
except ImportError:  # pragma: no cover
    yt_dlp = None


def _ensure_js_runtime() -> None:
    """deno нужен yt-dlp для решения n-challenge, иначе YouTube отдаёт только сториборды."""
    deno_dir = ROOT / "tools" / "deno"
    exe = deno_dir / ("deno.exe" if os.name == "nt" else "deno")
    if exe.exists():
        current = os.environ.get("PATH", "")
        if str(deno_dir) not in current.split(os.pathsep):
            os.environ["PATH"] = str(deno_dir) + os.pathsep + current


_ensure_js_runtime()


@dataclass
class StreamInfo:
    video_id: str
    title: str
    channel: str
    duration: float
    start_ts: float
    url: str
    platform: str = "other"
    uploader: str = ""
    channel_name: str = ""
    # Самые пересматриваемые места YouTube: (начало, конец, 0..1). Есть у видео с просмотрами.
    heatmap: list[tuple[float, float, float]] = field(default_factory=list)

    @property
    def end_ts(self) -> float:
        return self.start_ts + self.duration

    @property
    def start_text(self) -> str:
        return dt.datetime.fromtimestamp(self.start_ts).strftime("%Y-%m-%d %H:%M")

    @property
    def slug(self) -> str:
        return f"{self.channel}_{self.video_id}_{slug(self.title, 40)}"


class _SilentLogger:
    """yt-dlp печатает свои ошибки в stderr даже при quiet — глушим, у нас свои сообщения."""

    def debug(self, msg: str) -> None:
        pass

    def info(self, msg: str) -> None:
        pass

    def warning(self, msg: str) -> None:
        pass

    def error(self, msg: str) -> None:
        pass


def _ydl_opts(**extra) -> dict:
    opts = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "nocheckcertificate": True,
        "logger": _SilentLogger(),
        "retries": 2,
        "extractor_retries": 1,
        "socket_timeout": 20,
    }
    proxy = os.environ.get("CS2CLIPS_PROXY")
    if proxy:
        opts["proxy"] = proxy
    browser = os.environ.get("CS2CLIPS_COOKIES_BROWSER")
    if browser:
        opts["cookiesfrombrowser"] = (browser, None, None, None)
    cookies = os.environ.get("CS2CLIPS_COOKIES")
    if cookies and Path(cookies).exists():
        opts["cookiefile"] = cookies
    if _FALLBACK.get("no_cookies"):
        opts.pop("cookiefile", None)
        opts.pop("cookiesfrombrowser", None)
    if _FALLBACK.get("clients"):
        opts["extractor_args"] = {"youtube": {"player_client": list(_FALLBACK["clients"])}}
    opts.update(extra)
    return opts


# Запасные способы, если YouTube отдал машине только сториборды («Requested format is not available»):
# выбранный способ запоминается и используется дальше для звука и отрезков этого же запуска.
_FALLBACK: dict = {}
_FALLBACKS = ({"no_cookies": True}, {"clients": ("tv", "web_safari", "mweb")},
              {"no_cookies": True, "clients": ("tv", "web_safari", "mweb")})


def _require_ytdlp() -> None:
    if yt_dlp is None:
        raise RuntimeError("yt-dlp не установлен: pip install -r requirements.txt")


def _entry_timestamp(entry: dict) -> float | None:
    ts = entry.get("timestamp") or entry.get("release_timestamp")
    if ts:
        try:
            return float(ts)
        except (TypeError, ValueError):
            pass
    upload = entry.get("upload_date")
    if upload and len(str(upload)) == 8:
        try:
            return dt.datetime.strptime(str(upload), "%Y%m%d").timestamp()
        except ValueError:
            return None
    return None


def _channel_label(info: dict) -> str:
    """Короткое имя канала для файлов и подписи: uploader_id (@handle на YouTube,
    логин без @ на Twitch), иначе название без пробелов."""
    handle = str(info.get("uploader_id") or "").lstrip("@")
    if handle:
        return handle
    name = str(info.get("channel") or info.get("uploader") or "stream")
    return "".join(ch for ch in name if ch.isalnum() or ch in "_-") or "stream"


def _platform(info: dict) -> str:
    """Платформа по extractor_key: youtube / twitch / other."""
    key = str(info.get("extractor_key") or "").lower()
    if key.startswith("youtube"):
        return "youtube"
    if key.startswith("twitch"):
        return "twitch"
    return "other"


def video_to_stream(url: str) -> StreamInfo:
    """Полные метаданные одного видео/записи стрима → StreamInfo (YouTube и Twitch VOD)."""
    _require_ytdlp()
    info = None
    for attempt in (None, *_FALLBACKS):
        if attempt is not None:
            _FALLBACK.clear()
            _FALLBACK.update(attempt)
            log(f"YouTube не отдал форматы, пробую иначе: {attempt}")
        try:
            with yt_dlp.YoutubeDL(_ydl_opts(skip_download=True)) as ydl:
                info = ydl.extract_info(url, download=False)
            break
        except Exception as exc:  # noqa: BLE001
            if "format is not available" not in str(exc) or attempt is _FALLBACKS[-1]:
                raise
    if info.get("_type") == "playlist":
        entries = [e for e in (info.get("entries") or []) if e]
        if not entries:
            raise RuntimeError("по ссылке нет видео")
        info = entries[0]
    live = info.get("live_status")
    if live in ("is_live", "is_upcoming"):
        raise RuntimeError("эфир ещё идёт, дождитесь записи")
    duration = float(info.get("duration") or 0)
    if duration <= 0:
        raise RuntimeError("не удалось определить длительность")
    if duration < 45:
        raise RuntimeError("слишком короткое видео для нарезки")
    platform = _platform(info)
    start_ts = _entry_timestamp(info) or time.time()
    return StreamInfo(
        video_id=info["id"],
        title=info.get("title") or info["id"],
        channel=_channel_label(info),
        duration=duration,
        start_ts=start_ts,
        url=info.get("webpage_url") or url,
        platform=platform,
        uploader=str(info.get("uploader") or ""),
        channel_name=str(info.get("channel") or ""),
        heatmap=[
            (float(h["start_time"]), float(h["end_time"]), float(h["value"]))
            for h in info.get("heatmap") or []
            if h.get("value") is not None
        ],
    )


def timecode_url(url: str, platform: str, seconds: float) -> str:
    """Ссылка на конкретный момент: YouTube 'url&t=123s' (или '?t='), Twitch 'url?t=0h2m3s'."""
    seconds = max(0, int(seconds))
    if platform == "twitch":
        h, rem = divmod(seconds, 3600)
        m, s = divmod(rem, 60)
        return f"{url}?t={h}h{m}m{s}s"
    sep = "&" if "?" in url else "?"
    return f"{url}{sep}t={seconds}s"


def ping(cfg: Config) -> tuple[bool, str]:
    """Быстрая проверка доступа к YouTube через текущие прокси/cookies."""
    _require_ytdlp()
    try:
        with yt_dlp.YoutubeDL(
            _ydl_opts(extract_flat=True, skip_download=True, playlistend=1)
        ) as ydl:
            info = ydl.extract_info("ytsearch1:test", download=False)
        entries = info.get("entries") or []
        if entries:
            return True, str(entries[0].get("title") or "")[:60]
        return False, "поиск вернул пустой результат"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {str(exc)[:160]}"


def ping_twitch() -> tuple[bool, str]:
    """Проверка доступа к Twitch: метаданные VOD без скачивания."""
    _require_ytdlp()
    try:
        with yt_dlp.YoutubeDL(_ydl_opts(skip_download=True)) as ydl:
            info = ydl.extract_info(
                "https://www.twitch.tv/videos/2936179890", download=False
            )
        if info and info.get("id"):
            return True, str(info.get("title") or info.get("id"))[:60]
        return False, "метаданные не получены"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {str(exc)[:160]}"


# --------------------------------------------------------------------------
# Скачивание
# --------------------------------------------------------------------------


def _range_tag(val: float) -> str:
    return str(int(val)) if val == int(val) else f"{val:.1f}"


def download_audio(
    url: str,
    dest_dir: Path,
    start: float | None = None,
    end: float | None = None,
) -> Path:
    _require_ytdlp()
    dest_dir.mkdir(parents=True, exist_ok=True)
    is_ranged = start is not None or end is not None
    if is_ranged:
        r_start = max(0.0, float(start or 0.0))
        r_end = max(r_start + 1.0, float(end)) if end is not None else None
        stem = f"audio_{_range_tag(r_start)}_{_range_tag(r_end) if r_end is not None else 'end'}"
        min_size = 10_000
    else:
        r_start, r_end = 0.0, None
        stem = "audio"
        min_size = 1 << 20

    # Аудио уже скачано прошлым (прерванным) запуском — не качаем заново.
    for existing in sorted(dest_dir.glob(f"{stem}.*")):
        if (
            existing.suffix.lower() in (".opus", ".m4a", ".mp3", ".ogg", ".webm", ".mp4")
            and existing.stat().st_size > min_size
        ):
            log(f"аудио уже скачано: {existing.name}")
            return existing

    if is_ranged:
        # Целиком звук качается быстрее, чем отрезок: отрезок тянет ffmpeg, и YouTube его притормаживает
        full = download_audio(url, dest_dir)
        out = dest_dir / f"{stem}{full.suffix}"
        cmd = [ffmpeg(), "-v", "error", "-nostdin", "-y", "-ss", f"{r_start:.3f}"]
        if r_end is not None:
            cmd += ["-t", f"{r_end - r_start:.3f}"]
        run([*cmd, "-i", str(full), "-vn", "-c", "copy", str(out)], timeout=600)
        return out

    outtmpl = str(dest_dir / f"{stem}.%(ext)s")
    opts = _ydl_opts(
        # 96–128 кбит/с хватает и распознаванию, и поиску громких мест; пережимать (минута на часовом видео) незачем
        format="bestaudio[abr<=140]/bestaudio/worst[acodec!=none]/best",
        outtmpl=outtmpl,
        skip_download=False,
        concurrent_fragment_downloads=8,
        http_chunk_size=10 << 20,
        # Записи Twitch теперь в fMP4-HLS: встроенный загрузчик падает «Initialization fragment found after
        # media fragments», ffmpeg качает их нормально. YouTube отдаёт звук по https, его это не касается.
        external_downloader={"m3u8": "ffmpeg"},
        ffmpeg_location=ffmpeg(),
    )
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])
    for candidate in sorted(dest_dir.glob(f"{stem}.*")):
        if candidate.suffix.lower() in (
            ".opus",
            ".m4a",
            ".webm",
            ".mp3",
            ".wav",
            ".ogg",
            ".mp4",
        ):
            return candidate
    raise RuntimeError(f"аудио для {url} не скачалось")


def download_section(
    url: str,
    start: float,
    end: float,
    dest_dir: Path,
    max_height: int = 1080,
    video_only: bool = False,
) -> Path:
    """Качает только нужный фрагмент видео (до max_height, по умолчанию 1080p)."""
    _require_ytdlp()
    dest_dir.mkdir(parents=True, exist_ok=True)
    base = dest_dir / "segment"
    for stale in dest_dir.glob("segment.*"):
        try:
            stale.unlink()
        except OSError:
            pass

    start = max(0.0, start)
    end = max(start + 1.0, end)
    h = int(max_height)
    if "twitch.tv" in url:
        return _hls_section(url, start, end, base, h, video_only)
    if video_only:
        fmt = f"bv*[height<={h}][ext=mp4]/bv*[height<={h}]/b[height<={h}]/b"
    else:
        fmt = (
            f"bv*[height<={h}][ext=mp4]+ba[ext=m4a]/"
            f"bv*[height<={h}]+ba/b[height<={h}]/b"
        )
    from yt_dlp.utils import download_range_func

    opts = _ydl_opts(
        format=fmt,
        outtmpl=str(base) + ".%(ext)s",
        download_ranges=download_range_func(None, [(start, end)]),
        force_keyframes_at_cuts=True,
        merge_output_format="mp4",
        concurrent_fragment_downloads=4,
        # Участок всё равно перекодируется ради точного реза: делаем это быстро и сразу в 30 к/с
        external_downloader_args={
            "ffmpeg_o": ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-r", "30",
                         "-c:a", "aac", "-b:a", "192k"]
        },
    )
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])
    for candidate in dest_dir.glob("segment.*"):
        if candidate.suffix.lower() in (".mp4", ".mkv", ".webm"):
            return candidate
    raise RuntimeError(f"фрагмент {start:.0f}-{end:.0f} не скачался")


def _hls_section(url: str, start: float, end: float, base: Path, h: int, video_only: bool) -> Path:
    """Отрезок записи Twitch: сами качаем только нужные куски HLS и режем уже скачанный файл.

    Записи Twitch теперь в fMP4-HLS: встроенный загрузчик yt-dlp на них падает, а ffmpeg 4.4 (стоит на машинах)
    при перемотке по такому плейлисту отдаёт пустой файл. Локальный файл он режет нормально.
    """
    import concurrent.futures
    from urllib.parse import urljoin

    import requests

    with yt_dlp.YoutubeDL(_ydl_opts(skip_download=True)) as ydl:
        info = ydl.extract_info(url, download=False)
    fmts = [f for f in info.get("formats") or []
            if f.get("protocol", "").startswith("m3u8") and f.get("vcodec") not in (None, "none")]
    if not fmts:
        raise RuntimeError("у записи нет видеопотока")
    fit = [f for f in fmts if (f.get("height") or 0) <= h] or fmts
    fmt = max(fit, key=lambda f: ((f.get("height") or 0), f.get("tbr") or 0))
    session = requests.Session()
    proxy = os.environ.get("CS2CLIPS_PROXY")
    if proxy:
        session.proxies = {"http": proxy, "https": proxy}
    playlist_url = fmt["url"]
    text = session.get(playlist_url, timeout=30).text

    # Разбор плейлиста: (время начала, длительность, адрес куска, адрес init-куска)
    pieces: list[tuple[float, float, str, str | None]] = []
    t, dur, init = 0.0, None, None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("#EXT-X-MAP:"):
            m = line.split('URI="', 1)
            init = urljoin(playlist_url, m[1].split('"', 1)[0]) if len(m) > 1 else None
        elif line.startswith("#EXTINF:"):
            dur = float(line[8:].split(",", 1)[0] or 0)
        elif line and not line.startswith("#") and dur is not None:
            pieces.append((t, dur, urljoin(playlist_url, line), init))
            t, dur = t + dur, None
    need = [p for p in pieces if p[0] + p[1] > start - 0.5 and p[0] < end + 0.5]
    if not need:
        raise RuntimeError(f"фрагмент {start:.0f}-{end:.0f} вне записи (длина {t:.0f} c)")

    def get(u: str) -> bytes:
        for attempt in range(3):
            try:
                r = session.get(u, timeout=60)
                r.raise_for_status()
                return r.content
            except Exception:  # noqa: BLE001
                if attempt == 2:
                    raise
                time.sleep(1 + attempt)
        return b""

    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        datas = list(pool.map(get, [p[2] for p in need]))
        inits = {u: get(u) for u in {p[3] for p in need if p[3]}}
    raw = base.with_name("segment_raw.mp4" if need[0][3] else "segment_raw.ts")
    with open(raw, "wb") as out:
        last_init = None
        for p, data in zip(need, datas):
            if p[3] and p[3] != last_init:  # init-кусок перед первым куском и при его смене
                out.write(inits[p[3]])
                last_init = p[3]
            out.write(data)

    out_path = base.with_suffix(".mp4")
    cmd = [ffmpeg(), "-v", "error", "-nostdin", "-y", "-i", str(raw), "-ss", f"{start - need[0][0]:.3f}",
           "-t", f"{end - start:.3f}", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-r", "30"]
    cmd += ["-an"] if video_only else ["-c:a", "aac", "-b:a", "192k"]
    run([*cmd, "-movflags", "+faststart", str(out_path)], timeout=900)
    try:
        raw.unlink()
    except OSError:
        pass
    return out_path
