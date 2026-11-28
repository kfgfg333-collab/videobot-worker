"""Локальный веб-интерфейс: нарезка по ссылке, журнал и готовые клипы.

Запуск: .\\run.ps1 ui  (откроется http://127.0.0.1:8765)
Сервер слушает только 127.0.0.1 — снаружи компьютера он недоступен.
"""

from __future__ import annotations

import json
import mimetypes
import os
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from .config import Config
from .ingest import timecode_url
from .state import State
from .util import ROOT, parse_timecode, read_json, write_json

STATIC = Path(__file__).resolve().parent / "web"

ALLOWED_HOSTS = frozenset(
    {
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "youtu.be",
        "twitch.tv",
        "www.twitch.tv",
    }
)


# --------------------------------------------------------------------------
# Фоновая задача (один процесс нарезки за раз)
# --------------------------------------------------------------------------


class Job:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.lines: deque[tuple[int, str]] = deque(maxlen=4000)
        self.seq = 0
        self.title = ""
        self.started = 0.0
        self.finished = 0.0
        self.exit_code: int | None = None

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _push(self, text: str) -> None:
        with self.lock:
            self.seq += 1
            self.lines.append((self.seq, text))

    def start(self, args: list[str], title: str) -> bool:
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        deno = ROOT / "tools" / "deno"
        if deno.exists():
            env["PATH"] = str(deno) + os.pathsep + env.get("PATH", "")
        cmd = [sys.executable, "-m", "cs2clips", *args]
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                return False
            self.title = title
            self.started = time.time()
            self.finished = 0.0
            self.exit_code = None
            self.seq += 1
            self.lines.append((self.seq, f"▶ {title}"))
            self.seq += 1
            self.lines.append((self.seq, "$ cs2clips " + " ".join(args)))
            self.proc = subprocess.Popen(
                cmd,
                cwd=str(ROOT),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=flags,
            )
        threading.Thread(target=self._pump, daemon=True).start()
        return True

    def _pump(self) -> None:
        proc = self.proc
        assert proc is not None and proc.stdout is not None
        for line in proc.stdout:
            self._push(line.rstrip("\n"))
        code = proc.wait()
        self.exit_code = code
        self.finished = time.time()
        minutes = (self.finished - self.started) / 60
        self._push(f"■ завершено (код {code}, {minutes:.1f} мин)")

    def stop(self) -> bool:
        proc = self.proc
        if proc is None or proc.poll() is not None:
            return False
        if os.name == "nt":
            # Останавливаем и дочерние ffmpeg/yt-dlp.
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True
            )
        else:
            proc.terminate()
        self._push("■ остановлено пользователем")
        return True

    def since(self, after: int) -> list[dict]:
        with self.lock:
            return [{"n": n, "t": t} for n, t in self.lines if n > after]


JOB = Job()


# --------------------------------------------------------------------------
# Настройки интерфейса и данные
# --------------------------------------------------------------------------


UI_CHOICES = {
    "length": ("auto", "short", "long"),
    "layout": ("auto", "full", "split"),
    "nocam": ("full", "blur"),
    "lang": ("ru", "en", "auto"),
    "quality": ("1080", "720"),
    "subs_speakers": ("streamer", "all"),
}


def _clamp_clips(value, default: int = 5) -> int:
    try:
        n = int(value)
    except (TypeError, ValueError):
        n = default
    return max(1, min(15, n))


def _default_ui(cfg: Config) -> dict:
    return {
        "clips": _clamp_clips(cfg.count_per_stream, 5),
        "length": "auto",
        "layout": cfg.framing if cfg.framing in UI_CHOICES["layout"] else "auto",
        "nocam": cfg.no_cam_layout if cfg.no_cam_layout in UI_CHOICES["nocam"] else "full",
        "lang": cfg.language if cfg.language in UI_CHOICES["lang"] else "ru",
        "from": "",
        "to": "",
        "quality": "1080",
        "subs_speakers": (
            cfg.subtitles_speakers
            if cfg.subtitles_speakers in UI_CHOICES["subs_speakers"]
            else "streamer"
        ),
        "subs": True,
        "hook": True,
        "music": True,
    }


def _validate_ui(data: dict, base: dict) -> dict:
    ui = dict(base)
    if "clips" in data and data["clips"] is not None:
        try:
            n = int(data["clips"])
        except (TypeError, ValueError) as exc:
            raise ValueError("количество клипов должно быть числом от 1 до 15") from exc
        if not 1 <= n <= 15:
            raise ValueError("количество клипов должно быть от 1 до 15")
        ui["clips"] = n

    for key, allowed in UI_CHOICES.items():
        if key in data and data[key] is not None:
            val = str(data[key]).strip()
            if val not in allowed:
                raise ValueError(
                    f"недопустимое значение '{key}': {val!r} (нужно {', '.join(allowed)})"
                )
            ui[key] = val

    for key, label in (("from", "с"), ("to", "по")):
        if key in data:
            val = str(data[key] or "").strip()
            if val:
                try:
                    parse_timecode(val)
                except ValueError as exc:
                    raise ValueError(
                        f"неверное время '{label}': {val!r} (нужно чч:мм:сс, мм:сс или сек)"
                    ) from exc
            ui[key] = val

    if ui["from"] and ui["to"]:
        if parse_timecode(ui["from"]) >= parse_timecode(ui["to"]):
            raise ValueError("время 'с' должно быть меньше времени 'по'")

    for key in ("subs", "hook", "music"):
        if key in data and data[key] is not None:
            if not isinstance(data[key], bool):
                raise ValueError(f"флаг '{key}' должен быть логическим (true/false)")
            ui[key] = data[key]

    return ui


def load_ui(cfg: Config) -> dict:
    base = _default_ui(cfg)
    raw = read_json(cfg.state / "ui.json", {})
    if not isinstance(raw, dict):
        return base
    try:
        return _validate_ui(raw, base)
    except ValueError:
        return {
            **base,
            "clips": _clamp_clips(raw.get("clips", base["clips"]), base["clips"]),
        }


def save_ui(cfg: Config, ui: dict) -> None:
    write_json(cfg.state / "ui.json", _validate_ui(ui, _default_ui(cfg)))


def _platform_from_url(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    if host == "twitch.tv" or host.endswith(".twitch.tv"):
        return "twitch"
    if host in ("youtube.com", "youtu.be") or host.endswith(".youtube.com"):
        return "youtube"
    return "other"


def _clips(cfg: Config, limit: int = 300) -> list[dict]:
    items = []
    if not cfg.output.exists():
        return items
    for mp4 in cfg.output.rglob("*.mp4"):
        if mp4.name.endswith(".part.mp4"):
            continue
        meta = read_json(mp4.with_suffix(".json"), {}) or {}
        rel = mp4.relative_to(cfg.output).as_posix()
        stat = mp4.stat()
        txt = mp4.with_suffix(".txt")
        source_url = meta.get("source_url", "")
        platform = meta.get("platform") or _platform_from_url(source_url)
        start = meta.get("start")
        link = (
            meta.get("link")
            or meta.get("timecode_url")
            or (
                timecode_url(source_url, platform, float(start))
                if source_url and start is not None
                else source_url
            )
        )
        items.append(
            {
                "path": rel,
                "date": rel.split("/")[0],
                "mtime": stat.st_mtime,
                "size": stat.st_size,
                "title": meta.get("title") or mp4.stem,
                "hook": meta.get("hook", ""),
                "description": meta.get("description", ""),
                "channel": meta.get("channel", ""),
                "platform": platform,
                "kind": meta.get("kind", ""),
                "mood": meta.get("mood", ""),
                "score": meta.get("score"),
                "reason": meta.get("reason", ""),
                "timecode": meta.get("timecode", ""),
                "source_url": source_url,
                "link": link,
                "start": start,
                "end": meta.get("end"),
                "transcript": meta.get("transcript", ""),
                "music": meta.get("music"),
                "tags": meta.get("tags", []),
                "upload_text": txt.read_text(encoding="utf-8") if txt.exists() else "",
            }
        )
    items.sort(key=lambda x: x["mtime"], reverse=True)
    return items[:limit]


def _health(cfg: Config) -> dict:
    from . import llm
    from .music import library

    try:
        ollama = llm.available(cfg)
    except Exception:
        ollama = False
    cookies = bool(cfg.cookies_file and Path(cfg.cookies_file).exists())
    return {
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "ollama": ollama,
        "cookies": cookies,
        "music": len(library(cfg)),
        "proxy": cfg.proxy or "",
        "whisper": cfg.whisper_model,
        "llm_model": cfg.llm_model,
    }


def _status(cfg: Config) -> dict:
    stats = {"videos": 0, "clips": 0, "minutes": 0}
    try:
        st = State(cfg.state / "state.db")
        stats = st.stats()
        st.close()
    except Exception:
        pass
    return {
        "job": {
            "running": JOB.running,
            "title": JOB.title,
            "started": JOB.started,
            "finished": JOB.finished,
            "exit_code": JOB.exit_code,
            "seq": JOB.seq,
        },
        "stats": stats,
        "ui": load_ui(cfg),
    }


# --------------------------------------------------------------------------
# Действия
# --------------------------------------------------------------------------


def _apply_network_env(cfg: Config) -> None:
    if cfg.proxy:
        os.environ["CS2CLIPS_PROXY"] = cfg.proxy
    if cfg.cookies_file:
        os.environ["CS2CLIPS_COOKIES"] = cfg.cookies_file
    if cfg.cookies_from_browser:
        os.environ["CS2CLIPS_COOKIES_BROWSER"] = cfg.cookies_from_browser


def _valid_url(url: str) -> bool:
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return False
    if parsed.scheme.lower() not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    return host in ALLOWED_HOSTS


def _run_args(cfg: Config, url: str, ui: dict) -> list[str]:
    args: list[str] = []
    cfg_path = cfg.raw.get("_path")
    if cfg_path:
        args.extend(["--config", str(cfg_path)])
    args.extend(
        [
            "run",
            url,
            "--clips",
            str(ui["clips"]),
            "--length",
            str(ui["length"]),
            "--layout",
            str(ui["layout"]),
            "--nocam",
            str(ui["nocam"]),
            "--lang",
            str(ui["lang"]),
            "--quality",
            str(ui["quality"]),
            "--subs-speakers",
            str(ui.get("subs_speakers", "streamer")),
            "--force",
        ]
    )
    if ui.get("from"):
        args.extend(["--from", str(ui["from"])])
    if ui.get("to"):
        args.extend(["--to", str(ui["to"])])
    if not ui.get("subs", True):
        args.append("--no-subs")
    if not ui.get("hook", True):
        args.append("--no-hook")
    if not ui.get("music", True):
        args.append("--no-music")
    return args


def _delete_clip(cfg: Config, rel: str) -> None:
    target = _safe_output(cfg, rel)
    if target is None or target.suffix != ".mp4":
        raise ValueError("неверный путь")
    for ext in (".mp4", ".json", ".txt"):
        try:
            target.with_suffix(ext).unlink()
        except FileNotFoundError:
            pass


def _safe_output(cfg: Config, rel: str) -> Path | None:
    base = cfg.output.resolve()
    target = (base / unquote(rel)).resolve()
    try:
        target.relative_to(base)
    except ValueError:
        return None
    return target


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------


def make_handler(cfg: Config):
    class Handler(BaseHTTPRequestHandler):
        server_version = "cs2clips"

        def log_message(self, fmt, *args):  # без шума в консоли
            pass

        # --- helpers ---
        def _json(self, data, status: int = 200) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> dict:
            length = int(self.headers.get("Content-Length") or 0)
            if not length:
                return {}
            try:
                data = json.loads(self.rfile.read(length).decode("utf-8"))
                return data if isinstance(data, dict) else {}
            except ValueError:
                return {}

        def _same_origin(self) -> bool:
            # Защита от запросов с чужих сайтов к локальному серверу.
            origin = self.headers.get("Origin") or ""
            host = self.headers.get("Host") or ""
            return not origin or origin.endswith("//" + host)

        def _file(self, path: Path, ctype: str | None = None) -> None:
            if not path.exists() or not path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            size = path.stat().st_size
            ctype = (
                ctype
                or mimetypes.guess_type(path.name)[0]
                or "application/octet-stream"
            )
            rng = self.headers.get("Range")
            start, end = 0, size - 1
            status = 200
            if rng and rng.startswith("bytes="):
                a, _, b = rng[6:].partition("-")
                try:
                    if a:
                        start = int(a)
                        end = int(b) if b else size - 1
                    else:
                        start = max(0, size - int(b))
                except ValueError:
                    start, end = 0, size - 1
                end = min(end, size - 1)
                if start > end:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                status = 206
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with path.open("rb") as fh:
                fh.seek(start)
                left = end - start + 1
                try:
                    while left > 0:
                        chunk = fh.read(min(1 << 20, left))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        left -= len(chunk)
                except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
                    pass

        # --- GET ---
        def do_GET(self):
            url = urlparse(self.path)
            q = parse_qs(url.query)
            path = url.path
            if path in ("/", "/index.html"):
                return self._file(STATIC / "index.html", "text/html; charset=utf-8")
            if path == "/api/status":
                return self._json(_status(cfg))
            if path == "/api/clips":
                return self._json(_clips(cfg))
            if path == "/api/health":
                return self._json(_health(cfg))
            if path == "/api/log":
                after = int((q.get("after") or ["0"])[0] or 0)
                return self._json({"lines": JOB.since(after), "running": JOB.running})
            if path.startswith("/media/"):
                target = _safe_output(cfg, path[len("/media/") :])
                if target is None:
                    return self.send_error(HTTPStatus.FORBIDDEN)
                return self._file(target)
            self.send_error(HTTPStatus.NOT_FOUND)

        # --- POST ---
        def do_POST(self):
            if not self._same_origin():
                return self._json({"error": "запрос с чужого сайта отклонён"}, 403)
            path = urlparse(self.path).path
            data = self._body()
            try:
                if path == "/api/run":
                    url = str(data.get("url") or "").strip()
                    if not _valid_url(url):
                        return self._json(
                            {"error": "Нужна ссылка на YouTube или запись стрима Twitch"},
                            400,
                        )
                    ui = _validate_ui(data, load_ui(cfg))
                    save_ui(cfg, ui)
                    title = f"Нарезка {url}"
                    ok = JOB.start(_run_args(cfg, url, ui), title)
                    return self._json(
                        {"ok": ok, "error": None if ok else "уже идёт обработка"}
                    )
                if path == "/api/stop":
                    return self._json({"ok": JOB.stop()})
                if path == "/api/settings":
                    ui = _validate_ui(data, load_ui(cfg))
                    save_ui(cfg, ui)
                    return self._json(ui)
                if path == "/api/clips/delete":
                    _delete_clip(cfg, str(data.get("path", "")))
                    return self._json({"ok": True})
                if path == "/api/clips/open":
                    target = _safe_output(cfg, str(data.get("path", "")))
                    if target is None or not target.exists():
                        return self._json({"error": "файл не найден"}, 404)
                    if os.name == "nt":
                        subprocess.Popen(["explorer", "/select,", str(target)])
                    return self._json({"ok": True})
            except Exception as exc:
                return self._json({"error": f"{type(exc).__name__}: {exc}"}, 400)
            self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


class _ExclusiveServer(ThreadingHTTPServer):
    """HTTP-сервер, который не может занять уже занятый порт.

    По умолчанию HTTPServer ставит SO_REUSEADDR, а на Windows это позволяет второму
    процессу молча «сесть» на тот же порт — получаются два сервера на одном адресе.
    """

    allow_reuse_address = False
    daemon_threads = True

    def server_bind(self) -> None:
        import socket

        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):  # только Windows
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def _make_server(cfg: Config, preferred: int) -> ThreadingHTTPServer:
    """Сервер на 127.0.0.1. Если preferred занят — берём любой свободный порт."""
    try:
        return _ExclusiveServer(("127.0.0.1", preferred), make_handler(cfg))
    except OSError:
        # Порт занят другой программой — «выдай любой свободный» (порт 0).
        return _ExclusiveServer(("127.0.0.1", 0), make_handler(cfg))


def start_server(cfg: Config, port: int = 8765) -> tuple[ThreadingHTTPServer, str]:
    """Поднимает HTTP-сервер в фоновом потоке.

    Возвращает (server, url). Остановка — server.shutdown() и server.server_close().
    Используется и командой ui (браузер), и командой app (окно pywebview).
    """
    cfg.raw.setdefault("_path", str(ROOT / "config.yaml"))
    _apply_network_env(cfg)
    server = _make_server(cfg, port)
    actual_port = int(server.server_address[1])
    threading.Thread(target=server.serve_forever, name="http", daemon=True).start()
    return server, f"http://127.0.0.1:{actual_port}/"


def serve(
    cfg: Config, port: int = 8765, open_browser: bool = True, on_start=None
) -> int:
    server, url = start_server(cfg, port)
    if on_start is not None:
        on_start(int(server.server_address[1]))
    print(f"Интерфейс: {url}  (Ctrl+C — остановить)", flush=True)
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        JOB.stop()
        server.shutdown()
        server.server_close()
    return 0
