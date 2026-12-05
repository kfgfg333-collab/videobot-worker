from __future__ import annotations

import argparse
from pathlib import Path

from . import llm, spec
from .config import Config, load_config
from .pipeline import process_stream
from .state import State
from .util import ROOT, die, ensure_dirs, log, parse_timecode, warn

LENGTH_PRESETS = {
    "auto": (30.0, 60.0, 120.0, 150.0, 90.0),
    "short": (25.0, 30.0, 60.0, 70.0, 45.0),
    "long": (60.0, 90.0, 170.0, 180.0, 130.0),
}


def _apply_overrides(cfg: Config, args: argparse.Namespace) -> None:
    if getattr(args, "clips", None) is not None:
        cfg.count_per_stream = int(args.clips)
    if getattr(args, "no_llm", False):
        cfg.llm_enabled = False
    if getattr(args, "no_music", False):
        cfg.music_enabled = False
    if getattr(args, "no_subs", False):
        cfg.subs_enabled = False
    if getattr(args, "subs_speakers", None):
        cfg.subtitles_speakers = args.subs_speakers
    if getattr(args, "no_hook", False):
        cfg.hook_enabled = False
    length = getattr(args, "length", None)
    if length:
        mn, pmn, pmx, mx, tgt = LENGTH_PRESETS[length]
        cfg.min_len = mn
        cfg.prefer_min = pmn
        cfg.prefer_max = pmx
        cfg.max_len = mx
        cfg.target_len = tgt
    if getattr(args, "layout", None):
        cfg.framing = args.layout
    if getattr(args, "nocam", None):
        cfg.no_cam_layout = args.nocam
    if getattr(args, "lang", None):
        cfg.language = args.lang
    if getattr(args, "quality", None) is not None:
        cfg.quality = int(args.quality)
    r_from = getattr(args, "range_from", None)
    if r_from is not None and str(r_from).strip():
        try:
            cfg.range_start = parse_timecode(str(r_from))
        except ValueError as exc:
            die(f"--from: {exc}")
    r_to = getattr(args, "range_to", None)
    if r_to is not None and str(r_to).strip():
        try:
            cfg.range_end = parse_timecode(str(r_to))
        except ValueError as exc:
            die(f"--to: {exc}")
    if (
        cfg.range_start is not None
        and cfg.range_end is not None
        and cfg.range_start >= cfg.range_end
    ):
        die("--from должен быть меньше --to")


def cmd_run(cfg: Config, args: argparse.Namespace) -> int:
    ensure_dirs(cfg.work, cfg.output, cfg.state, cfg.models)
    llm.ensure_server(cfg)
    # --fresh: не помним, что резали раньше (на сервере одно видео присылают разные люди)
    state = State(Path(":memory:") if getattr(args, "fresh", False) else cfg.state / "state.db")
    try:
        url = getattr(args, "url", None) or getattr(args, "url_flag", None)
        if not url:
            die("укажите ссылку: python -m cs2clips run <url>")
        from .ingest import video_to_stream

        log(f"обрабатываю по ссылке: {url}")
        style: dict = {}
        wish = (getattr(args, "wish", None) or "").strip()
        if wish:
            llm.ensure_server(cfg)
            style, order, cant, got = spec.parse_wish(cfg, wish)
            spec.apply_wish(cfg, order)
            if "count" in order and order["count"] != cfg.count_per_stream:
                # Клиенту пишем, сколько клипов будет на самом деле, а не сколько он попросил сверх заказа
                order["count"] = cfg.count_per_stream
                got = spec.describe({**order, **style})
            log(f"пожелание: {order} {style}")
            if got:
                print(f"  ~ {got}", flush=True)
            if cant:
                print(f"  ! {cant}", flush=True)
        try:
            streams = [video_to_stream(url)]
        except Exception as exc:
            die(f"не удалось получить видео: {exc}")

        for s in streams:
            # Клиент ошибся с отрезком («до 5:00:00» у часового видео) — режем то, что есть, а не падаем
            if s.duration and cfg.range_end is not None and cfg.range_end > s.duration:
                warn(f"отрезок до {cfg.range_end:.0f} с длиннее видео ({s.duration:.0f} с) — беру до конца")
                cfg.range_end = None
            if s.duration and cfg.range_start is not None and cfg.range_start >= s.duration - 30:
                warn(f"отрезок с {cfg.range_start:.0f} с за концом видео ({s.duration:.0f} с) — беру всё видео")
                cfg.range_start = cfg.range_end = None

        pending = [
            s for s in streams if args.force or not state.is_video_processed(s.video_id)
        ]
        if not pending:
            log("видео уже обработано")
            return 0

        log(f"к обработке: {len(pending)} видео")
        used_music: set[str] = set()
        total = 0
        for stream in pending:
            try:
                made = process_stream(cfg, state, stream, used_music, style=style,
                                      on_clip=lambda p: print(f"  + {p}", flush=True),
                                      on_reserve=lambda p: print(f"  ? {p}", flush=True))
            except Exception as exc:
                warn(
                    f"{stream.channel}: видео не обработано ({type(exc).__name__}: {exc})"
                )
                continue
            total += len(made)

        stats = state.stats()
        print(
            f"\nГотово клипов за запуск: {total}. Всего в базе: {stats['clips']} "
            f"({stats['minutes']} мин) из {stats['videos']} видео."
        )
        return 0 if total else 1
    finally:
        state.close()


def cmd_edit(cfg: Config, args: argparse.Namespace) -> int:
    """Правка готового клипа по просьбе: --recipe файл --request текст [--reserve файлы…]."""
    from .pipeline import edit_recipe, pick_reserve, render_recipe
    from .util import cleanup_dir, read_json

    ensure_dirs(cfg.work, cfg.output, cfg.state, cfg.models)
    recipe = read_json(Path(args.recipe))
    reserves = [r for r in (read_json(Path(x)) for x in args.reserve or []) if r]
    if not recipe:
        die("рецепт клипа не читается")
    work = cfg.work / f"edit_{Path(args.recipe).stem}"
    log("этап: разбираю просьбу")
    if args.another:
        if not reserves:
            print("  * none", flush=True)
            return 0
        new = {**reserves[0], "style": recipe.get("style") or {}}
        print("  - 0", flush=True)
    else:
        llm.ensure_server(cfg)
        new, info = edit_recipe(cfg, recipe, args.request)
        if info["summary"]:
            print(f"  ~ {info['summary']}", flush=True)
        if info["unsupported"]:
            print(f"  ! {info['unsupported']}", flush=True)
        if info["new_moment"]:
            n = pick_reserve(cfg, reserves, info["moment_query"])
            if n < 0:
                print(f"  * {info['moment_query'] or 'none'}", flush=True)
                return 0
            new = {**reserves[n], "style": new["style"]}
            print(f"  - {n}", flush=True)
        elif not info["changed"]:
            print("  * nothing", flush=True)
            return 0
    log("этап: монтирую")
    try:
        path = render_recipe(cfg, new, work)
    finally:
        cleanup_dir(work)
    print(f"  + {path}", flush=True)
    return 0


def cmd_check(cfg: Config, args: argparse.Namespace) -> int:
    problems = 0

    def ok(label: str, good: bool, hint: str = "") -> None:
        nonlocal problems
        print(
            f"  [{'ok' if good else 'FAIL'}] {label}"
            + (f" — {hint}" if hint and not good else "")
        )
        if not good:
            problems += 1

    print("\nПроверка окружения:")

    import shutil

    ok(
        "ffmpeg",
        shutil.which("ffmpeg") is not None,
        "установите ffmpeg и добавьте в PATH",
    )
    ok("ffprobe", shutil.which("ffprobe") is not None, "идёт вместе с ffmpeg")

    try:
        import yt_dlp  # noqa: F401

        ok("yt-dlp", True)
    except ImportError:
        ok("yt-dlp", False, "pip install -r requirements.txt")

    deno_dir = ROOT / "tools" / "deno"
    deno_ok = shutil.which("deno") is not None or (deno_dir / "deno.exe").exists()
    ok(
        "Deno (для yt-dlp)",
        deno_ok,
        "без JS-рантайма YouTube отдаёт только сториборды: положите deno в tools/deno",
    )

    try:
        import faster_whisper  # noqa: F401

        ok("faster-whisper", True)
    except ImportError:
        ok("faster-whisper", False, "pip install -r requirements.txt")

    llm.ensure_server(cfg)
    ok(
        "LLM (Ollama)",
        llm.available(cfg),
        f"установите Ollama и выполните ollama pull {cfg.llm_model}",
    )

    from .music import library as music_library

    tracks = music_library(cfg)
    ok(
        "музыка",
        bool(tracks),
        f"положите бесплатные треки в {cfg.music_dir} (имена hype_*.mp3, tense_*.mp3…)",
    )

    from .ingest import ping, ping_twitch

    reachable, detail = ping(cfg)
    ok(
        "YouTube доступен",
        reachable,
        f"{detail} — проверьте network.proxy и network.cookies_file",
    )

    tw_reachable, tw_detail = ping_twitch()
    ok(
        "Twitch доступен",
        tw_reachable,
        f"{tw_detail} — проверьте network.proxy",
    )

    print()
    return 0 if problems == 0 else 2


def cmd_stats(cfg: Config, args: argparse.Namespace) -> int:
    state = State(cfg.state / "state.db")
    try:
        stats = state.stats()
        print(f"Видео обработано: {stats['videos']}")
        print(f"Клипов: {stats['clips']} ({stats['minutes']} мин)")
    finally:
        state.close()
    return 0


def cmd_clean(cfg: Config, args: argparse.Namespace) -> int:
    import shutil

    if cfg.work.exists():
        shutil.rmtree(cfg.work, ignore_errors=True)
        print(f"Удалено: {cfg.work}")
    cfg.work.mkdir(parents=True, exist_ok=True)
    return 0


def _show_existing(cfg: Config) -> bool:
    """Интерфейс уже открыт (ui или app) — показываем его вместо второй копии.

    Вторая копия означала бы второй сервер и вторую очередь нарезки: две нарезки
    сразу не помещаются в 4 ГБ видеопамяти.
    """
    import webbrowser

    from . import instance

    other = instance.running(cfg.state)
    if not other:
        return False
    url = f"http://127.0.0.1:{int(other.get('port') or 8765)}/"
    if other.get("mode") == "app" and instance.focus_window(int(other["pid"])):
        print(
            f"Приложение уже открыто (PID {other['pid']}) — показал его окно.",
            flush=True,
        )
    else:
        print(
            f"Интерфейс уже запущен (PID {other['pid']}) — открываю {url}", flush=True
        )
        webbrowser.open(url)
    return True


def cmd_ui(cfg: Config, args: argparse.Namespace) -> int:
    from . import instance
    from .web import serve

    cfg.raw["_path"] = str(Path(args.config).resolve())
    ensure_dirs(cfg.work, cfg.output, cfg.state, cfg.models)
    if _show_existing(cfg):
        return 0
    llm.ensure_server(cfg)
    try:
        return serve(
            cfg,
            port=args.port,
            open_browser=not args.no_browser,
            on_start=lambda port: instance.acquire(cfg.state, "ui", port),
        )
    finally:
        instance.release(cfg.state)


# --------------------------------------------------------------------------
# Настольное приложение (pywebview)
# --------------------------------------------------------------------------


def _ensure_ollama(cfg: Config) -> None:
    """Своя Ollama для cs2clips (см. llm.ensure_server). Без неё хуки шаблонные."""
    llm.ensure_server(cfg)


def _open_window(url: str) -> bool:
    """Открывает окно pywebview. False — если движок недоступен."""
    try:
        import webview
    except ImportError:
        print(
            "pywebview не установлен (pip install pywebview) — открою в браузере.",
            flush=True,
        )
        return False

    icon = ROOT / "assets" / "app.ico"
    try:
        webview.create_window(
            "Клипмейкер",
            url,
            width=1400,
            height=900,
            min_size=(900, 600),
            resizable=True,
        )
    except Exception as exc:
        print(f"Не удалось создать окно: {type(exc).__name__}: {exc}", flush=True)
        return False

    try:
        if icon.exists():
            try:
                webview.start(icon=str(icon))
            except TypeError:
                # старые версии pywebview не знают параметр icon
                webview.start()
        else:
            webview.start()
        return True
    except Exception as exc:
        print(f"pywebview не запустился: {type(exc).__name__}: {exc}", flush=True)
        print(
            "Похоже, не установлен Microsoft Edge WebView2 Runtime. "
            "Он входит в Windows 11; если удалён — поставьте с сайта Microsoft.",
            flush=True,
        )
        return False


def cmd_app(cfg: Config, args: argparse.Namespace) -> int:
    """Интерфейс в отдельном окне; при закрытии окна процесс завершается целиком."""
    import os
    import sys
    import time
    import webbrowser

    from . import instance, web

    cfg.raw["_path"] = str(Path(args.config).resolve())
    ensure_dirs(cfg.work, cfg.output, cfg.state, cfg.models)
    if _show_existing(cfg):
        return 0

    _ensure_ollama(cfg)

    server, url = web.start_server(cfg, port=args.port)
    instance.acquire(cfg.state, "app", int(server.server_address[1]))
    print(f"Интерфейс: {url}", flush=True)

    window_ok = False
    try:
        window_ok = _open_window(url)
    except Exception as exc:  # окно не должно ронять программу
        print(f"Окно не открылось: {type(exc).__name__}: {exc}", flush=True)

    try:
        if not window_ok:
            print("Открываю интерфейс в браузере (как команда ui).", flush=True)
            webbrowser.open(url)
            while True:
                time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        web.JOB.stop()
        try:
            server.shutdown()
            server.server_close()
        except Exception:
            pass
        instance.release(cfg.state)

    # pywebview и pythonnet оставляют свои потоки — выходим жёстко,
    # чтобы после закрытия окна в диспетчере задач не висел python.exe.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def main(argv: list[str] | None = None) -> int:
    """Точка входа. Без консоли (pythonw, ярлык) вывод идёт в state/app.log,
    а ошибка старта показывается окном — иначе программа молча закрылась бы."""
    import sys

    windowless = sys.stdout is None or sys.stderr is None
    log_file = None
    if windowless:
        try:
            (ROOT / "state").mkdir(parents=True, exist_ok=True)
            log_file = open(
                ROOT / "state" / "app.log", "a", encoding="utf-8", buffering=1
            )
            import time as _t

            log_file.write(f"\n===== запуск {_t.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
            sys.stdout = sys.stderr = log_file
        except OSError:
            pass
    try:
        return _main(argv)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
        if windowless and code:
            _report_windowless(log_file)
        raise
    except Exception:
        import traceback

        traceback.print_exc()
        if windowless:
            _report_windowless(log_file)
        return 1


def _report_windowless(log_file) -> None:
    from . import instance

    tail = ""
    try:
        if log_file is not None:
            log_file.flush()
            lines = (
                (ROOT / "state" / "app.log").read_text(encoding="utf-8").splitlines()
            )
            tail = "\n".join(lines[-8:])
    except OSError:
        pass
    instance.message_box(
        "Клипмейкер не запустился.\n\n"
        + (tail or "Подробностей нет.")
        + "\n\nПолный журнал: state\\app.log"
    )


def _main(argv: list[str] | None = None) -> int:
    import os
    import sys

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    parser = argparse.ArgumentParser(
        prog="cs2clips",
        description="Автонарезка вертикальных клипов из стримов и видео",
    )
    parser.add_argument(
        "--config", default=str(ROOT / "config.yaml"), help="путь к config.yaml"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--clips", type=int, help="сколько клипов с одного видео")
        p.add_argument("--no-llm", action="store_true", help="без LLM (шаблонные хуки)")
        p.add_argument("--no-music", action="store_true", help="без музыки")

    p_run = sub.add_parser(
        "run", help="нарезать клипы из видео или записи стрима по ссылке"
    )
    common(p_run)
    p_run.add_argument(
        "--length",
        choices=("auto", "short", "long"),
        help="длина клипов: auto (1–2 мин) | short (30–60 с) | long (до 3 мин)",
    )
    p_run.add_argument(
        "--layout",
        choices=("auto", "full", "split"),
        help="раскладка кадра: auto | full | split",
    )
    p_run.add_argument(
        "--nocam",
        choices=("full", "blur"),
        help="раскладка без вебки: full | blur",
    )
    p_run.add_argument(
        "--lang",
        choices=("ru", "en", "auto"),
        help="язык речи: ru | en | auto",
    )
    p_run.add_argument(
        "--from",
        dest="range_from",
        metavar="ВРЕМЯ",
        help="начало отрезка видео (чч:мм:сс, мм:сс или сек)",
    )
    p_run.add_argument(
        "--to",
        dest="range_to",
        metavar="ВРЕМЯ",
        help="конец отрезка видео (чч:мм:сс, мм:сс или сек)",
    )
    p_run.add_argument(
        "--quality",
        type=int,
        choices=(1080, 720),
        help="качество исходника: 1080 | 720",
    )
    p_run.add_argument(
        "--no-subs", action="store_true", help="не рисовать субтитры"
    )
    p_run.add_argument(
        "--subs-speakers",
        choices=("streamer", "all"),
        help="субтитры: только стример (streamer) или все голоса (all)",
    )
    p_run.add_argument(
        "--no-hook", action="store_true", help="не рисовать подводку (хук)"
    )
    p_run.add_argument(
        "--force", action="store_true", help="переобработать уже готовое видео"
    )
    p_run.add_argument(
        "url", nargs="?", help="ссылка на видео YouTube или запись стрима Twitch"
    )
    p_run.add_argument(
        "--url",
        dest="url_flag",
        help="то же, что позиционный аргумент (для совместимости)",
    )
    p_run.add_argument("--wish", help="пожелание клиента к клипам своими словами")
    p_run.add_argument("--fresh", action="store_true", help="не учитывать, что из этого видео уже резали")
    p_run.set_defaults(func=cmd_run)

    p_edit = sub.add_parser("edit", help="переделать готовый клип по просьбе")
    p_edit.add_argument("--recipe", required=True)
    p_edit.add_argument("--request", default="")
    p_edit.add_argument("--reserve", nargs="*")
    p_edit.add_argument("--another", action="store_true", help="просто другой момент")
    p_edit.set_defaults(func=cmd_edit)

    p_check = sub.add_parser(
        "check", help="проверить окружение и доступ к YouTube/Twitch"
    )
    p_check.set_defaults(func=cmd_check)

    p_stats = sub.add_parser("stats", help="статистика")
    p_stats.set_defaults(func=cmd_stats)

    p_clean = sub.add_parser("clean", help="очистить рабочую папку")
    p_clean.set_defaults(func=cmd_clean)

    p_ui = sub.add_parser(
        "ui", help="веб-интерфейс (нарезка по ссылке, журнал, готовые клипы)"
    )
    p_ui.add_argument("--port", type=int, default=8765)
    p_ui.add_argument("--no-browser", action="store_true", help="не открывать браузер")
    p_ui.set_defaults(func=cmd_ui)

    p_app = sub.add_parser("app", help="приложение в отдельном окне (pywebview)")
    p_app.add_argument("--port", type=int, default=8765)
    p_app.set_defaults(func=cmd_app)

    args = parser.parse_args(argv)
    cfg = load_config(Path(args.config))
    _apply_overrides(cfg, args)

    if cfg.proxy:
        for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
            os.environ[key] = cfg.proxy
        os.environ["CS2CLIPS_PROXY"] = cfg.proxy
        log(f"использую прокси {cfg.proxy}")

    if cfg.cookies_from_browser:
        os.environ["CS2CLIPS_COOKIES_BROWSER"] = cfg.cookies_from_browser
        log(f"cookies беру из браузера {cfg.cookies_from_browser}")
    if cfg.cookies_file:
        os.environ["CS2CLIPS_COOKIES"] = cfg.cookies_file
        log(f"cookies из файла {cfg.cookies_file}")

    return args.func(cfg, args)
