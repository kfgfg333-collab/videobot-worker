"""HTTP-сервер заданий на GPU-машине.

POST /task/start  {"step": "...", "payload": {...}}      → {"task_id": "..."}
POST /task/status {"task_id": "..."}                     → {"state", "progress", "billable_seconds", "result"?, "error"?}
POST /task/cancel {"task_id": "..."}                     → {"ok": bool}
GET  /health                                             → {"ok": true, "queue": N}

Задания выполняются строго по одному (одна видеокарта). Файлы результата отдаются в base64 внутри status,
когда state == "done". billable_seconds — время, которое машина реально работала над заданием.

Авторизация: заголовок Authorization: Bearer $WORKER_TOKEN (если WORKER_TOKEN задан).
"""
from __future__ import annotations

import asyncio
import base64
import logging
import os
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aiohttp import ClientSession, ClientTimeout, web

# Секреты машины (ключ ElevenLabs и т.п.) лежат в worker.env рядом — его кладёт деплой по SSH, в git его нет.
_env_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.env")
if os.path.exists(_env_file):
    for _line in open(_env_file, encoding="utf-8"):
        _k, _, _v = _line.strip().partition("=")
        if _k and not _k.startswith("#") and _v:
            os.environ.setdefault(_k.strip(), _v.strip())

if os.environ.get("FAKE_STEPS") == "1":
    from fake_steps import STEPS
else:
    from steps import STEPS

log = logging.getLogger("worker")
TOKEN = os.environ.get("WORKER_TOKEN", "")
KEEP_SEC = 2 * 3600
# Нарезки почти всё время качают видео и монтируют на процессоре — несколько штук помещаются на одной машине.
# Шаги Студии занимают всю видеокарту — идут строго по одному и не вместе с нарезками.
CLIPS_PARALLEL = int(os.environ.get("CLIPS_PARALLEL", "2"))
# Правки готового клипа короткие (минута-две): идут отдельной полосой и не ждут чужую нарезку.
EDITS_PARALLEL = int(os.environ.get("EDITS_PARALLEL", "2"))
CLIP_STEPS = ("clips", "clip_edit")
LIGHT_STEPS = {"noop"}
# Поэтапный запуск (start.sh): часть готова, когда появился файл READY_DIR/<часть>. Папки нет — машина поднята
# целиком (или это тест), ничего не ждём.
READY_DIR = Path(os.environ.get("READY_DIR", "/workspace/ready"))
NEEDS = {"script": "script", "clips": "clips", "clip_edit": "clips", "hero": "studio", "keyframes": "studio", "render": "studio"}


def part_state(step: str) -> str:
    """ready / waiting / failed — готова ли часть машины, нужная шагу."""
    part = NEEDS.get(step)
    if part is None or not READY_DIR.is_dir() or (READY_DIR / part).exists():
        return "ready"
    return "failed" if (READY_DIR / f"{part}.failed").exists() else "waiting"


def broken_parts() -> list[str]:
    return sorted(f.stem for f in READY_DIR.glob("*.failed")) if READY_DIR.is_dir() else []


@dataclass
class Task:
    id: str
    step: str
    payload: dict[str, Any]
    state: str = "queued"  # queued / running / done / failed / cancelled
    progress: str = ""
    result: dict[str, Any] | None = None
    error: str | None = None
    parts: list[dict[str, Any]] = field(default_factory=list)  # готовое по мере готовности: {"file", "path", ...}
    started: float | None = None
    finished: float | None = None
    created: float = field(default_factory=time.time)

    @property
    def billable(self) -> int:
        if self.started is None:
            return 0
        return int(round((self.finished or time.time()) - self.started))


class Server:
    def __init__(self) -> None:
        self.tasks: dict[str, Task] = {}
        self.wake = asyncio.Event()
        self.up_mbs: float | None = None  # скорость отправки боту, МБ/с; None — ещё меряем
        self.up_slots = asyncio.Semaphore(2)

    async def measure_upload(self) -> None:
        """Отдаёт боту 6 МБ: машина с медленным путём до бота не годится, клипы с неё не уедут."""
        url = os.environ.get("UPLOAD_TEST", "")
        if not url:
            self.up_mbs = 99.0
            return
        data, best = os.urandom(6 << 20), 0.0
        for _ in range(2):
            t = time.time()
            try:
                async with ClientSession(timeout=ClientTimeout(total=30)) as s:
                    async with s.put(url, data=data) as r:
                        if r.status == 200:
                            best = max(best, 6.0 / max(0.01, time.time() - t))
            except Exception as e:  # noqa: BLE001
                log.warning("Проверка скорости до бота: %r", e)
            if best >= 1.5:
                break
        self.up_mbs = round(best, 2)
        log.info("Скорость до бота: %.2f МБ/с", best)

    def _auth(self, request: web.Request) -> None:
        if TOKEN and request.headers.get("Authorization") != f"Bearer {TOKEN}":
            raise web.HTTPUnauthorized()

    async def start(self, request: web.Request) -> web.Response:
        self._auth(request)
        body = await request.json()
        step = body.get("step")
        if step not in STEPS:
            return web.json_response({"error": f"unknown step {step}"}, status=400)
        t = Task(id=uuid.uuid4().hex, step=step, payload=body.get("payload") or {})
        self.tasks[t.id] = t
        self.wake.set()
        log.info("Задание %s (%s) в очереди", t.id, step)
        return web.json_response({"task_id": t.id})

    async def status(self, request: web.Request) -> web.Response:
        self._auth(request)
        body = await request.json()
        t = self.tasks.get(body.get("task_id", ""))
        if t is None:
            return web.json_response({"state": "unknown"}, status=404)
        resp: dict[str, Any] = {"state": t.state, "progress": t.progress, "billable_seconds": t.billable,
                                "queue_position": self._position(t)}
        # Бот сообщает, сколько частей у него уже есть; отдаём по одной, чтобы ответ был небольшим
        have = int(body.get("have") or 0)
        if "have" in body and have < len(t.parts):
            part = dict(t.parts[have])
            path = Path(part.pop("path"))
            resp["part"], resp["part_no"] = part, have
            if not part.get("up") or body.get("pull"):
                resp["part_b64"] = await asyncio.to_thread(lambda: base64.b64encode(path.read_bytes()).decode())
            resp["state"] = "running"  # пока не забрали всё, задание не закончено
            return web.json_response(resp)
        if t.state == "done" and t.result is not None:
            result = dict(t.result)
            files = result.pop("files", {})
            resp["result"] = result
            resp["files"] = {name: base64.b64encode(Path(p).read_bytes()).decode() for name, p in files.items()}
        if t.state == "failed":
            resp["error"] = t.error
        return web.json_response(resp)

    def _position(self, t: Task) -> int:
        if t.state != "queued":
            return 0
        return sum(1 for x in self.tasks.values() if x.state == "queued" and x.created < t.created)

    async def cancel(self, request: web.Request) -> web.Response:
        self._auth(request)
        body = await request.json()
        t = self.tasks.get(body.get("task_id", ""))
        if t and t.state == "queued":
            t.state = "cancelled"
            return web.json_response({"ok": True})
        return web.json_response({"ok": False})

    async def bundle(self, request: web.Request) -> web.StreamResponse:
        """Код сервера для новых машин пула (без секретов, логов, результатов и больших моделей Ollama)."""
        self._auth(request)
        here = Path(__file__).resolve().parent
        excludes = ["--exclude=worker/work", "--exclude=worker/worker.env", "--exclude=worker/*.log",
                    "--exclude=worker/clipmaker/state/cookies.txt", "--exclude=worker/clipmaker/output",
                    "--exclude=worker/clipmaker/work", "--exclude=worker/clipmaker/models/ollama", "--exclude=worker/clipmaker/models/whisper",
                    "--exclude=__pycache__", "--exclude=worker/.venv"]
        proc = await asyncio.create_subprocess_exec("tar", "-czf", "-", *excludes, "-C", str(here.parent), here.name,
                                                    stdout=asyncio.subprocess.PIPE)
        resp = web.StreamResponse(headers={"Content-Type": "application/gzip"})
        await resp.prepare(request)
        assert proc.stdout
        while chunk := await proc.stdout.read(1 << 20):
            await resp.write(chunk)
        await proc.wait()
        await resp.write_eof()
        return resp

    async def health(self, request: web.Request) -> web.Response:
        queued = [t for t in self.tasks.values() if t.state == "queued"]
        running = [t for t in self.tasks.values() if t.state == "running"]
        return web.json_response({"ok": True, "queue": len(queued), "running": len(running),
                                  "running_clips": sum(1 for t in running if t.step in CLIP_STEPS),
                                  "running_studio": sum(1 for t in running if t.step not in (*CLIP_STEPS, *LIGHT_STEPS)),
                                  "clips_parallel": CLIPS_PARALLEL, "broken": broken_parts(), "up_mbs": self.up_mbs})

    def _can_start(self, t: Task, running: list[Task]) -> bool:
        if t.step in LIGHT_STEPS:
            return True
        clips = sum(1 for r in running if r.step == "clips")
        edits = sum(1 for r in running if r.step == "clip_edit")
        heavy = sum(1 for r in running if r.step not in (*CLIP_STEPS, *LIGHT_STEPS))
        if t.step == "clip_edit":
            return heavy == 0 and edits < EDITS_PARALLEL
        if t.step == "clips":
            return heavy == 0 and clips < CLIPS_PARALLEL
        return heavy == 0 and clips == 0 and edits == 0

    async def consumer(self) -> None:
        """Планировщик: запускает всё, что можно запустить, в порядке очереди."""
        while True:
            running = [t for t in self.tasks.values() if t.state == "running"]
            waiting = sorted((t for t in self.tasks.values() if t.state == "queued"), key=lambda t: t.created)
            blocked = False  # ждущий шаг Студии: нарезки после него не обгоняют его
            for t in waiting:
                state = part_state(t.step)
                if state == "failed":
                    t.state, t.error, t.finished = "failed", "Машина не смогла подготовить модели", time.time()
                    continue
                if state == "waiting":  # ещё качаются модели: ждём бесплатно и никого не задерживаем
                    t.progress = "сервер докачивает модели"
                    continue
                if blocked and t.step in CLIP_STEPS:
                    continue
                if self._can_start(t, running):
                    t.state, t.started = "running", time.time()
                    running.append(t)
                    asyncio.create_task(self._run(t))
                elif t.step not in (*CLIP_STEPS, *LIGHT_STEPS):
                    blocked = True
            self.wake.clear()
            try:
                await asyncio.wait_for(self.wake.wait(), timeout=2)
            except asyncio.TimeoutError:
                pass

    async def _run(self, t: Task) -> None:
        def progress(msg: str) -> None:
            t.progress = msg
            log.info("[%s] %s", t.id[:8], msg)

        # Клип сначала отправляем боту сами (к машине за NAT снаружи бывает 20 КБ/с, а наружу — мегабайты),
        # и только потом показываем в ответе. Не ушёл — бот заберёт его сам.
        local: list[dict[str, Any]] = []
        sending: list[asyncio.Task] = []

        def part(item: dict[str, Any]) -> None:
            local.append(item)
            sending.append(asyncio.create_task(self._send_part(t, item)))

        progress.part, progress.parts = part, local

        try:
            t.result = await STEPS[t.step](t.payload, progress)
            if sending:
                await asyncio.gather(*sending)
            t.state = "done"
        except Exception as e:  # noqa: BLE001
            log.exception("Задание %s упало", t.id)
            t.state, t.error = "failed", f"{type(e).__name__}: {e}\n{traceback.format_exc()[-3000:]}"
        finally:
            t.finished = time.time()
            log.info("Задание %s: %s за %s с", t.id, t.state, t.billable)
            self._gc()
            self.wake.set()

    async def _send_part(self, t: Task, item: dict[str, Any]) -> None:
        url = str(t.payload.get("upload") or "")
        if url:
            name = f"{uuid.uuid4().hex}.mp4"
            path = Path(item["path"])
            for attempt in range(3):
                try:
                    async with ClientSession(timeout=ClientTimeout(total=300)) as s:
                        with path.open("rb") as f:
                            async with self.up_slots, s.put(f"{url}/{name}", data=f, headers={"Content-Length": str(path.stat().st_size)}) as r:
                                if r.status == 200:
                                    item["up"] = name
                                    break
                                log.warning("Отправка клипа: HTTP %s", r.status)
                except Exception as e:  # noqa: BLE001
                    log.warning("Отправка клипа, попытка %s: %r", attempt + 1, e)
                await asyncio.sleep(2)
        t.parts.append(item)

    def _gc(self) -> None:
        now = time.time()
        for tid in [k for k, v in self.tasks.items() if v.finished and now - v.finished > KEEP_SEC]:
            self.tasks.pop(tid, None)
        # Чистим старые файлы результатов, иначе диск машины забьётся за несколько дней
        import shutil

        here = Path(__file__).resolve().parent
        for root in (Path(os.environ.get("WORK_DIR", "/workspace/work")), here / "clipmaker" / "output",
                     here / "clipmaker" / "work"):
            if not root.exists():
                continue
            for p in root.iterdir():
                try:
                    if now - p.stat().st_mtime > KEEP_SEC + 600:
                        shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
                except OSError:
                    pass


def make_app() -> web.Application:
    srv = Server()
    app = web.Application(client_max_size=200 * 1024 * 1024)
    app.router.add_post("/task/start", srv.start)
    app.router.add_post("/task/status", srv.status)
    app.router.add_post("/task/cancel", srv.cancel)
    app.router.add_get("/health", srv.health)
    app.router.add_get("/bundle", srv.bundle)

    async def on_start(_app: web.Application) -> None:
        _app["consumer"] = asyncio.create_task(srv.consumer())
        _app["speed"] = asyncio.create_task(srv.measure_upload())
        log.info("Studio worker ready")  # эту строку ждёт PyWorker Vast (on_load)

    app.on_startup.append(on_start)
    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(os.environ.get("WORKER_LOG", "/workspace/worker.log"))])
    web.run_app(make_app(), host=os.environ.get("WORKER_HOST", "0.0.0.0"), port=int(os.environ.get("WORKER_PORT", "8000")))
