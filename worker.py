"""PyWorker для Vast.ai Serverless: прокидывает /task/* к нашему server.py на localhost:8000.

Используется только в serverless-режиме (переменная PYWORKER_REPO указывает на репозиторий с этой папкой).
Длинные задания идут через сессию: /task/start → опрос /task/status (см. docs.vast.ai/guides/serverless/sessions).
ВНИМАНИЕ: API vastai.Worker сверить на машине (pip show vastai) — документация описывает его кратко.
"""
from vastai import BenchmarkConfig, HandlerConfig, LogActionConfig, Worker, WorkerConfig

WORKER_LOG = "/workspace/worker.log"


def light(_payload: dict) -> float:
    return 1.0


worker_config = WorkerConfig(
    model_server_url="http://127.0.0.1",
    model_server_port=8000,
    model_log_file=WORKER_LOG,
    model_healthcheck_url="/health",
    handlers=[
        HandlerConfig(route="/task/start", allow_parallel_requests=True, max_queue_time=60.0,
                      workload_calculator=light,
                      benchmark_config=BenchmarkConfig(
                          generator=lambda: {"step": "noop", "payload": {}}, runs=1, concurrency=1)),
        HandlerConfig(route="/task/status", allow_parallel_requests=True, max_queue_time=60.0,
                      workload_calculator=light),
        HandlerConfig(route="/task/cancel", allow_parallel_requests=True, max_queue_time=60.0,
                      workload_calculator=light),
    ],
    log_action_config=LogActionConfig(
        on_load=["Studio worker ready"],
        on_error=["Studio worker FATAL"],
    ),
)

if __name__ == "__main__":
    Worker(worker_config).run()
