#!/usr/bin/env bash
# Перезапуск сервера заданий (без переустановки): WORKER_TOKEN=... bash restart_server.sh
WS=${WORKSPACE:-/workspace}
HERE=$(cd "$(dirname "$0")" && pwd)
export COMFY_DIR=$WS/ComfyUI WORK_DIR=$WS/work HF_HOME=$WS/hf WORKER_LOG=$WS/worker.log CLIPMAKER_DIR=$HERE/clipmaker
export PATH="$HOME/.deno/bin:$PATH"
for p in $(pgrep -f "python server.py"); do [ "$p" != "$$" ] && kill "$p" 2>/dev/null; done
sleep 2
cd "$HERE" && setsid nohup python server.py >> "$WS/server.out" 2>&1 < /dev/null & disown
for i in $(seq 1 30); do curl -sf http://127.0.0.1:8000/health >/dev/null && echo "server up" && exit 0; sleep 1; done
echo "server НЕ поднялся"; tail -20 "$WS/server.out"; exit 1
