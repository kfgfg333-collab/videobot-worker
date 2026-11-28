#!/usr/bin/env bash
# Перезапуск ComfyUI с заданными флагами: bash restart_comfy.sh --lowvram
WS=${WORKSPACE:-/workspace}
for p in $(pgrep -f "ComfyUI/main.py"); do [ "$p" != "$$" ] && kill "$p" 2>/dev/null; done
sleep 4
nohup python "$WS/ComfyUI/main.py" --listen 127.0.0.1 --port 8188 --disable-auto-launch "$@" > "$WS/comfy.log" 2>&1 &
for i in $(seq 1 90); do curl -sf http://127.0.0.1:8188/system_stats >/dev/null && echo "comfy up" && exit 0; sleep 2; done
echo "comfy НЕ поднялся"; tail -20 "$WS/comfy.log"; exit 1
