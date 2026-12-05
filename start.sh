#!/usr/bin/env bash
# Запуск сервера Студии на чистой машине Vast.ai (образ с PyTorch + CUDA).
# Повторный запуск безопасен: уже установленное и скачанное пропускается.
#
# Запуск поэтапный: сервер заданий поднимается сразу, а модели докачиваются в фоне (provision.sh).
#   script — модель сценариев (16 ГБ), качается первой; studio — ComfyUI и модели картинок/видео (~90 ГБ); clips — нарезка.
# Готовая часть отмечается файлом $READY_DIR/<часть>; сервер держит задание в очереди (бесплатно), пока части нет.
set -euo pipefail

export WS=${WORKSPACE:-/workspace}
export HERE=$(cd "$(dirname "$0")" && pwd)
export COMFY_DIR=$WS/ComfyUI WORK_DIR=$WS/work HF_HOME=$WS/hf WORKER_LOG=$WS/worker.log READY_DIR=$WS/ready
export CLIPMAKER_DIR=$HERE/clipmaker
# Новая загрузка через Xet в huggingface_hub 2.x падает при параллельных запросах («process() takes no keyword arguments»)
export HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=1
# Ускорение нарезки: 3 запроса к LLM сразу, 4 клипа готовятся одновременно (пакетный Whisper выключен: он режет речь кусками по 30 с)
export CS2CLIPS_FULL_SCAN=1 CS2CLIPS_WHISPER_WORKERS=2 CS2CLIPS_LLM_KEEP=10m CS2CLIPS_LLM_PARALLEL=3 CS2CLIPS_CLIP_PARALLEL=4
# 4 заказа сразу: Whisper держат не больше двух (иначе не хватит видеопамяти), остальные ждут своей очереди
export CLIPS_PARALLEL=${CLIPS_PARALLEL:-4} CS2CLIPS_ASR_SLOTS=${CS2CLIPS_ASR_SLOTS:-2}
export PATH="$HOME/.deno/bin:$PATH"
# В лёгком образе нет системных cuBLAS/cuDNN: Whisper берёт их из пакетов Python (ставит provision.sh)
SP=$(python -c "import site;print(site.getsitepackages()[0])")
export LD_LIBRARY_PATH="$SP/nvidia/cublas/lib:$SP/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"
mkdir -p "$WS" "$WORK_DIR" "$READY_DIR"
rm -f "$READY_DIR"/*

echo "== системные пакеты"
if ! command -v ffmpeg >/dev/null || ! command -v unzip >/dev/null || ! command -v zstd >/dev/null || ! command -v curl >/dev/null || ! fc-list 2>/dev/null | grep -qi dejavu; then
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends ffmpeg fonts-dejavu-core git unzip zstd curl ca-certificates fontconfig procps >/dev/null
fi
pip install -q uv >/dev/null 2>&1 || true
pipx() { if command -v uv >/dev/null; then uv pip install --system -q "$@"; else pip install -q "$@"; fi; }
if [ "${SKIP_STUDIO:-0}" = "1" ]; then
  # Машине для нарезки не нужны библиотеки Студии: это минуты установки
  pipx aiohttp huggingface_hub hf_transfer pillow pyyaml
else
  pipx -r "$HERE/requirements.txt" pyyaml
fi
# Brotli 1.1 из образа несовместим с httpx2 в huggingface_hub 2.x («process() takes no keyword arguments»)
pipx -U "brotli>=1.2"

echo "== Ollama"
command -v ollama >/dev/null || curl -fsSL https://ollama.com/install.sh | sh
export CLIPS_LLM=$(python -c "import yaml;print(yaml.safe_load(open('$CLIPMAKER_DIR/config.server.yaml'))['llm']['model'])")
if ! curl -sf http://127.0.0.1:11435/api/tags >/dev/null; then
  OLLAMA_HOST=127.0.0.1:11435 OLLAMA_MODELS=$CLIPMAKER_DIR/models/ollama OLLAMA_KEEP_ALIVE=${OLLAMA_KEEP_ALIVE:-30s} OLLAMA_NUM_PARALLEL=${OLLAMA_NUM_PARALLEL:-4} OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=${OLLAMA_KV_CACHE_TYPE:-q8_0} nohup ollama serve > "$WS/ollama.log" 2>&1 &
  for i in $(seq 1 60); do curl -sf http://127.0.0.1:11435/api/tags >/dev/null && break; sleep 1; done
fi

echo "== запуск сервера заданий"
cd "$HERE"
setsid nohup python server.py > "$WS/server.out" 2>&1 < /dev/null &

part() {
  local t0=$SECONDS
  for i in 1 2 3; do
    if bash "$HERE/provision.sh" "$1"; then
      touch "$READY_DIR/$1"
      echo "== готово: $1 за $((SECONDS - t0)) с"
      return 0
    fi
    echo "!! часть $1, попытка $i не удалась"
    sleep 15
  done
  touch "$READY_DIR/$1.failed"
  echo "!! часть $1 не поднялась"
}

# Полной машине модель сценариев — первой и без конкуренции за канал; машине для нарезки — всё сразу (~4 мин вместо 6)
if [ "${SKIP_STUDIO:-0}" = "1" ]; then part script & else part script; fi
[ "${SKIP_CLIPS:-0}" = "1" ] || part clips &
[ "${SKIP_STUDIO:-0}" = "1" ] || part studio &
wait
echo "== машина готова полностью"
# Держим процесс живым, чтобы лог запуска не путали с упавшей машиной
tail -f /dev/null
