#!/usr/bin/env bash
# Запуск сервера Студии на чистой машине Vast.ai (образ с PyTorch + CUDA).
# Повторный запуск безопасен: уже установленное и скачанное пропускается.
set -euo pipefail

WS=${WORKSPACE:-/workspace}
HERE=$(cd "$(dirname "$0")" && pwd)
export COMFY_DIR=$WS/ComfyUI WORK_DIR=$WS/work HF_HOME=$WS/hf WORKER_LOG=$WS/worker.log
export HF_HUB_ENABLE_HF_TRANSFER=1
# Новая загрузка через Xet в huggingface_hub 2.x падает при параллельных запросах («process() takes no keyword arguments»)
export HF_HUB_DISABLE_XET=1
mkdir -p "$WS" "$WORK_DIR"

echo "== системные пакеты"
if ! command -v ffmpeg >/dev/null || ! command -v unzip >/dev/null || ! fc-list | grep -qi dejavu; then
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg fonts-dejavu-core git unzip zstd >/dev/null
fi

echo "== ComfyUI"
if [ "${SKIP_STUDIO:-0}" != "1" ] && [ ! -d "$COMFY_DIR" ]; then
  git clone --depth 1 https://github.com/comfyanonymous/ComfyUI "$COMFY_DIR"
fi
# Свежему ComfyUI нужен PyTorch 2.8+ (иначе неверно считает видеопамять и падает с OOM)
python -c "import torch,sys; v=tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2]); sys.exit(0 if v>=(2,8) else 1)"   || pip install -q --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
[ "${SKIP_STUDIO:-0}" = "1" ] || pip install -q -r "$COMFY_DIR/requirements.txt"
pip install -q -r "$HERE/requirements.txt"
# Brotli 1.1 из образа несовместим с httpx2 в huggingface_hub 2.x («process() takes no keyword arguments»)
pip install -q -U "brotli>=1.2"

echo "== модели Студии (первый раз долго: ~90 ГБ)"
[ "${SKIP_STUDIO:-0}" = "1" ] || python "$HERE/download_models.py"

echo "== Клипы (Clipmaker): Ollama, Deno для yt-dlp, зависимости"
export CLIPMAKER_DIR=$HERE/clipmaker
# Ускорение нарезки: 4 запроса к LLM сразу, 2 клипа собираются одновременно (пакетный Whisper выключен: он режет речь кусками по 30 с)
export CS2CLIPS_LLM_PARALLEL=4 CS2CLIPS_CLIP_PARALLEL=2
if [ -d "$CLIPMAKER_DIR/cs2clips" ] && [ "${SKIP_CLIPS:-0}" != "1" ]; then
  command -v zstd >/dev/null || (apt-get install -y -qq zstd >/dev/null || true)
  command -v ollama >/dev/null || curl -fsSL https://ollama.com/install.sh | sh
  [ -x "$HOME/.deno/bin/deno" ] || (curl -fsSL https://deno.land/install.sh | sh -s -- -y >/dev/null)
  export PATH="$HOME/.deno/bin:$PATH"
  pip install -q -r "$CLIPMAKER_DIR/requirements.txt"
  CLIPS_LLM=$(python -c "import yaml;print(yaml.safe_load(open('$CLIPMAKER_DIR/config.server.yaml'))['llm']['model'])")
  if ! curl -sf http://127.0.0.1:11435/api/tags >/dev/null; then
    OLLAMA_HOST=127.0.0.1:11435 OLLAMA_MODELS=$CLIPMAKER_DIR/models/ollama OLLAMA_KEEP_ALIVE=30s OLLAMA_NUM_PARALLEL=4 nohup ollama serve > "$WS/ollama.log" 2>&1 &
    for i in $(seq 1 60); do curl -sf http://127.0.0.1:11435/api/tags >/dev/null && break; sleep 1; done
  fi
  OLLAMA_HOST=127.0.0.1:11435 ollama pull "$CLIPS_LLM"
  # Whisper скачиваем заранее, один раз — иначе нарезка начнёт качать его параллельно из многих потоков
  WM=$(python -c "import yaml;print(yaml.safe_load(open('$CLIPMAKER_DIR/config.server.yaml'))['transcribe']['model'])")
  python -c "from faster_whisper import WhisperModel; WhisperModel('$WM', device='cpu', compute_type='int8', download_root='$CLIPMAKER_DIR/models/whisper')"     && echo "Whisper $WM скачан"
fi

if [ "${SKIP_STUDIO:-0}" != "1" ]; then
  echo "== запуск ComfyUI"
  if ! curl -sf http://127.0.0.1:8188/system_stats >/dev/null; then
    nohup python "$COMFY_DIR/main.py" --listen 127.0.0.1 --port 8188 --disable-auto-launch ${COMFY_ARGS:---reserve-vram 2} > "$WS/comfy.log" 2>&1 &
  fi
  for i in $(seq 1 300); do curl -sf http://127.0.0.1:8188/system_stats >/dev/null && break; sleep 2; done
fi

echo "== запуск сервера заданий"
cd "$HERE"
exec python server.py
