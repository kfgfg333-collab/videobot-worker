#!/usr/bin/env bash
# Одна часть подготовки машины: script | studio | clips. Вызывается из start.sh, повторный запуск безопасен.
# pip запускаем под замком: части готовятся одновременно, а две установки сразу ломают окружение.
set -euo pipefail

PART=$1
: "${WS:?}" "${HERE:?}" "${COMFY_DIR:?}" "${CLIPMAKER_DIR:?}"
pipi() { if command -v uv >/dev/null; then flock /tmp/pip.lock uv pip install --system -q "$@"; else flock /tmp/pip.lock pip install -q "$@"; fi; }

case "$PART" in
  script)
    OLLAMA_HOST=127.0.0.1:11435 ollama pull "$CLIPS_LLM"
    # Прогрев: первый запуск модели на новой машине собирает ядра CUDA полторы минуты — пусть это будет не в заказе клиента
    CTX=$(python -c "import yaml;print(yaml.safe_load(open('$CLIPMAKER_DIR/config.server.yaml'))['llm']['ctx'])")
    (curl -sS --max-time 400 http://127.0.0.1:11435/api/generate -d "{\"model\":\"$CLIPS_LLM\",\"prompt\":\"Привет\",\"stream\":false,\"think\":false,\"keep_alive\":\"10m\",\"options\":{\"num_predict\":4,\"num_ctx\":$CTX,\"num_gpu\":99}}" >/dev/null 2>&1 || true) &
    ;;

  clips)
    # Музыка и модели голосов/лиц: бот передаёт только код, тяжёлое докачиваем сами
    if [ ! -d "$CLIPMAKER_DIR/assets/music" ] || [ ! -d "$CLIPMAKER_DIR/models/speaker" ]; then
      curl -fL -sS --connect-timeout 15 --max-time 900 --speed-limit 50000 --speed-time 60 --retry 3 "$WORKER_BUNDLE_URL" -o "$WS/full.tgz"
      rm -rf "$WS/full" && mkdir -p "$WS/full" && tar -xzf "$WS/full.tgz" -C "$WS/full"
      SRC=$(dirname "$(find "$WS/full" -maxdepth 3 -name start.sh | head -1)")/clipmaker
      mkdir -p "$CLIPMAKER_DIR/assets" "$CLIPMAKER_DIR/models"
      cp -r "$SRC/assets/." "$CLIPMAKER_DIR/assets/" && cp -r "$SRC/models/." "$CLIPMAKER_DIR/models/"
      rm -rf "$WS/full" "$WS/full.tgz"
    fi
    [ -x "$HOME/.deno/bin/deno" ] || (curl -fsSL https://deno.land/install.sh | sh -s -- -y >/dev/null)
    pipi -r "$CLIPMAKER_DIR/requirements.txt"
    # Whisper скачиваем заранее, один раз — иначе нарезка начнёт качать его параллельно из многих потоков
    WM=$(python -c "import yaml;print(yaml.safe_load(open('$CLIPMAKER_DIR/config.server.yaml'))['transcribe']['model'])")
    python -c "from faster_whisper import WhisperModel; WhisperModel('$WM', device='cpu', compute_type='int8', download_root='$CLIPMAKER_DIR/models/whisper')"
    # Проверяем распознавание делом: лучше узнать о поломке здесь, чем в заказе клиента
    python -c "
import numpy as np
from faster_whisper import WhisperModel
m = WhisperModel('$WM', device='cuda', compute_type='float16', download_root='$CLIPMAKER_DIR/models/whisper')
list(m.transcribe(np.zeros(16000, dtype=np.float32), language='ru', beam_size=1)[0])
print('распознавание работает')"
    # Нарезке нужна и модель для хуков
    until [ -f "$READY_DIR/script" ]; do
      [ -f "$READY_DIR/script.failed" ] && exit 1
      sleep 3
    done
    ;;

  studio)
    [ -d "$COMFY_DIR" ] || git clone --depth 1 https://github.com/comfyanonymous/ComfyUI "$COMFY_DIR"
    # Модели качаются в фоне, пока ставятся пакеты
    python "$HERE/download_models.py" > "$WS/models.log" 2>&1 &
    DL=$!
    trap 'kill $DL 2>/dev/null || true' ERR
    # Свежему ComfyUI нужен PyTorch 2.8+ (иначе неверно считает видеопамять и падает с OOM)
    python -c "import torch,sys; v=tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2]); sys.exit(0 if v>=(2,8) else 1)" \
      || pipi --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
    pipi -r "$COMFY_DIR/requirements.txt"
    wait $DL
    if ! curl -sf http://127.0.0.1:8188/system_stats >/dev/null; then
      nohup python "$COMFY_DIR/main.py" --listen 127.0.0.1 --port 8188 --disable-auto-launch ${COMFY_ARGS:---reserve-vram 2} > "$WS/comfy.log" 2>&1 &
    fi
    for i in $(seq 1 300); do curl -sf http://127.0.0.1:8188/system_stats >/dev/null && exit 0; sleep 2; done
    echo "ComfyUI не поднялся"
    exit 1
    ;;

  *) echo "неизвестная часть: $PART"; exit 2 ;;
esac
