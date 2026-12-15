#!/usr/bin/env bash
# Annotated video (GStreamer, panel on top) for every exported model in a folder (Linux / Docker).
# Usage (from the repository root): tools/make_videos.sh VIDEO [MODELS_DIR=models] [OUT_DIR=models/videos]
# Output: OUT_DIR/<model name>_<extension>.mp4 (+ .stats.json and .log). Existing videos are skipped (FORCE=1 redoes them).
set -uo pipefail
VIDEO="$1"; MODELS="${2:-models}"; OUT="${3:-models/videos}"; PY="${STAMP_PYTHON:-python3.12}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p "$OUT"
for m in "$MODELS"/*.onnx "$MODELS"/*.trt "$MODELS"/*.engine; do
    [ -e "$m" ] || continue
    n=$(basename "$m"); dst="$OUT/${n%.*}_${n##*.}.mp4"
    if [ -e "$dst" ] && [ "${FORCE:-0}" != 1 ]; then echo "Exists, skipped: $dst"; continue; fi
    echo "[$(date +%H:%M:%S)] $n -> $dst"
    "$PY" tools/video_poly.py "$m" "$VIDEO" "$dst" --info top > "$dst.log" 2>&1
    echo "[$(date +%H:%M:%S)]   exit code $?"
done
