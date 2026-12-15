#!/usr/bin/env bash
# Annotated video (GStreamer, panel on top) for every model in a folder (Linux / Docker): .onnx, .trt, .engine and .pth.
# Usage (from the repository root): tools/make_videos.sh VIDEO [MODELS_DIR=models] [OUT_DIR=models/videos]
# Output: OUT_DIR/<model name>_<extension>.mp4 (+ .stats.json and .log). Existing videos are skipped (FORCE=1 redoes them).
# A .pth checkpoint runs with PTH_PRECISION (fp16 by default, needs an NVIDIA GPU; fp32 on CPU) at its training
# resolution, and its video name carries the precision: <model name>_pth_fp16.mp4.
set -uo pipefail
VIDEO="$1"; MODELS="${2:-models}"; OUT="${3:-models/videos}"; PY="${STAMP_PYTHON:-python3.12}"
PTH_PRECISION="${PTH_PRECISION:-fp16}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p "$OUT"
for m in "$MODELS"/*.onnx "$MODELS"/*.trt "$MODELS"/*.engine "$MODELS"/*.pth; do
    [ -e "$m" ] || continue
    n=$(basename "$m"); extra=()
    if [ "${n##*.}" = pth ]; then
        dst="$OUT/${n%.*}_pth_${PTH_PRECISION}.mp4"; extra=(--precision "$PTH_PRECISION")
    else
        dst="$OUT/${n%.*}_${n##*.}.mp4"
    fi
    if [ -e "$dst" ] && [ "${FORCE:-0}" != 1 ]; then echo "Exists, skipped: $dst"; continue; fi
    echo "[$(date +%H:%M:%S)] $n -> $dst"
    "$PY" tools/video_poly.py "$m" "$VIDEO" "$dst" --info top "${extra[@]}" > "$dst.log" 2>&1
    echo "[$(date +%H:%M:%S)]   exit code $?"
done
