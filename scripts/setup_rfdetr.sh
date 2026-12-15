#!/usr/bin/env bash
# Clone roboflow/rf-detr at the base commit and apply the STAMP patches (RFDETRPoly) into third_party/rf-detr.
# Usage: scripts/setup_rfdetr.sh [DEST]   (default DEST: <repo>/third_party/rf-detr)
set -euo pipefail
RFDETR_URL="https://github.com/roboflow/rf-detr.git"
RFDETR_COMMIT="d5069fc42be5d4e88465c9f13d3f8202395a0f64"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${1:-$ROOT/third_party/rf-detr}"
PATCHES="${PATCHES:-$ROOT/patches/rf-detr}"

if [ -f "$DEST/pyproject.toml" ]; then
    echo "$DEST already exists; delete it to recreate it."
    exit 0
fi
git clone "$RFDETR_URL" "$DEST"
git -C "$DEST" checkout -q -b stamp-ground-polygon "$RFDETR_COMMIT"
# git am keeps the four patches as commits; the identity is only needed to record them.
git -C "$DEST" -c user.name=stamp -c user.email=stamp@localhost am --quiet "$PATCHES"/*.patch
git -C "$DEST" log --oneline -5
echo "Patched rf-detr ready in $DEST"
