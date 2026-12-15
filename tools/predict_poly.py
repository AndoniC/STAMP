"""Run a trained RFDETRPoly checkpoint on images and save them with boxes and ground polygons drawn.

Usage:
    python predict_poly.py CHECKPOINT INPUT OUTPUT_DIR [--threshold 0.5] [--limit N] [--nms 0.7] [--merge van=car]

INPUT is an image file or a folder of images. A ``predictions.json`` with boxes, classes, scores and the 4 ordered
footprint corners (front_left, front_right, rear_right, rear_left) is written next to the images.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from rfdetr import from_checkpoint
from rfdetr.visualize import draw_ground_polygons, keypoints_to_polygon_detections

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: the embedded Python ignores PYTHONPATH
from stamp.postprocess import DEFAULT_NMS_IOU, merge_ids, parse_merge, postprocess

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint")
    parser.add_argument("input", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--nms", type=float, default=DEFAULT_NMS_IOU, help="class-agnostic NMS IoU (1 = off)")
    parser.add_argument("--merge", default=None, help="merge classes by name, e.g. van=car,motorcycle=bicycle")
    args = parser.parse_args()

    paths = (
        [args.input]
        if args.input.is_file()
        else sorted(p for p in args.input.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    )
    paths = paths[: args.limit]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = from_checkpoint(args.checkpoint)
    class_names = list(model.class_names)
    merge = parse_merge(args.merge)
    lookup = merge_ids(class_names, merge) if merge else None
    nms_iou = None if args.nms >= 1 else args.nms

    records = []
    for path in paths:
        image = Image.open(path).convert("RGB")
        detections = keypoints_to_polygon_detections(model.predict(image, threshold=args.threshold))
        detections = postprocess(detections, lookup, class_names, nms_iou)
        bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(args.output_dir / path.name), draw_ground_polygons(bgr, detections))
        for i in range(len(detections)):
            records.append(
                {
                    "image": path.name,
                    "class_name": str(detections.data["class_name"][i]),
                    "score": float(detections.confidence[i]),
                    "bbox_xyxy": detections.xyxy[i].astype(float).round(2).tolist(),
                    "polygon": detections.data["polygon"][i].astype(float).round(2).tolist(),
                    "polygon_confidence": detections.data["polygon_confidence"][i].astype(float).round(3).tolist(),
                }
            )
        print(f"{path.name}: {len(detections)} objects")
    (args.output_dir / "predictions.json").write_text(json.dumps(records, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
