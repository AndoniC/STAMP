"""YOLOX-Poly inference from the exported ONNX (export_yolox_poly.py) with numpy + OpenCV only: no YOLOX, no PyTorch.

Copy this folder (yolox_poly_onnx.py, ground_polygon.py, poly_post.py) and ``yolox_poly.onnx`` (+ ``yolox_poly.json``).
Needs numpy, opencv, supervision and onnxruntime (CPU is enough; any other runtime can use ``preprocess``/``decode``).

    from yolox_poly_onnx import YOLOXPolyONNX
    det = YOLOXPolyONNX("yolox_poly.onnx")            # CPU by default; providers=[...] for CUDA/OpenVINO/DirectML
    detections = det(bgr_image)  # sv.Detections: xyxy, class_id, confidence, data["polygon"] (N,4,2) px

With another runtime (OpenVINO, TFLite, NPU SDK...) run the graph yourself and use the two functions:

    x, ratio = preprocess(bgr, (576, 1024))            # (1,3,576,1024) float32 BGR 0-255, letterbox top-left
    out = run_your_runtime(x)                          # (1, N, 5+C+12)
    result = decode(out, num_classes=7, ratio=ratio, threshold=0.4)   # dict of numpy arrays, original-image pixels

Command line:  python yolox_poly_onnx.py yolox_poly.onnx IMAGE [--out out.jpg] [--threshold 0.4] [--merge van=car]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from poly_post import DEFAULT_NMS_IOU, merge_ids, parse_merge, postprocess  # noqa: E402

NUM_KP = 4
CLASS_NMS_IOU = 0.65  # YOLOX's own class-aware NMS, as in training/evaluation


def preprocess(bgr: np.ndarray, input_hw: tuple[int, int]) -> tuple[np.ndarray, float]:
    """BGR HxWx3 uint8 -> ((1, 3, H, W) float32 0-255, resize ratio). Letterbox top-left, keeps aspect, pad 114."""
    h, w = input_hw
    r = min(h / bgr.shape[0], w / bgr.shape[1])
    resized = cv2.resize(bgr, (int(bgr.shape[1] * r), int(bgr.shape[0] * r)), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((h, w, 3), 114, dtype=np.uint8)
    canvas[: resized.shape[0], : resized.shape[1]] = resized
    return np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32), r


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thre: float) -> np.ndarray:
    """Greedy NMS, same rule as torchvision.ops.nms (drop IoU > iou_thre). Returns kept indices by score."""
    order = np.argsort(-scores, kind="stable")
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / np.maximum(area[i] + area[rest] - inter, 1e-9)
        order = rest[iou <= iou_thre]
    return np.asarray(keep, dtype=np.int64)


def decode(
    output: np.ndarray,
    num_classes: int,
    ratio: float,
    threshold: float = 0.4,
    nms_thre: float = CLASS_NMS_IOU,
) -> dict[str, np.ndarray]:
    """Graph output (1, N, 5+C+12) -> boxes, scores, class ids and polygons in pixels of the ORIGINAL image.

    Score = objectness x best class probability; class-aware NMS (as YOLOX). Corner order: front_left, front_right,
    rear_right, rear_left. ``polygon_confidence`` = predicted visibility of each corner (0-1).
    """
    pred = np.asarray(output, dtype=np.float32)[0]
    kp0 = 5 + num_classes
    cls_prob = pred[:, 5:kp0]
    class_id = cls_prob.argmax(1)
    score = pred[:, 4] * cls_prob[np.arange(len(pred)), class_id]
    keep = score >= threshold
    pred, score, class_id = pred[keep], score[keep], class_id[keep]
    boxes = np.concatenate([pred[:, :2] - pred[:, 2:4] / 2, pred[:, :2] + pred[:, 2:4] / 2], 1)
    if len(pred):
        # class-aware NMS via the usual coordinate offset per class
        offset = class_id[:, None].astype(np.float32) * (boxes.max() + 1)
        idx = _nms(boxes + offset, score, nms_thre)
    else:
        idx = np.zeros(0, dtype=np.int64)
    return {
        "xyxy": boxes[idx] / ratio,
        "confidence": score[idx],
        "class_id": class_id[idx],
        "polygon": pred[idx, kp0 : kp0 + 2 * NUM_KP].reshape(-1, NUM_KP, 2) / ratio,
        "polygon_confidence": pred[idx, kp0 + 2 * NUM_KP :],
    }


def read_meta(model_path: str | Path, session=None) -> dict:
    """Class names, input size... from the ONNX metadata, or from the .json next to the model."""
    if session is not None:
        raw = session.get_modelmeta().custom_metadata_map.get("poly_meta")
        if raw:
            return json.loads(raw)
    return json.loads(Path(model_path).with_suffix(".json").read_text(encoding="utf-8"))


class YOLOXPolyONNX:
    """ONNX Runtime YOLOX-Poly detector returning ``sv.Detections`` with ``data["polygon"]``, like PolyDetector."""

    def __init__(
        self,
        model: str | Path,
        providers: list | None = None,
        threshold: float = 0.4,
        nms_iou: float | None = DEFAULT_NMS_IOU,
        merge: str | None = "van=car",
        num_threads: int | None = None,
    ) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        if num_threads:
            options.intra_op_num_threads = num_threads
        self.session = ort.InferenceSession(str(model), options, providers=providers or ["CPUExecutionProvider"])
        meta = read_meta(model, self.session)
        self.class_names = list(meta["class_names"])
        self.input_hw = tuple(meta["input_hw"])
        self.threshold = threshold
        self.nms_iou = nms_iou
        mapping = {a: b for a, b in parse_merge(merge).items() if a in self.class_names and b in self.class_names}
        self.merge_lookup = merge_ids(self.class_names, mapping) if mapping else None

    def raw(self, bgr: np.ndarray) -> dict[str, np.ndarray]:
        """Detections before the cross-class NMS / merge (as eval_poly sees them)."""
        x, r = preprocess(bgr, self.input_hw)
        out = self.session.run(None, {"images": x})[0]
        return decode(out, len(self.class_names), r, self.threshold)

    def __call__(self, bgr: np.ndarray):
        """``bgr``: HxWx3 uint8 (OpenCV). Returns ``sv.Detections`` in pixels of that image."""
        import supervision as sv

        d = self.raw(bgr)
        detections = sv.Detections(
            xyxy=d["xyxy"],
            confidence=d["confidence"],
            class_id=d["class_id"],
            data={"polygon": d["polygon"], "polygon_confidence": d["polygon_confidence"]},
        )
        return postprocess(detections, self.merge_lookup, self.class_names, self.nms_iou)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model")
    parser.add_argument("image")
    parser.add_argument("--out", default=None, help="annotated image to write")
    parser.add_argument("--threshold", type=float, default=0.4)
    parser.add_argument("--nms", type=float, default=DEFAULT_NMS_IOU, help="class-agnostic NMS IoU after YOLOX's (1 = off)")
    parser.add_argument("--merge", default="van=car", help="'none' = off")
    parser.add_argument("--provider", default="CPUExecutionProvider", help="e.g. CUDAExecutionProvider, OpenVINOExecutionProvider")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--bench", type=int, default=0, help="also time N runs")
    args = parser.parse_args()

    detector = YOLOXPolyONNX(
        args.model, [args.provider], args.threshold, None if args.nms >= 1 else args.nms, args.merge, args.threads
    )
    bgr = cv2.imread(args.image)
    if bgr is None:
        raise SystemExit(f"cannot read {args.image}")
    detections = detector(bgr)
    result = [
        {
            "class": detector.class_names[int(c)],
            "confidence": round(float(s), 3),
            "box": np.round(b, 1).tolist(),
            "polygon": np.round(p, 1).tolist(),
        }
        for c, s, b, p in zip(detections.class_id, detections.confidence, detections.xyxy, detections.data["polygon"])
    ]
    print(json.dumps(result, indent=1))
    if args.bench:
        t = time.perf_counter()
        for _ in range(args.bench):
            detector(bgr)
        print(f"{(time.perf_counter() - t) / args.bench * 1000:.1f} ms/image (pre + network + post), {args.provider}")
    if args.out:
        from ground_polygon import draw_ground_polygons

        cv2.imwrite(args.out, draw_ground_polygons(bgr, detections))


if __name__ == "__main__":
    main()
