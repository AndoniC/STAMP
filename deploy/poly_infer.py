"""Ground-polygon inference for another project that has the ORIGINAL rf-detr installed (no RFDETRPoly patches).

Copy this folder (poly_infer.py, ground_polygon.py, poly_post.py) into the other project. Needs rfdetr >= d7d7e4ca
(``rfdetr.inference.RFDETRInference``), supervision, numpy, opencv; onnxruntime-gpu for .onnx, tensorrt for .trt.

    from poly_infer import PolyDetector
    det = PolyDetector("model_fp16.trt")                          # TensorRT (precision is in the engine)
    det = PolyDetector("model.onnx")                              # ONNX Runtime (CUDA if onnxruntime-gpu)
    det = PolyDetector("checkpoint.pth", fp16=True, resolution=768)  # PyTorch, FP16, inferred at 768 px
    detections = det(bgr_image)       # sv.Detections: xyxy, class_id, confidence, data["polygon"] (N,4,2) px

Command line:  python poly_infer.py MODEL IMAGE [--out out.jpg] [--fp16] [--resolution 768] [--merge van=car]
               [--no-cpu-resize]

.onnx: the image is resized to the network size in uint8 with OpenCV before ``predict()`` (``cpu_resize=True``,
default) instead of letting rf-detr convert the full image to float on the CPU; same detections, about half the
time on a 2688x1512 frame. ``cpu_resize=False`` / ``--no-cpu-resize`` keeps the original path.

.pth loading: with the patched rf-detr (RFDETRPoly available) it uses ``from_checkpoint``; with the original one it
rebuilds the model as ``RFDETRKeypointPreview`` from the ``model_config`` stored in the checkpoint (same
architecture: RFDETRPoly only adds training defaults). Checked 2026-12-09 against the original rf-detr d5069fc4:
.trt identical, .onnx and .pth within 0.6 px of the patched results.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import supervision as sv

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ground_polygon import draw_ground_polygons, keypoints_to_polygon_detections  # noqa: E402
from poly_post import DEFAULT_NMS_IOU, merge_ids, parse_merge, postprocess  # noqa: E402

__all__ = ["PolyDetector", "draw_ground_polygons", "load_pth"]


def load_pth(path: str, device: str = "cuda:0", resolution: int | None = None):
    """Native rf-detr model from a RFDETRPoly .pth, with or without the RFDETRPoly patches."""
    import rfdetr

    extra = {"device": device}
    if resolution:
        extra["resolution"] = resolution
    if hasattr(rfdetr, "RFDETRPoly"):  # patched rf-detr
        return rfdetr.from_checkpoint(path, **extra)

    import torch
    from rfdetr import RFDETRKeypointPreview

    config = torch.load(path, map_location="cpu", weights_only=False)["model_config"]
    return RFDETRKeypointPreview(
        pretrain_weights=path,
        num_classes=config["num_classes"],
        num_keypoints_per_class=config["num_keypoints_per_class"],
        **extra,
    )


class PolyDetector:
    """Loads a .pth/.onnx/.trt RFDETRPoly model and returns ground polygons as ``sv.Detections``."""

    def __init__(
        self,
        model: str,
        device: str = "cuda:0",
        fp16: bool = True,
        resolution: int | None = None,
        threshold: float = 0.4,
        nms_iou: float | None = DEFAULT_NMS_IOU,
        merge: str | None = "van=car",
        cpu_resize: bool = True,
    ) -> None:
        from rfdetr.inference import RFDETRInference

        suffix = Path(model).suffix.lower()
        if suffix in {".pth", ".pt", ".ckpt"}:
            native = load_pth(model, device, resolution)
            if fp16 and device != "cpu":
                import torch

                self.predictor = native.inference(compile=True, dtype=torch.float16)
            else:
                self.predictor = RFDETRInference(native)
        else:
            if resolution:
                raise ValueError("the resolution of a .onnx/.trt model is fixed at export time (export_poly.py --resolution)")
            kwargs = {"device": device} if suffix == ".onnx" else {}
            self.predictor = RFDETRInference(model, **kwargs)
        self.class_names = list(self.predictor.class_names)
        self.threshold = threshold
        self.nms_iou = nms_iou
        mapping = {a: b for a, b in parse_merge(merge).items() if a in self.class_names and b in self.class_names}
        self.merge_lookup = merge_ids(self.class_names, mapping) if mapping else None
        # ONNX: rf-detr preprocesses on the CPU in float32 on the FULL image (to_tensor, /255, resize, normalize), which
        # on a 2688x1512 frame costs more than the network. Resizing first in uint8 with OpenCV (same bilinear, no
        # antialias) is ~2x faster per call with the same detections (checked on 40 video frames: 0.03 px median box
        # difference, 0.12 px corners). Outputs are mapped back to pixels of the input image in __call__.
        net_shape = tuple(self.predictor.runtime_info.get("default_shape") or ())
        self.net_shape = net_shape if cpu_resize and suffix == ".onnx" and len(net_shape) == 2 else None

    def __call__(self, bgr: np.ndarray) -> sv.Detections:
        """``bgr``: HxWx3 uint8 (OpenCV). Coordinates come back in pixels of that image."""
        if self.net_shape:
            import cv2

            net_h, net_w = self.net_shape
            rgb = cv2.cvtColor(cv2.resize(bgr, (net_w, net_h), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        else:
            rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        key_points = self.predictor.predict(rgb, threshold=self.threshold, include_source_image=False)
        if self.net_shape:
            key_points = _rescale_to_source(key_points, bgr.shape[:2], self.net_shape)
        detections = keypoints_to_polygon_detections(key_points)
        return postprocess(detections, self.merge_lookup, self.class_names, self.nms_iou)


def _rescale_to_source(key_points: sv.KeyPoints, shape: tuple[int, int], net_shape: tuple[int, int]) -> sv.KeyPoints:
    """Map a prediction made on the image resized to ``net_shape`` back to pixels of the ``shape`` (H, W) image."""
    sx, sy = shape[1] / net_shape[1], shape[0] / net_shape[0]
    key_points.xy = key_points.xy * np.array([sx, sy], dtype=np.float32)
    if "xyxy" in key_points.data:
        key_points.data["xyxy"] = key_points.data["xyxy"] * np.array([sx, sy, sx, sy], dtype=np.float32)
    source_shape = np.tile(np.asarray(shape, dtype=np.float32), (len(key_points), 1))
    if "source_shape" in key_points.data:
        key_points.data["source_shape"] = source_shape.astype(np.asarray(key_points.data["source_shape"]).dtype)
    # The precision Cholesky is in normalized coordinates (unchanged); the pixel covariance is recomputed for the
    # original size, as rf-detr does. Older rf-detr without the helper: drop it rather than keep a wrong one.
    if "covariance" in key_points.data:
        try:
            from rfdetr.utilities.keypoints import precision_cholesky_to_pixel_covariance

            precision = key_points.data.get("keypoint_precision_cholesky")
            if precision is None or not len(key_points):
                raise ImportError
            key_points.data["covariance"] = precision_cholesky_to_pixel_covariance(
                precision_cholesky=np.asarray(precision, dtype=np.float32), source_shape=source_shape
            )
        except ImportError:
            if len(key_points):
                del key_points.data["covariance"]
    return key_points


def main() -> None:
    import cv2

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model")
    parser.add_argument("image")
    parser.add_argument("--out", default=None, help="annotated image to write")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--fp16", action="store_true", help=".pth only: run in FP16")
    parser.add_argument("--resolution", type=int, default=None, help=".pth only, e.g. 768")
    parser.add_argument("--threshold", type=float, default=0.4)
    parser.add_argument("--nms", type=float, default=DEFAULT_NMS_IOU, help="1 = off")
    parser.add_argument("--merge", default="van=car", help="'none' = off")
    parser.add_argument(
        "--no-cpu-resize", action="store_true", help=".onnx: give rf-detr the full image (slower original path)"
    )
    args = parser.parse_args()

    detector = PolyDetector(
        args.model,
        args.device,
        args.fp16,
        args.resolution,
        args.threshold,
        None if args.nms >= 1 else args.nms,
        args.merge,
        cpu_resize=not args.no_cpu_resize,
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
    if args.out:
        cv2.imwrite(args.out, draw_ground_polygons(bgr, detections))


if __name__ == "__main__":
    main()
