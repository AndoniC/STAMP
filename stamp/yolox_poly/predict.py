"""Inference for YOLOX-Poly: letterbox preprocessing, decoding + NMS, and a predictor with the RFDETRInference interface.

``YOLOXPolyPredictor.predict(image, threshold)`` returns ``sv.KeyPoints`` like ``RFDETRInference`` does for RFDETRPoly
(``xy`` (N,4,2) corners, ``keypoint_confidence`` (N,4), ``class_id``, ``detection_confidence``, ``data["xyxy"]``,
``data["class_name"]``), so ``eval_poly.py``, ``ground_polygon.keypoints_to_polygon_detections`` and ``poly_post`` work
unchanged.

Preprocessing is YOLOX's own: BGR, letterbox to the input size (top-left aligned, grey 114 padding), raw 0-255 floats,
no mean/std.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision

NUM_KP = 4


def letterbox(bgr: np.ndarray, input_hw: tuple[int, int]) -> tuple[np.ndarray, float]:
    """BGR HxWx3 uint8 -> (3, H, W) float32 in [0, 255] and the resize ratio."""
    h, w = input_hw
    r = min(h / bgr.shape[0], w / bgr.shape[1])
    resized = cv2.resize(bgr, (int(bgr.shape[1] * r), int(bgr.shape[0] * r)), interpolation=cv2.INTER_LINEAR)
    out = np.full((h, w, 3), 114, dtype=np.uint8)
    out[: resized.shape[0], : resized.shape[1]] = resized
    return np.ascontiguousarray(out.transpose(2, 0, 1), dtype=np.float32), r


def postprocess(outputs: torch.Tensor, num_classes: int, conf_thre: float, nms_thre: float, class_agnostic: bool = False):
    """Decoded head outputs (B, N, 5+C+12) -> per image a tensor (M, 4+1+1+8+4): xyxy, score, class, corners, vis.

    Score = objectness x class probability (as YOLOX). Class-aware NMS by default, like ``yolox.utils.postprocess``.
    """
    kp0 = 5 + num_classes
    results = []
    for pred in outputs:
        cls_conf, cls_id = pred[:, 5:kp0].max(1, keepdim=True)
        score = pred[:, 4:5] * cls_conf
        keep = score.squeeze(1) >= conf_thre
        pred, score, cls_id = pred[keep], score[keep], cls_id[keep]
        if not len(pred):
            results.append(pred.new_zeros((0, 6 + 3 * NUM_KP)))
            continue
        box = torch.cat([pred[:, :2] - pred[:, 2:4] / 2, pred[:, :2] + pred[:, 2:4] / 2], 1)
        if class_agnostic:
            idx = torchvision.ops.nms(box, score.squeeze(1), nms_thre)
        else:
            idx = torchvision.ops.batched_nms(box, score.squeeze(1), cls_id.squeeze(1), nms_thre)
        results.append(torch.cat([box, score, cls_id.float(), pred[:, kp0:]], 1)[idx])
    return results


def is_yolox_checkpoint(path: str | Path) -> bool:
    """A checkpoint written by train_yolox_poly.py (YOLOX trainer + our ``poly_meta``)."""
    if Path(path).suffix.lower() not in {".pth", ".pt"}:
        return False
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except Exception:
        return False
    return isinstance(ckpt, dict) and "poly_meta" in ckpt


class YOLOXPolyPredictor:
    """Load a YOLOX-Poly checkpoint and predict like ``RFDETRInference``."""

    def __init__(self, path: str | Path, device: str = "auto", fp16: bool = False, input_hw=None, nms_thre: float = 0.65):
        from .model import build_model

        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        meta = ckpt["poly_meta"]
        self.class_names = list(meta["class_names"])
        self.num_classes = len(self.class_names)
        self.input_hw = tuple(input_hw or meta["input_hw"])
        self.nms_thre = nms_thre
        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        model = build_model(self.num_classes, meta.get("size", "s"))
        model.load_state_dict(ckpt["model"])
        model.eval().to(self.device)
        self.dtype = torch.float16 if fp16 and self.device.type == "cuda" else torch.float32
        self.model = model.to(self.dtype)
        self.runtime_info = {"default_shape": self.input_hw, "device": str(self.device), "runtime": "pytorch-yolox"}

    @torch.inference_mode()
    def predict(self, image, threshold: float = 0.4, include_source_image: bool = False, **_):
        import supervision as sv
        from PIL import Image

        if isinstance(image, (str, Path)):
            bgr = cv2.imread(str(image))
        elif isinstance(image, Image.Image):
            bgr = np.asarray(image.convert("RGB"))[:, :, ::-1]
        else:  # numpy RGB, as RFDETRInference
            bgr = np.asarray(image)[:, :, ::-1]
        x, r = letterbox(np.ascontiguousarray(bgr), self.input_hw)
        x = torch.from_numpy(x)[None].to(self.device, self.dtype)
        det = postprocess(self.model(x).float(), self.num_classes, threshold, self.nms_thre)[0].cpu().numpy()
        det[:, :4] /= r
        det[:, 6 : 6 + 2 * NUM_KP] /= r
        class_id = det[:, 5].astype(int)
        return sv.KeyPoints(
            xy=det[:, 6 : 6 + 2 * NUM_KP].reshape(-1, NUM_KP, 2).astype(np.float32),
            keypoint_confidence=det[:, 6 + 2 * NUM_KP :].astype(np.float32),
            class_id=class_id,
            data={
                "xyxy": det[:, :4].astype(np.float32),
                "class_name": np.array([self.class_names[i] for i in class_id], dtype=object),
            },
            detection_confidence=det[:, 4].astype(np.float32),
        )
