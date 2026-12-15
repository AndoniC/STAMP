"""Reference pre/post-processing of the RFDETRPoly ONNX/TensorRT graph in plain numpy (no rfdetr needed).

For a project that runs the exported graph with its own runner. Mirrors rfdetr's ``_prediction.py`` preprocessing and
``models/postprocess.py`` (top-k over all logits, class-specific keypoint selection, uncertainty score fusion).

    x = preprocess(bgr, 768)                                   # (1,3,768,768) float32
    dets, labels, keypoints = run_your_runtime(x)              # graph outputs "dets", "labels", "keypoints"
    result = decode(dets, labels, keypoints, bgr.shape[:2], num_kp_classes=7, threshold=0.4)

Self-test against RFDETRInference:  python raw_decode.py model.onnx image.jpg
"""

from __future__ import annotations

import numpy as np

MEANS = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STDS = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(bgr: np.ndarray, size: int) -> np.ndarray:
    """BGR uint8 HxWx3 -> normalized RGB NCHW float32, stretched to size x size (no letterbox)."""
    import cv2

    rgb = bgr[:, :, ::-1].astype(np.float32) / 255.0
    # bilinear, half-pixel centers, no antialias (torchvision F.resize(antialias=False) on a float tensor)
    resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    return ((resized - MEANS) / STDS).transpose(2, 0, 1)[None].astype(np.float32)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _logsumexp(a: np.ndarray, axis: int) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))).squeeze(axis)


def _log_mean_trace(kp: np.ndarray) -> np.ndarray:
    """kp (N, 4, 8) -> (N,): log of the findability-weighted mean trace of each corner's covariance."""
    log_t1 = -2.0 * kp[..., 4]
    log_t2 = -2.0 * kp[..., 6]
    log_t3 = 2.0 * np.log(np.maximum(np.abs(kp[..., 5]), 1e-12)) + log_t1 + log_t2
    log_trace = _logsumexp(np.stack([log_t1, log_t2, log_t3], -1), -1)
    log_w = np.log(np.maximum(_sigmoid(kp[..., 2]), 1e-12))
    return _logsumexp(log_trace + log_w, -1) - _logsumexp(log_w, -1)


def decode(
    dets: np.ndarray,
    labels: np.ndarray,
    keypoints: np.ndarray,
    image_hw: tuple[int, int],
    num_kp_classes: int,
    threshold: float = 0.4,
    num_select: int = 100,
    trace_alpha: float = 0.2,
    kp_per_class: int = 4,
) -> dict[str, np.ndarray]:
    """Raw outputs of one image (batch 1) -> boxes/scores/class ids/polygons in pixels of the original image.

    dets (1,Q,4) cxcywh normalized; labels (1,Q,C+1) logits, last column = no-object; keypoints (1,Q,C*4,8).
    """
    h, w = image_hw
    logits = np.asarray(labels[0], dtype=np.float32)
    prob = _sigmoid(logits).reshape(-1)
    order = np.argsort(-prob, kind="stable")[:num_select]
    scores = prob[order]
    query = order // logits.shape[1]
    cls = order % logits.shape[1]

    cx, cy, bw, bh = np.asarray(dets[0], dtype=np.float32)[query].T
    boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1) * np.array([w, h, w, h], np.float32)
    boxes = np.clip(boxes, 0, np.array([w, h, w, h], np.float32))

    kp_all = np.asarray(keypoints[0], dtype=np.float32)[query].reshape(len(query), num_kp_classes, kp_per_class, -1)
    polygon = np.zeros((len(query), kp_per_class, 2), np.float32)
    corner_conf = np.zeros((len(query), kp_per_class), np.float32)
    valid = cls < num_kp_classes  # the no-object column has no keypoints
    if valid.any():
        kp = kp_all[valid, cls[valid]]  # (N, 4, 8): the 4 corners of the predicted class
        if trace_alpha > 0:
            fused = _sigmoid(np.log(scores[valid]) - trace_alpha * _log_mean_trace(kp))
            scores = scores.copy()
            scores[valid] = np.minimum(fused, np.nextafter(np.float32(1), np.float32(0)))
        polygon[valid] = kp[..., :2] * np.array([w, h], np.float32)
        corner_conf[valid] = _sigmoid(kp[..., 2])

    keep = (scores > threshold) & valid
    return {
        "xyxy": boxes[keep],
        "confidence": scores[keep],
        "class_id": cls[keep],
        "polygon": polygon[keep],  # (N, 4, 2): front_left, front_right, rear_right, rear_left
        "polygon_confidence": corner_conf[keep],
    }


if __name__ == "__main__":
    import sys

    import cv2
    import onnxruntime as ort

    model, image = sys.argv[1], sys.argv[2]
    bgr = cv2.imread(image)
    session = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    size = session.get_inputs()[0].shape[-1]
    out = dict(zip([o.name for o in session.get_outputs()], session.run(None, {"input": preprocess(bgr, size)})))
    num_classes = out["labels"].shape[-1] - 1
    mine = decode(out["dets"], out["labels"], out["keypoints"], bgr.shape[:2], num_classes)

    from rfdetr.inference import RFDETRInference

    ref = RFDETRInference(model, device="cpu").predict(bgr[:, :, ::-1].copy(), threshold=0.4)
    ref_poly = np.asarray(ref.xy)
    print("detections numpy / rfdetr:", len(mine["confidence"]), len(ref.class_id))
    if len(mine["confidence"]) == len(ref.class_id):
        print("same class:", bool((mine["class_id"] == ref.class_id).all()))
        print("max diff box px:", float(np.abs(mine["xyxy"] - ref.data["xyxy"]).max()))
        print("max diff corner px:", float(np.abs(mine["polygon"] - ref_poly).max()))
        print("max diff score:", float(np.abs(mine["confidence"] - ref.detection_confidence).max()))
