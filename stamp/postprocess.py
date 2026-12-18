"""Post-processing shared by video_poly.py, predict_poly.py and eval_poly.py.

- ``parse_merge("van=car,motorcycle=bicycle")``: class merge map, by name.
- ``merge_classes``: relabel detections so merged classes share the target class id.
- ``nms_keep``: indices kept by a greedy, class-agnostic NMS on ``xyxy`` boxes.

Works on ``sv.Detections`` (``.xyxy``, ``.confidence``) and on the ``sv.KeyPoints`` that ``RFDETRInference`` returns
(``.data["xyxy"]``, ``.detection_confidence``): both are indexed with the returned arrays.
"""

from __future__ import annotations

import numpy as np

# Default duplicate suppression. RF-DETR is trained without NMS, yet several queries can fire on the same object:
# on DAIR test (pedestrians above all) and much more on scenes unlike the training data (a pedestrian closer and
# bigger than in DAIR: boxes with IoU 0.3-0.9, some covering only part of the body). Chosen on DAIR test (first 300
# images, dair_fine_576 e25): IoU 0.7 gives the best box AP (0.634 vs 0.624 without NMS; person AP 0.478 -> 0.569)
# and same-class containment 0.9 removes the partial boxes at no cost. See docs/deployment.md, section 1.4.
DEFAULT_NMS_IOU = 0.7
DEFAULT_CONTAIN = 0.9


def parse_merge(text: str | None) -> dict[str, str]:
    """``"van=car,motorcycle=bicycle"`` -> ``{"van": "car", "motorcycle": "bicycle"}``."""
    if not text or text.strip().lower() == "none":
        return {}
    mapping = {}
    for item in text.split(","):
        source, _, target = item.partition("=")
        if not source.strip() or not target.strip():
            raise ValueError(f"--merge expects comma-separated SOURCE=TARGET pairs, got {item!r}")
        mapping[source.strip()] = target.strip()
    return mapping


def merge_ids(class_names: list[str], mapping: dict[str, str]) -> np.ndarray:
    """Lookup table: class id -> id after merging (unchanged when the class is not merged).

    A pair whose source class is missing but whose target exists is skipped: the model was trained with those
    classes already merged (e.g. ``van=car`` on a model without ``van``).
    """
    mapping = {s: t for s, t in mapping.items() if s in class_names or t not in class_names}
    unknown = [name for pair in mapping.items() for name in pair if name not in class_names]
    if unknown:
        raise ValueError(f"Unknown classes in --merge: {unknown}. The model has: {class_names}")
    return np.array([class_names.index(mapping.get(name, name)) for name in class_names])


def merge_classes(detections, lookup: np.ndarray, class_names: list[str] | None = None):
    """Relabel ``detections.class_id`` (and ``data["class_name"]`` if present) in place through ``lookup``."""
    if len(detections):
        detections.class_id = lookup[np.asarray(detections.class_id, dtype=int)]
        if class_names is not None and "class_name" in detections.data:
            detections.data["class_name"] = np.array([class_names[i] for i in detections.class_id])
    return detections


def postprocess(
    detections,
    lookup: np.ndarray | None,
    class_names: list[str] | None,
    nms_iou: float | None,
    contain: float | None = DEFAULT_CONTAIN,
):
    """Drop the no-object slot, merge classes (if ``lookup``) and then remove duplicates with ``suppress``."""
    if class_names is not None and len(detections) and detections.class_id is not None:
        # The logits have num_classes + 1 columns; id == num_classes is rf-detr's background slot ("__background__",
        # no keypoints). Rare above the threshold, but it would break the merge lookup.
        detections = detections[np.asarray(detections.class_id) < len(class_names)]
    if lookup is not None:
        detections = merge_classes(detections, lookup, class_names)
    return suppress(detections, nms_iou, contain)


def boxes_and_scores(detections) -> tuple[np.ndarray, np.ndarray]:
    import supervision as sv

    if isinstance(detections, sv.Detections):
        return np.asarray(detections.xyxy), np.asarray(detections.confidence)
    # sv.KeyPoints from RFDETRInference: the box and its score live in data
    return np.asarray(detections.data["xyxy"]), np.asarray(detections.detection_confidence)


def nms_keep(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou: float,
    class_id: np.ndarray | None = None,
    contain: float | None = None,
) -> np.ndarray:
    """Greedy class-agnostic NMS: indices of the kept boxes, highest score first.

    With ``class_id`` and ``contain``, a box is also dropped when at least ``contain`` of its area lies inside a kept,
    more confident box of the same class (a partial duplicate: the legs of a pedestrian already detected whole).
    Same class only, so a person in front of a car (inside its box) is kept.
    """
    if len(boxes) == 0:
        return np.zeros(0, dtype=int)
    boxes = boxes.astype(float)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    order = np.argsort(-scores)
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        x0 = np.maximum(boxes[i, 0], boxes[rest, 0])
        y0 = np.maximum(boxes[i, 1], boxes[rest, 1])
        x1 = np.minimum(boxes[i, 2], boxes[rest, 2])
        y1 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
        overlap = inter / (area[i] + area[rest] - inter + 1e-9)
        drop = overlap > iou
        if contain is not None and class_id is not None:
            drop |= (inter / (area[rest] + 1e-9) > contain) & (class_id[rest] == class_id[i])
        order = rest[~drop]
    return np.array(keep, dtype=int)


def suppress(detections, iou: float | None, contain: float | None = None):
    """Apply ``nms_keep`` to detections or keypoints; ``iou`` None or >= 1 disables it."""
    if iou is None or iou >= 1 or len(detections) < 2:
        return detections
    boxes, scores = boxes_and_scores(detections)
    return detections[nms_keep(boxes, scores, iou, np.asarray(detections.class_id), contain)]
