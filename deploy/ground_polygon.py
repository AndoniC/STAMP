# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Ground-footprint polygon helpers for :class:`~rfdetr.variants.RFDETRPoly` predictions.

``RFDETRPoly.predict()`` returns ``sv.KeyPoints`` whose 4 ordered keypoints are the footprint corners (``front_left``,
``front_right``, ``rear_right``, ``rear_left``). These helpers turn that output into ``sv.Detections`` carrying the
polygon in ``data`` (so it follows the box through filtering and trackers) and draw it.
"""

from __future__ import annotations

import cv2
import numpy as np
import supervision as sv

__all__ = ["draw_ground_polygons", "keypoints_to_polygon_detections"]


def keypoints_to_polygon_detections(key_points: sv.KeyPoints) -> sv.Detections:
    """Convert ``RFDETRPoly`` keypoint predictions into ``sv.Detections`` with a ground polygon.

    Args:
        key_points: Output of ``RFDETRPoly.predict()`` for one image. ``data["xyxy"]`` must hold the boxes.

    Returns:
        Detections with the boxes, class ids and scores, plus ``data["polygon"]`` (N, 4, 2) in pixel coordinates and
        ``data["polygon_confidence"]`` (N, 4). Every other ``key_points.data`` entry is carried over.

    Raises:
        ValueError: If ``key_points.data`` has no ``"xyxy"`` boxes.

    Example:
        >>> kp = sv.KeyPoints(xy=np.zeros((1, 4, 2)), data={"xyxy": np.array([[0.0, 0.0, 1.0, 1.0]])})
        >>> keypoints_to_polygon_detections(kp).data["polygon"].shape
        (1, 4, 2)
    """
    if "xyxy" not in key_points.data:
        raise ValueError("Expected key_points.data['xyxy'] with the detection boxes (RF-DETR keypoint output).")
    num_points = key_points.xy.shape[1] if key_points.xy.ndim == 3 else 0
    data = {key: value for key, value in key_points.data.items() if key != "xyxy"}
    data["polygon"] = np.asarray(key_points.xy, dtype=np.float32).reshape(-1, num_points, 2).copy()
    confidence = key_points.keypoint_confidence
    data["polygon_confidence"] = (
        np.ones(data["polygon"].shape[:2], dtype=np.float32) if confidence is None else confidence.astype(np.float32)
    )
    return sv.Detections(
        xyxy=np.asarray(key_points.data["xyxy"], dtype=np.float32).reshape(-1, 4),
        confidence=key_points.detection_confidence,
        class_id=key_points.class_id,
        data=data,
    )


def draw_ground_polygons(
    image: np.ndarray,
    detections: sv.Detections | sv.KeyPoints,
    *,
    draw_box: bool = True,
    fill_opacity: float = 0.25,
    thickness: int = 2,
    palette: sv.ColorPalette = sv.ColorPalette.DEFAULT,
) -> np.ndarray:
    """Draw boxes and ground polygons on a copy of ``image``.

    The front edge (``front_left`` -> ``front_right``) is drawn thicker and the ``front_left`` corner gets a dot, so
    the object's heading is visible. Colours follow the class id in ``palette``, in BGR like supervision annotators.

    Args:
        image: ``(H, W, 3)`` uint8 image (BGR, as used by OpenCV and supervision).
        detections: Output of :func:`keypoints_to_polygon_detections`, or ``RFDETRPoly.predict()`` output directly.
        draw_box: Also draw the bounding box.
        fill_opacity: Opacity of the polygon fill; ``0`` draws only the outline.
        thickness: Line thickness in pixels.
        palette: Per-class colour palette.

    Returns:
        The annotated copy of ``image``.
    """
    if isinstance(detections, sv.KeyPoints):
        detections = keypoints_to_polygon_detections(detections)
    annotated = image.copy()
    if len(detections) == 0:
        return annotated
    polygons = np.round(detections.data["polygon"]).astype(np.int32)
    class_ids = detections.class_id if detections.class_id is not None else np.zeros(len(detections), dtype=int)
    colours = [palette.by_idx(int(class_id)).as_bgr() for class_id in class_ids]

    if fill_opacity > 0:
        overlay = annotated.copy()
        for polygon, colour in zip(polygons, colours, strict=True):
            cv2.fillPoly(overlay, [polygon], colour)
        annotated = cv2.addWeighted(overlay, fill_opacity, annotated, 1 - fill_opacity, 0)

    for index, (polygon, colour) in enumerate(zip(polygons, colours, strict=True)):
        if draw_box:
            x0, y0, x1, y1 = np.round(detections.xyxy[index]).astype(int)
            cv2.rectangle(annotated, (x0, y0), (x1, y1), colour, max(1, thickness // 2))
        cv2.polylines(annotated, [polygon], isClosed=True, color=colour, thickness=thickness)
        if len(polygon) >= 2:
            cv2.line(annotated, tuple(polygon[0]), tuple(polygon[1]), colour, thickness * 2)
            cv2.circle(annotated, tuple(polygon[0]), thickness * 2, (255, 255, 255), -1)
    return annotated
