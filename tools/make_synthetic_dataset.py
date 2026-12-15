"""Generate a small synthetic ground-footprint dataset for RF-DETR Poly smoke tests.

Each image is a perspective view of a ground plane with "person" and "vehicle" cuboids standing on it. Every object
is annotated in Roboflow COCO layout with its bbox (projection of the whole cuboid) and 4 keypoints: the projected
corners of its footprint in the order front_left, front_right, rear_right, rear_left (object frame). The front face is
painted in a distinct colour so the order is learnable. Corners hidden behind the cuboid keep v=1 (estimated), visible
ones get v=2, matching the convention in docs/annotation.md.

Usage:
    python tools/make_synthetic_dataset.py OUT_DIR [--train 200 --valid 40 --test 20 --seed 0]
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

WIDTH, HEIGHT = 640, 480
FOCAL = 520.0
CAM_HEIGHT = 6.0
CAM_PITCH = math.radians(22.0)  # looking down

KEYPOINT_NAMES = ["front_left", "front_right", "rear_right", "rear_left"]
CATEGORIES = [
    {"id": 1, "name": "person", "supercategory": "object", "keypoints": KEYPOINT_NAMES, "skeleton": []},
    {"id": 2, "name": "vehicle", "supercategory": "object", "keypoints": KEYPOINT_NAMES, "skeleton": []},
]
# (length along heading, width, height) in metres, plus side/front colours.
SHAPES = {
    1: {"size": ((0.35, 0.5), (0.45, 0.6), (1.6, 1.9)), "side": (60, 90, 200), "front": (240, 200, 40)},
    2: {"size": ((3.8, 4.8), (1.7, 2.0), (1.4, 1.8)), "side": (180, 40, 40), "front": (40, 220, 220)},
}


def project(points: np.ndarray) -> np.ndarray:
    """Project world points (X right, Y forward, Z up) into pixel coordinates."""
    x, y, z = points[:, 0], points[:, 1], points[:, 2] - CAM_HEIGHT
    # Rotate the camera frame by the pitch angle around the X axis.
    depth = y * math.cos(CAM_PITCH) - z * math.sin(CAM_PITCH)
    up = y * math.sin(CAM_PITCH) + z * math.cos(CAM_PITCH)
    u = WIDTH / 2 + FOCAL * x / depth
    v = HEIGHT / 2 - FOCAL * up / depth
    return np.stack([u, v], axis=1)


def cuboid(cx: float, cy: float, yaw: float, length: float, width: float, height: float) -> np.ndarray:
    """Return 8 world corners: footprint FL, FR, RR, RL then the same at the top."""
    half_l, half_w = length / 2, width / 2
    local = np.array([[half_l, half_w], [half_l, -half_w], [-half_l, -half_w], [-half_l, half_w]])
    # Heading +X local -> yaw; "left" is +Y local (the object's left when facing forward).
    rot = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    ground = local @ rot.T + np.array([cx, cy])
    bottom = np.column_stack([ground, np.zeros(4)])
    top = np.column_stack([ground, np.full(4, height)])
    return np.vstack([bottom, top])


def camera_distance(points: np.ndarray) -> np.ndarray:
    return np.linalg.norm(points - np.array([0.0, 0.0, CAM_HEIGHT]), axis=1)


def render_object(draw: ImageDraw.ImageDraw, corners: np.ndarray, pixels: np.ndarray, category_id: int) -> list[int]:
    """Draw the visible faces back-to-front and return per-footprint-corner visibility (1 or 2)."""
    faces = {
        "front": [0, 1, 5, 4],
        "right": [1, 2, 6, 5],
        "rear": [2, 3, 7, 6],
        "left": [3, 0, 4, 7],
        "top": [4, 5, 6, 7],
    }
    style = SHAPES[category_id]
    ordered = sorted(faces.items(), key=lambda item: -camera_distance(corners[item[1]].mean(axis=0, keepdims=True))[0])
    for name, idx in ordered:
        colour = style["front"] if name == "front" else style["side"]
        if name == "top":
            colour = tuple(min(255, c + 50) for c in style["side"])
        draw.polygon([tuple(p) for p in pixels[idx]], fill=colour, outline=(20, 20, 20))
    # A footprint corner is hidden when it is the farthest one from the camera (occluded by the body).
    dist = camera_distance(corners[:4])
    hidden = int(np.argmax(dist))
    return [1 if i == hidden else 2 for i in range(4)]


def make_image(rng: random.Random) -> tuple[Image.Image, list[dict]]:
    image = Image.new("RGB", (WIDTH, HEIGHT), (150, 190, 230))
    draw = ImageDraw.Draw(image)
    horizon = HEIGHT / 2 - FOCAL * math.tan(CAM_PITCH)
    shade = rng.randint(90, 130)
    draw.rectangle([0, horizon, WIDTH, HEIGHT], fill=(shade, shade, shade - 10))
    for _ in range(rng.randint(0, 6)):  # ground clutter so the background is not trivially flat
        x, y = rng.uniform(0, WIDTH), rng.uniform(horizon, HEIGHT)
        r = rng.uniform(5, 30)
        tone = rng.randint(70, 160)
        draw.ellipse([x - r, y - r / 3, x + r, y + r / 3], fill=(tone, tone, tone))

    objects = []
    for _ in range(rng.randint(1, 5)):
        category_id = rng.choice([1, 2])
        (l_lo, l_hi), (w_lo, w_hi), (h_lo, h_hi) = SHAPES[category_id]["size"]
        dims = (rng.uniform(l_lo, l_hi), rng.uniform(w_lo, w_hi), rng.uniform(h_lo, h_hi))
        cy = rng.uniform(9.0, 30.0)
        cx = rng.uniform(-0.45, 0.45) * cy * WIDTH / FOCAL
        corners = cuboid(cx, cy, rng.uniform(-math.pi, math.pi), *dims)
        objects.append((category_id, corners))

    annotations = []
    # Painter's algorithm: far objects first.
    for category_id, corners in sorted(objects, key=lambda item: -item[1][:, 1].mean()):
        pixels = project(corners)
        visibility = render_object(draw, corners, pixels, category_id)
        x0, y0 = pixels.min(axis=0)
        x1, y1 = pixels.max(axis=0)
        cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, WIDTH - 1), min(y1, HEIGHT - 1)
        if cx1 - cx0 < 4 or cy1 - cy0 < 4:
            continue
        keypoints: list[float] = []
        for (u, v), vis in zip(pixels[:4], visibility, strict=True):
            keypoints += [round(float(u), 2), round(float(v), 2), vis]
        annotations.append(
            {
                "category_id": category_id,
                "bbox": [round(float(v), 2) for v in (cx0, cy0, cx1 - cx0, cy1 - cy0)],
                "area": round(float((cx1 - cx0) * (cy1 - cy0)), 2),
                "iscrowd": 0,
                "keypoints": keypoints,
                "num_keypoints": 4,
            }
        )
    return image, annotations


def write_split(root: Path, split: str, count: int, rng: random.Random) -> None:
    split_dir = root / split
    split_dir.mkdir(parents=True, exist_ok=True)
    images, annotations = [], []
    for image_id in range(count):
        image, anns = make_image(rng)
        file_name = f"{split}_{image_id:05d}.jpg"
        image.save(split_dir / file_name, quality=92)
        images.append({"id": image_id, "file_name": file_name, "width": WIDTH, "height": HEIGHT})
        for ann in anns:
            # 1-indexed: the COCO evaluator treats annotation id 0 as "unmatched".
            ann.update({"id": len(annotations) + 1, "image_id": image_id})
            annotations.append(ann)
    data = {"images": images, "annotations": annotations, "categories": CATEGORIES}
    (split_dir / "_annotations.coco.json").write_text(json.dumps(data), encoding="utf-8")
    print(f"{split}: {count} images, {len(annotations)} objects")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--train", type=int, default=200)
    parser.add_argument("--valid", type=int, default=40)
    parser.add_argument("--test", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    for split in ("train", "valid", "test"):
        write_split(args.out_dir, split, getattr(args, split), rng)


if __name__ == "__main__":
    main()
