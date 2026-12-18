"""Convert DAIR-V2X-I (roadside camera, 3D boxes) into the COCO keypoints layout used by RFDETRPoly.

Usage:
    python dair_v2x_i_to_coco.py DAIR_ROOT SPLIT_JSON OUTPUT_DIR [--classes fine|person_vehicle] [--limit N] [--copy]

DAIR_ROOT is the extracted ``single-infrastructure-side`` folder (``image/``, ``calib/``, ``label/camera/``,
``data_info.json``). SPLIT_JSON is the official ``single-infrastructure-split-data.json``. The released data has no
test labels, so ``train`` is the official train split and the official ``val`` split is cut in two contiguous halves
by frame id: the first half becomes ``valid`` and the second ``test`` (contiguous, so near-identical neighbouring
frames do not end up on both sides).

Each object becomes one COCO annotation:

* ``bbox``: the annotated ``2d_box`` (the visible box, as in our labelling convention).
* ``keypoints``: the 4 bottom corners of the 3D box projected into the image, in our order front_left, front_right,
  rear_right, rear_left. The 3D box follows ``tools/visualize/vis_utils.py`` of the official repo: centre
  ``3d_location`` in the virtual-LiDAR frame (z up), length ``l`` along the heading ``rotation`` (yaw about z), so the
  front is local ``+x`` and the object's left is local ``+y``.
* visibility: there is no per-corner visibility in DAIR, so it is estimated. Corners outside the image get ``v=1``.
  If the object is occluded (``occluded_state`` > 0) every corner gets ``v=1``; otherwise only the bottom corner
  farthest from the camera (hidden by the object's own body) gets ``v=1``. A corner outside the image and more than
  ``--max-corner-ratio`` times sqrt(box area) away from the box centre gets ``v=0`` (truncated slivers: not learnable
  relative to the box).

Classes (``--classes``):

* ``fine`` (default): Pedestrian -> ``person``, Car -> ``car``, Van -> ``van``, Truck -> ``truck``, Bus -> ``bus``,
  Cyclist -> ``bicycle`` and Motorcyclist -> ``motorcycle``. DAIR boxes a cyclist or motorcyclist together with the
  rider, so the footprint is the two-wheeler's and the rider is not a separate ``person``.
* ``fine_merged``: like ``fine`` but Van -> ``car`` (6 classes). Same merge that ``--merge van=car`` does at
  inference, applied at training time (``converted/dair_v2x_i_merged``).
* ``person_vehicle``: the first dataset (``converted/dair_v2x_i``): Car, Van, Truck, Bus -> ``vehicle``,
  Pedestrian -> ``person``; two-wheelers dropped.

Barrowlist (92 in train, a person pushing a cart), Tricyclist (none in the released splits) and TrafficCone are
always dropped. Objects with a corner behind the camera are dropped. Images are hard-linked into the output (``--copy`` copies them instead).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

KEYPOINT_NAMES = ["front_left", "front_right", "rear_right", "rear_left"]
# DAIR type -> our class name, per --classes scheme; category ids follow the order of first appearance.
CLASS_SCHEMES = {
    "fine": {
        "Pedestrian": "person",
        "Car": "car",
        "Van": "van",
        "Truck": "truck",
        "Bus": "bus",
        "Cyclist": "bicycle",
        "Motorcyclist": "motorcycle",
    },
    "fine_merged": {
        "Pedestrian": "person",
        "Car": "car",
        "Van": "car",
        "Truck": "truck",
        "Bus": "bus",
        "Cyclist": "bicycle",
        "Motorcyclist": "motorcycle",
    },
    "person_vehicle": {
        "Pedestrian": "person",
        "Car": "vehicle",
        "Van": "vehicle",
        "Truck": "vehicle",
        "Bus": "vehicle",
    },
}


def categories_for(scheme: str) -> tuple[list[dict], dict[str, int]]:
    """COCO categories and the DAIR type -> category id map for a class scheme."""
    names = list(dict.fromkeys(CLASS_SCHEMES[scheme].values()))
    categories = [
        {"id": i + 1, "name": name, "supercategory": "object", "keypoints": KEYPOINT_NAMES, "skeleton": []}
        for i, name in enumerate(names)
    ]
    return categories, {dair: names.index(name) + 1 for dair, name in CLASS_SCHEMES[scheme].items()}


# Bottom corners in the box frame (x forward along the heading, y to the object's left), in our keypoint order.
FOOTPRINT_LOCAL = np.array([[0.5, 0.5], [0.5, -0.5], [-0.5, -0.5], [-0.5, 0.5]])


def footprint_lidar(label: dict) -> np.ndarray:
    """Return the (4, 3) bottom corners of a DAIR 3D box in the virtual-LiDAR frame, in keypoint order."""
    dims, loc = label["3d_dimensions"], label["3d_location"]
    length, width, height = float(dims["l"]), float(dims["w"]), float(dims["h"])
    yaw = float(label.get("rotation", 0.0))
    c, s = np.cos(yaw), np.sin(yaw)
    local = FOOTPRINT_LOCAL * [length, width]
    xy = local @ np.array([[c, s], [-s, c]]) + [float(loc["x"]), float(loc["y"])]
    z = np.full((4, 1), float(loc["z"]) - height / 2)
    return np.hstack([xy, z])


def lidar_to_camera(calib: dict) -> tuple[np.ndarray, np.ndarray]:
    """Rotation (3, 3) and translation (3,) from the virtual-LiDAR frame to the camera frame."""
    if "Tr_velo_to_cam" in calib:
        matrix = np.asarray(calib["Tr_velo_to_cam"], dtype=float).reshape(3, 4)
        return matrix[:, :3], matrix[:, 3]
    return np.asarray(calib["rotation"], dtype=float).reshape(3, 3), np.asarray(
        calib["translation"], dtype=float
    ).reshape(3)


def annotate(
    label: dict,
    rotation: np.ndarray,
    translation: np.ndarray,
    cam_k: np.ndarray,
    size: tuple[int, int],
    max_corner_ratio: float = 3.0,
):
    """Build the COCO annotation fields for one DAIR object, or return None if it cannot be projected."""
    camera = footprint_lidar(label) @ rotation.T + translation
    if (camera[:, 2] <= 0.1).any():
        return None
    pixels = camera @ cam_k.T
    pixels = pixels[:, :2] / pixels[:, 2:3]

    width, height = size
    inside = (pixels[:, 0] >= 0) & (pixels[:, 0] < width) & (pixels[:, 1] >= 0) & (pixels[:, 1] < height)
    visibility = np.where(inside, 2, 1)
    if int(label.get("occluded_state", 0)) > 0:
        visibility[:] = 1
    else:
        visibility[np.argmax(np.linalg.norm(camera, axis=1))] = 1

    box = label["2d_box"]
    x0, y0, x1, y1 = (float(box[k]) for k in ("xmin", "ymin", "xmax", "ymax"))
    # Corners outside the image and very far from a small visible box (a sliver of a truncated vehicle) cannot be
    # predicted relative to the box: they get v=0 (no position supervision), the box is kept.
    scale = max(np.sqrt(max(x1 - x0, 0.0) * max(y1 - y0, 0.0)), 1.0)
    ratio = np.abs(pixels - [(x0 + x1) / 2, (y0 + y1) / 2]).max(axis=1) / scale
    visibility[~inside & (ratio > max_corner_ratio)] = 0
    keypoints = []
    for (u, v), flag in zip(pixels, visibility, strict=True):
        keypoints += [round(float(u), 2), round(float(v), 2), int(flag)] if flag else [0.0, 0.0, 0]
    return {
        "bbox": [round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)],
        "area": round((x1 - x0) * (y1 - y0), 2),
        "iscrowd": 0,
        "keypoints": keypoints,
        "num_keypoints": int((visibility > 0).sum()),
    }


def place_image(source: Path, target: Path, copy: bool) -> None:
    if target.exists():
        return
    if not copy:
        try:
            os.link(source, target)
            return
        except OSError:
            pass
    shutil.copy2(source, target)


def convert_split(
    root: Path,
    frame_ids: list[str],
    info: dict,
    split_dir: Path,
    copy: bool,
    max_corner_ratio: float,
    stats: Counter,
    categories: list[dict],
    class_map: dict[str, int],
) -> None:
    split_dir.mkdir(parents=True, exist_ok=True)
    images, annotations = [], []
    for frame_id in frame_ids:
        entry = info.get(frame_id)
        if entry is None or not (root / entry["image_path"]).exists():
            stats["frames_missing"] += 1
            continue
        image_path = root / entry["image_path"]
        with Image.open(image_path) as image:
            size = image.size
        rotation, translation = lidar_to_camera(
            json.loads((root / entry["calib_virtuallidar_to_camera_path"]).read_text())
        )
        cam_k = np.asarray(json.loads((root / entry["calib_camera_intrinsic_path"]).read_text())["cam_K"], dtype=float)
        image_id = len(images) + 1
        images.append({"id": image_id, "file_name": image_path.name, "width": size[0], "height": size[1]})
        place_image(image_path, split_dir / image_path.name, copy)

        # The released data_info.json says "label_camera_std_path"; the format README says "label_camera_path".
        label_path = entry.get("label_camera_std_path", entry.get("label_camera_path"))
        for label in json.loads((root / label_path).read_text()):
            category_id = class_map.get(label["type"])
            if category_id is None:
                stats[f"dropped_{label['type']}"] += 1
                continue
            annotation = annotate(label, rotation, translation, cam_k.reshape(3, 3), size, max_corner_ratio)
            if annotation is None:
                stats["dropped_behind_camera"] += 1
                continue
            if annotation["num_keypoints"] < 4:
                stats["objects_with_v0_corners"] += 1
            annotation.update({"id": len(annotations) + 1, "image_id": image_id, "category_id": category_id})
            annotations.append(annotation)
            stats[categories[category_id - 1]["name"]] += 1
    data = {"images": images, "annotations": annotations, "categories": categories}
    (split_dir / "_annotations.coco.json").write_text(json.dumps(data), encoding="utf-8")
    print(f"{split_dir.name}: {len(images)} images, {len(annotations)} objects", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dair_root", type=Path)
    parser.add_argument("split_json", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--limit", type=int, default=None, help="frames per split, for quick tests")
    parser.add_argument("--copy", action="store_true", help="copy images instead of hard-linking them")
    parser.add_argument("--max-corner-ratio", type=float, default=3.0)
    parser.add_argument("--classes", choices=sorted(CLASS_SCHEMES), default="fine")
    args = parser.parse_args()

    split = json.loads(args.split_json.read_text())
    info = {
        Path(entry["image_path"]).stem: entry for entry in json.loads((args.dair_root / "data_info.json").read_text())
    }
    val = sorted(split["val"])
    splits = {"train": sorted(split["train"]), "valid": val[: len(val) // 2], "test": val[len(val) // 2 :]}

    stats: Counter = Counter()
    categories, class_map = categories_for(args.classes)
    for name, frame_ids in splits.items():
        convert_split(
            args.dair_root,
            frame_ids[: args.limit],
            info,
            args.output_dir / name,
            args.copy,
            args.max_corner_ratio,
            stats,
            categories,
            class_map,
        )
    print(dict(sorted(stats.items())))


if __name__ == "__main__":
    main()
