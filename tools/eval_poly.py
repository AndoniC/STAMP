"""Measure footprint corner errors of an RFDETRPoly model (.pth, .onnx or .trt) on a COCO keypoints split.

Usage:
    python eval_poly.py MODEL SPLIT_DIR [--threshold 0.3] [--sigma 0.05] [--limit N] [--quiet] [--per-class] [--ap]
                        [--nms IOU] [--contain 0.9] [--merge van=car,motorcycle=bicycle] [--resolution 768]

MODEL is a checkpoint or an artifact written by export_poly.py; all run through ``RFDETRInference``. A YOLOX-Poly
checkpoint (train_yolox_poly.py) is detected and run through ``yolox_poly.predict.YOLOXPolyPredictor`` instead
(``--yolox-input HxW`` and ``--fp16`` apply to it). YOLOX output already has its own class-aware NMS (IoU 0.65).

Each annotation is matched to the prediction with the highest box IoU (>= 0.5). For matched objects it reports the
mean corner error in pixels, the error split into visible (``v=2``) and estimated (``v=1``) corners, a per-object OKS
with a single ``sigma``, and how many polygons fit better rotated 180 degrees (front <-> rear) or mirrored
(left <-> right) than in the annotated order.

--per-class adds the same figures per annotated category, plus how often the matched prediction has the right class.
--ap adds COCO box AP per category (pycocotools); predictions are then kept down to a 0.001 score for the AP, while
every other figure still uses --threshold.
--nms applies the class-agnostic NMS of video_poly.py / predict_poly.py (default: none, the raw model output).
--merge evaluates with merged classes: predictions and annotations of each ORIGIN class count as DESTINATION.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: the embedded Python ignores PYTHONPATH

from rfdetr.inference import RFDETRInference

from stamp.postprocess import merge_classes, merge_ids, parse_merge, suppress

ROT180 = [2, 3, 0, 1]
MIRROR = [1, 0, 3, 2]


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two ``xyxy`` boxes."""
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / (union + 1e-9)


def coco_box_ap(data: dict, detections: list[dict]) -> dict[int, tuple[float, float]]:
    """COCO box AP@[.5:.95] and AP@.5 per category id."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    if not detections:
        return {}
    with contextlib.redirect_stdout(io.StringIO()):
        ground_truth = COCO()
        ground_truth.dataset = {
            "images": data["images"],
            "annotations": [
                {**a, "iscrowd": a.get("iscrowd", 0)} for a in data["annotations"]
            ],
            "categories": data["categories"],
        }
        ground_truth.createIndex()
        evaluation = COCOeval(ground_truth, ground_truth.loadRes(detections), "bbox")
        evaluation.params.imgIds = [image["id"] for image in data["images"]]
        evaluation.evaluate()
        evaluation.accumulate()
    precision = evaluation.eval[
        "precision"
    ]  # [iou threshold, recall, category, area range, max dets]
    result = {}
    for k, category_id in enumerate(evaluation.params.catIds):
        all_ious = precision[:, :, k, 0, -1]
        at50 = precision[0, :, k, 0, -1]
        all_ious, at50 = all_ious[all_ious > -1], at50[at50 > -1]
        result[category_id] = (
            float(all_ious.mean()) if all_ious.size else float("nan"),
            float(at50.mean()) if at50.size else float("nan"),
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", help=".pth checkpoint, .onnx or .trt")
    parser.add_argument("split_dir", type=Path)
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--sigma", type=float, default=0.05)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--quiet", action="store_true", help="do not list every swapped polygon"
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="auto, cpu, cuda:0 (ONNX: auto = CUDA if available)",
    )
    parser.add_argument(
        "--per-class",
        action="store_true",
        help="break the figures down by annotated category",
    )
    parser.add_argument(
        "--ap", action="store_true", help="COCO box AP per category (pycocotools)"
    )
    parser.add_argument(
        "--nms", type=float, default=None, help="class-agnostic NMS IoU (default: none)"
    )
    parser.add_argument(
        "--contain",
        type=float,
        default=None,
        help="with --nms: drop same-class boxes this much inside",
    )
    parser.add_argument(
        "--merge", default=None, help="merge classes, e.g. van=car,motorcycle=bicycle"
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=None,
        help=".pth only: run at this input size instead of the trained one",
    )
    parser.add_argument("--yolox-input", default=None, help="YOLOX-Poly: input HxW (default: the trained one)")
    parser.add_argument("--fp16", action="store_true", help="YOLOX-Poly .pth: run in FP16")
    args = parser.parse_args()

    from stamp.yolox_poly.predict import is_yolox_checkpoint

    if is_yolox_checkpoint(args.model):
        # YOLOX-Poly checkpoint (train_yolox_poly.py): same predict() interface as RFDETRInference.
        from stamp.yolox_poly.predict import YOLOXPolyPredictor

        input_hw = None
        if args.resolution:
            raise SystemExit("--resolution does not apply to YOLOX: use --yolox-input HxW")
        if args.yolox_input:
            input_hw = tuple(int(v) for v in args.yolox_input.lower().split("x"))
        model = YOLOXPolyPredictor(args.model, device=args.device, fp16=args.fp16, input_hw=input_hw)
        print(f"YOLOX-Poly, input {model.input_hw}, {'fp16' if args.fp16 else 'fp32'}")
    elif args.resolution:
        if Path(args.model).suffix.lower() not in {".pth", ".pt", ".ckpt"}:
            raise SystemExit(
                "--resolution only applies to a PyTorch checkpoint; an ONNX/TensorRT model has a fixed input size"
            )
        from rfdetr import from_checkpoint

        native = from_checkpoint(
            args.model,
            resolution=args.resolution,
            **({} if args.device == "auto" else {"device": args.device}),
        )
        model = RFDETRInference(native)
        print(f"resolution: {args.resolution}")
    else:
        model = RFDETRInference(args.model, device=args.device)
    data = json.loads(
        (args.split_dir / "_annotations.coco.json").read_text(encoding="utf-8")
    )
    category_names = {
        category["id"]: category["name"] for category in data["categories"]
    }
    name_to_category = {
        name: category_id for category_id, name in category_names.items()
    }
    # Predicted class ids index model.class_names; the split's category ids may start anywhere: match by name.
    class_to_category = {
        i: name_to_category.get(name, -1) for i, name in enumerate(model.class_names)
    }
    merge = parse_merge(args.merge)
    lookup = merge_ids(list(model.class_names), merge) if merge else None
    if merge:
        # Annotations of a merged class count as its destination; the merged category leaves the tables.
        remap = {
            cid: name_to_category[merge.get(name, name)]
            for cid, name in category_names.items()
        }
        data = {
            **data,
            "annotations": [
                {**a, "category_id": remap[a["category_id"]]}
                for a in data["annotations"]
            ],
            "categories": [c for c in data["categories"] if c["name"] not in merge],
        }
        category_names = {
            cid: name for cid, name in category_names.items() if name not in merge
        }
        print("merge: " + ", ".join(f"{a} -> {b}" for a, b in merge.items()))
    if args.nms is not None:
        print(
            f"nms: class-agnostic IoU {args.nms}, same-class containment {args.contain}"
        )
    per_class = {
        category_id: {
            "total": 0,
            "errors": [],
            "oks": [],
            "right_class": [],
            "swaps": [],
        }
        for category_id in category_names
    }
    detections_json: list[dict] = []
    predict_threshold = min(args.threshold, 0.001) if args.ap else args.threshold

    by_image: dict[int, list[dict]] = {}
    for annotation in data["annotations"]:
        by_image.setdefault(annotation["image_id"], []).append(annotation)

    images = data["images"][: args.limit]
    if args.limit:
        kept = {image["id"] for image in images}
        data = {
            **data,
            "images": images,
            "annotations": [a for a in data["annotations"] if a["image_id"] in kept],
        }

    total = 0
    errors, oks, visible_errors, estimated_errors = [], [], [], []
    swaps = {"rot180": 0, "mirror": 0}
    for image in images:
        prediction = model.predict(
            Image.open(args.split_dir / image["file_name"]).convert("RGB"),
            threshold=predict_threshold,
            include_source_image=False,
        )
        if lookup is not None:
            prediction = merge_classes(prediction, lookup)
        prediction = suppress(prediction, args.nms, args.contain)
        if args.ap:
            for box, score, class_id in zip(
                prediction.data["xyxy"],
                prediction.detection_confidence,
                prediction.class_id,
                strict=True,
            ):
                detections_json.append(
                    {
                        "image_id": image["id"],
                        "category_id": class_to_category[int(class_id)],
                        "bbox": [
                            float(box[0]),
                            float(box[1]),
                            float(box[2] - box[0]),
                            float(box[3] - box[1]),
                        ],
                        "score": float(score),
                    }
                )
            prediction = prediction[prediction.detection_confidence >= args.threshold]
        boxes = prediction.data["xyxy"]
        for annotation in by_image.get(image["id"], []):
            total += 1
            stats = per_class[annotation["category_id"]]
            stats["total"] += 1
            if len(boxes) == 0:
                continue
            x, y, w, h = annotation["bbox"]
            ious = [box_iou(np.array([x, y, x + w, y + h]), box) for box in boxes]
            j = int(np.argmax(ious))
            if ious[j] < 0.5:
                continue
            gt = np.asarray(annotation["keypoints"], dtype=float).reshape(-1, 3)
            labelled = gt[:, 2] > 0
            distance = np.linalg.norm(gt[:, :2] - prediction.xy[j], axis=1)
            errors.append(distance[labelled].mean())
            visible_errors.extend(distance[gt[:, 2] == 2])
            estimated_errors.extend(distance[gt[:, 2] == 1])
            oks.append(
                np.exp(
                    -(distance[labelled] ** 2)
                    / (2 * annotation["area"] * (2 * args.sigma) ** 2)
                ).mean()
            )
            stats["errors"].append(errors[-1])
            stats["oks"].append(oks[-1])
            stats["right_class"].append(
                class_to_category[int(prediction.class_id[j])]
                == annotation["category_id"]
            )

            alternatives = {
                name: np.linalg.norm(gt[order, :2] - prediction.xy[j], axis=1).mean()
                for name, order in (("rot180", ROT180), ("mirror", MIRROR))
            }
            name, best = min(alternatives.items(), key=lambda item: item[1])
            swapped = bool(best < distance.mean() and distance.mean() > 5)
            stats["swaps"].append(swapped)
            if swapped:
                swaps[name] += 1
                if not args.quiet:
                    print(
                        f"{image['file_name']}: {name} cat={annotation['category_id']} "
                        f"{distance.mean():.1f} px -> {best:.1f} px"
                    )

    errors, oks = np.array(errors), np.array(oks)
    if len(errors) == 0:
        print(f"matched 0 / {total}")
        return
    print(f"matched {len(errors)} / {total}")
    print(f"corner error px: mean {errors.mean():.2f}  median {np.median(errors):.2f}")
    for label, values in (
        ("visible (v=2)", visible_errors),
        ("estimated (v=1)", estimated_errors),
    ):
        if values:
            print(
                f"  {label}: mean {np.mean(values):.2f}  median {np.median(values):.2f}  n={len(values)}"
            )
    print(
        f"OKS (sigma {args.sigma}): mean {oks.mean():.3f}  >0.5 {np.mean(oks > 0.5):.3f}  >0.75 {np.mean(oks > 0.75):.3f}"
    )
    print(
        f"swaps: rot180 {swaps['rot180']}  mirror {swaps['mirror']}  ({sum(swaps.values()) / len(errors):.1%} of matched)"
    )

    box_ap = coco_box_ap(data, detections_json) if args.ap else {}
    if not (args.per_class or args.ap):
        return
    print()
    header = f"{'class':<12}{'GT':>7}{'matched':>9}{'class ok':>10}{'median px':>11}{'OKS':>7}{'swaps':>7}"
    print(header + (f"{'AP50:95':>9}{'AP50':>7}" if box_ap else ""))
    for category_id, name in category_names.items():
        stats = per_class[category_id]
        n, m = stats["total"], len(stats["errors"])
        if n == 0:
            continue
        row = f"{name:<12}{n:>7}{m / n:>9.1%}"
        if m:
            row += (
                f"{np.mean(stats['right_class']):>10.1%}{np.median(stats['errors']):>11.2f}"
                f"{np.mean(stats['oks']):>7.3f}{np.mean(stats['swaps']):>7.1%}"
            )
        else:
            row += f"{'-':>10}{'-':>11}{'-':>7}{'-':>7}"
        if box_ap:
            ap, ap50 = box_ap.get(category_id, (float("nan"), float("nan")))
            row += f"{ap:>9.3f}{ap50:>7.3f}"
        print(row)
    if box_ap:
        aps = np.array(list(box_ap.values()))
        print(
            f"{'mean':<12}{'':>51}{np.nanmean(aps[:, 0]):>9.3f}{np.nanmean(aps[:, 1]):>7.3f}"
        )


if __name__ == "__main__":
    main()
