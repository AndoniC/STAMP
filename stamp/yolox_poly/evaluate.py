"""COCO box AP and polygon (keypoint OKS) AP, for the YOLOX trainer and for comparing with RF-DETR.

Polygon AP = COCO keypoint AP with 4 keypoints, sigma 0.05 each, and up to 100 detections per image (pycocotools
keypoint default is 20, too few for DAIR's ~23 objects per image). Both APs average ``precision`` over IoU/OKS
thresholds 0.50:0.95, all recall points and all categories, area "all".
"""

from __future__ import annotations

import contextlib
import sys
import io

import numpy as np
import torch
from loguru import logger
from pycocotools.cocoeval import COCOeval
from tqdm import tqdm

from .predict import NUM_KP, postprocess

KP_SIGMA = 0.05


def _ap(evaluation: COCOeval) -> tuple[float, float]:
    precision = evaluation.eval["precision"][:, :, :, 0, -1]  # [T, R, K]
    all_t = precision[precision > -1]
    at50 = precision[0][precision[0] > -1]
    return (float(all_t.mean()) if all_t.size else 0.0, float(at50.mean()) if at50.size else 0.0)


def coco_poly_ap(coco_gt, results: list[dict], image_ids=None) -> dict[str, float]:
    """``results``: COCO detections with ``bbox`` (xywh), ``score``, ``category_id`` and ``keypoints`` [x,y,v]*4."""
    if not results:
        return {"box_ap": 0.0, "box_ap50": 0.0, "poly_ap": 0.0, "poly_ap50": 0.0}
    out = {}
    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(results)
        for iou_type, name in (("bbox", "box"), ("keypoints", "poly")):
            evaluation = COCOeval(coco_gt, coco_dt, iou_type)
            if image_ids is not None:
                evaluation.params.imgIds = list(image_ids)
            if iou_type == "keypoints":
                evaluation.params.kpt_oks_sigmas = np.full(NUM_KP, KP_SIGMA)
                evaluation.params.maxDets = [100]
            evaluation.evaluate()
            evaluation.accumulate()
            out[f"{name}_ap"], out[f"{name}_ap50"] = _ap(evaluation)
    return out


class PolyEvaluator:
    """Drop-in for ``yolox.evaluators.COCOEvaluator`` used by ``yolox.core.Trainer``; returns the polygon AP first."""

    def __init__(self, dataloader, img_size, confthre, nmsthre, num_classes):
        self.dataloader = dataloader
        self.img_size = img_size
        self.confthre = confthre
        self.nmsthre = nmsthre
        self.num_classes = num_classes

    @torch.no_grad()
    def evaluate(self, model, distributed=False, half=False, return_outputs=False, **_):
        dataset = self.dataloader.dataset
        model = model.eval()
        tensor_type = torch.cuda.HalfTensor if half else torch.cuda.FloatTensor
        results, ids = [], []
        for imgs, _, info_imgs, img_ids in tqdm(self.dataloader, desc="eval", leave=False, disable=not sys.stderr.isatty()):
            outputs = postprocess(model(imgs.type(tensor_type)).float(), self.num_classes, self.confthre, self.nmsthre)
            for out, h, w, img_id in zip(outputs, info_imgs[0], info_imgs[1], img_ids):
                img_id = int(img_id)
                ids.append(img_id)
                if out is None or not len(out):
                    continue
                r = min(self.img_size[0] / float(h), self.img_size[1] / float(w))
                out = out.cpu().numpy()
                boxes = out[:, :4] / r
                corners = out[:, 6 : 6 + 2 * NUM_KP].reshape(-1, NUM_KP, 2) / r
                for box, score, cls, kp in zip(boxes, out[:, 4], out[:, 5], corners):
                    results.append(
                        {
                            "image_id": img_id,
                            "category_id": dataset.class_ids[int(cls)],
                            "bbox": [float(box[0]), float(box[1]), float(box[2] - box[0]), float(box[3] - box[1])],
                            "score": float(score),
                            "keypoints": np.column_stack([kp, np.ones(NUM_KP)]).reshape(-1).tolist(),
                        }
                    )
        metrics = coco_poly_ap(dataset.coco, results, ids)
        self.last_metrics = metrics
        summary = (
            f"polygon AP50:95 {metrics['poly_ap']:.4f}  AP50 {metrics['poly_ap50']:.4f} | "
            f"box AP50:95 {metrics['box_ap']:.4f}  AP50 {metrics['box_ap50']:.4f} | {len(results)} detections"
        )
        logger.info(summary)
        model.train()
        result = (metrics["poly_ap"], metrics["poly_ap50"], summary)
        return (result, {}) if return_outputs else result
