"""YOLOX-Poly model: YOLOX (PAFPN backbone) + ``YOLOXPolyHead``, plus loading of the COCO-pretrained YOLOX weights."""

from __future__ import annotations

import torch
import torch.nn as nn
from loguru import logger
from yolox.models import YOLOPAFPN, YOLOX

from .head import YOLOXPolyHead

# YOLOX size presets (depth, width) — same as the official exps.
SIZES = {"nano": (0.33, 0.25), "tiny": (0.33, 0.375), "s": (0.33, 0.50), "m": (0.67, 0.75), "l": (1.0, 1.0)}
# COCO-80 class index (YOLOX order) used to initialise each of our classes' classifier row.
COCO_INDEX = {"person": 0, "bicycle": 1, "car": 2, "motorcycle": 3, "bus": 5, "truck": 7, "van": 2}


class YOLOXPoly(YOLOX):
    def forward(self, x, targets=None):
        fpn_outs = self.backbone(x)
        if not self.training:
            return self.head(fpn_outs)
        assert targets is not None
        loss, iou_loss, conf_loss, cls_loss, l1_loss, kp_l1, kp_oks, kp_vis, num_fg = self.head(fpn_outs, targets, x)
        return {
            "total_loss": loss,
            "iou_loss": iou_loss,
            "l1_loss": l1_loss,
            "conf_loss": conf_loss,
            "cls_loss": cls_loss,
            "kp_l1_loss": kp_l1,
            "kp_oks_loss": kp_oks,
            "kp_vis_loss": kp_vis,
            "num_fg": num_fg,
        }


def build_model(num_classes: int, size: str = "s", act: str = "silu") -> YOLOXPoly:
    depth, width = SIZES[size]
    in_channels = [256, 512, 1024]
    backbone = YOLOPAFPN(depth, width, in_channels=in_channels, act=act)
    head = YOLOXPolyHead(num_classes, width, in_channels=in_channels, act=act)
    model = YOLOXPoly(backbone, head)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eps = 1e-3
            m.momentum = 0.03
    model.head.initialize_biases(1e-2)
    return model


def load_coco_pretrained(model: YOLOXPoly, path: str, class_names: list[str]) -> None:
    """Load the official COCO YOLOX weights; each class row of ``cls_preds`` starts from the matching COCO class."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    state = state.get("model", state)
    own = model.state_dict()
    loaded, skipped = 0, []
    for key, value in state.items():
        if key not in own:
            skipped.append(key)
            continue
        if key.startswith("head.cls_preds.") and value.shape != own[key].shape:
            rows = [COCO_INDEX.get(name) for name in class_names]
            new = own[key].clone()
            for i, row in enumerate(rows):
                if row is not None:
                    new[i] = value[row]
            own[key] = new
            loaded += 1
        elif value.shape == own[key].shape:
            own[key] = value
            loaded += 1
        else:
            skipped.append(key)
    model.load_state_dict(own)
    new_keys = [k for k in own if k not in state]
    logger.info(
        f"COCO pretrained {path}: {loaded} tensors loaded, {len(skipped)} skipped, "
        f"{len(new_keys)} new (corner branch), classes from COCO: "
        + ", ".join(f"{n}<-{COCO_INDEX.get(n)}" for n in class_names)
    )
