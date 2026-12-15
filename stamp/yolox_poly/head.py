"""YOLOX head with a ground-polygon branch: 4 corners (x, y) + 4 visibility logits per anchor point.

Per anchor the output is ``[box(4), obj(1), cls(C), corners(8), vis(4)]``; the first ``5 + C`` channels are exactly
YOLOX's, so ``yolox.utils.postprocess`` and the COCO box evaluator keep working on them.

Corners are decoded like the box centre: ``xy = (raw + grid) * stride`` (pixels of the network input). The branch has
its own two 3x3 convolutions (like the box branch) so it does not disturb the pretrained box regression.

Loss on the foreground anchors chosen by SimOTA (box-based, unchanged), for corners with ``v > 0``:
- L1 of the corner position divided by ``s``, the side of the box that encloses the object box and its corners
  (so occluded objects with a small box but a big polygon do not dominate),
- OKS loss ``1 - exp(-d^2 / (2 s^2 (2 sigma)^2))`` with ``sigma = 0.05`` (as YOLO-Pose / RF-DETR's OKS sigmas),
- BCE of the visibility logit against ``v == 2``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from yolox.models.network_blocks import BaseConv, DWConv
from yolox.models.yolo_head import YOLOXHead
from yolox.utils import meshgrid

NUM_KP = 4


class YOLOXPolyHead(YOLOXHead):
    def __init__(
        self,
        num_classes,
        width=1.0,
        strides=(8, 16, 32),
        in_channels=(256, 512, 1024),
        act="silu",
        depthwise=False,
        kp_sigma=0.05,
        kp_l1_weight=2.0,
        kp_oks_weight=5.0,
        kp_vis_weight=1.0,
    ):
        super().__init__(num_classes, width, list(strides), list(in_channels), act, depthwise)
        Conv = DWConv if depthwise else BaseConv
        ch = int(256 * width)
        self.kp_convs = nn.ModuleList(
            nn.Sequential(Conv(ch, ch, 3, 1, act=act), Conv(ch, ch, 3, 1, act=act)) for _ in in_channels
        )
        self.kp_preds = nn.ModuleList(nn.Conv2d(ch, 3 * NUM_KP, 1) for _ in in_channels)
        self.kp_sigma = kp_sigma
        self.kp_l1_weight = kp_l1_weight
        self.kp_oks_weight = kp_oks_weight
        self.kp_vis_weight = kp_vis_weight
        self.n_ch = 5 + num_classes + 3 * NUM_KP

    def initialize_biases(self, prior_prob):
        super().initialize_biases(prior_prob)
        for conv in self.kp_preds:
            nn.init.zeros_(conv.weight)
            # corners start at the anchor centre (raw 0.5) and "visible" at p=0.7
            conv.bias.data[: 2 * NUM_KP] = 0.5
            conv.bias.data[2 * NUM_KP :] = 0.85

    # ------------------------------------------------------------------------------------------------- forward
    def forward(self, xin, labels=None, imgs=None):
        outputs, origin_preds, x_shifts, y_shifts, expanded_strides = [], [], [], [], []
        for k, (stride, x) in enumerate(zip(self.strides, xin)):
            x = self.stems[k](x)
            cls_output = self.cls_preds[k](self.cls_convs[k](x))
            reg_feat = self.reg_convs[k](x)
            reg_output = self.reg_preds[k](reg_feat)
            obj_output = self.obj_preds[k](reg_feat)
            kp_output = self.kp_preds[k](self.kp_convs[k](x))
            if self.training:
                output = torch.cat([reg_output, obj_output, cls_output, kp_output], 1)
                output, grid = self.get_output_and_grid(output, k, stride, xin[0].type())
                x_shifts.append(grid[:, :, 0])
                y_shifts.append(grid[:, :, 1])
                expanded_strides.append(torch.full((1, grid.shape[1]), stride).type_as(xin[0]))
                if self.use_l1:
                    b, _, h, w = reg_output.shape
                    origin_preds.append(reg_output.view(b, 1, 4, h, w).permute(0, 1, 3, 4, 2).reshape(b, -1, 4).clone())
            else:
                output = torch.cat(
                    [
                        reg_output,
                        obj_output.sigmoid(),
                        cls_output.sigmoid(),
                        kp_output[:, : 2 * NUM_KP],
                        kp_output[:, 2 * NUM_KP :].sigmoid(),
                    ],
                    1,
                )
            outputs.append(output)

        if self.training:
            return self.get_losses(
                imgs, x_shifts, y_shifts, expanded_strides, labels, torch.cat(outputs, 1), origin_preds,
                dtype=xin[0].dtype,
            )
        self.hw = [x.shape[-2:] for x in outputs]
        outputs = torch.cat([x.flatten(start_dim=2) for x in outputs], dim=2).permute(0, 2, 1)
        return self.decode_outputs(outputs, dtype=xin[0].type()) if self.decode_in_inference else outputs

    def get_output_and_grid(self, output, k, stride, dtype):
        grid = self.grids[k]
        batch_size = output.shape[0]
        hsize, wsize = output.shape[-2:]
        if grid.shape[2:4] != output.shape[2:4]:
            yv, xv = meshgrid([torch.arange(hsize), torch.arange(wsize)])
            grid = torch.stack((xv, yv), 2).view(1, 1, hsize, wsize, 2).type(dtype)
            self.grids[k] = grid
        output = output.view(batch_size, 1, self.n_ch, hsize, wsize)
        output = output.permute(0, 1, 3, 4, 2).reshape(batch_size, hsize * wsize, -1)
        grid = grid.view(1, -1, 2)
        kp0 = 5 + self.num_classes
        output = torch.cat(
            [
                (output[..., :2] + grid) * stride,
                torch.exp(output[..., 2:4]) * stride,
                output[..., 4:kp0],
                ((output[..., kp0 : kp0 + 2 * NUM_KP].reshape(batch_size, -1, NUM_KP, 2) + grid.unsqueeze(2)) * stride)
                .reshape(batch_size, -1, 2 * NUM_KP),
                output[..., kp0 + 2 * NUM_KP :],
            ],
            -1,
        )
        return output, grid

    def decode_outputs(self, outputs, dtype):
        grids, strides = [], []
        for (hsize, wsize), stride in zip(self.hw, self.strides):
            yv, xv = meshgrid([torch.arange(hsize), torch.arange(wsize)])
            grid = torch.stack((xv, yv), 2).view(1, -1, 2)
            grids.append(grid)
            strides.append(torch.full((*grid.shape[:2], 1), stride))
        grids = torch.cat(grids, dim=1).type(dtype)
        strides = torch.cat(strides, dim=1).type(dtype)
        kp0 = 5 + self.num_classes
        b, n = outputs.shape[:2]
        corners = (outputs[..., kp0 : kp0 + 2 * NUM_KP].reshape(b, n, NUM_KP, 2) + grids.unsqueeze(2)) * strides.unsqueeze(2)
        return torch.cat(
            [
                (outputs[..., 0:2] + grids) * strides,
                torch.exp(outputs[..., 2:4]) * strides,
                outputs[..., 4:kp0],
                corners.reshape(b, n, 2 * NUM_KP),
                outputs[..., kp0 + 2 * NUM_KP :],
            ],
            dim=-1,
        )

    # ---------------------------------------------------------------------------------------------------- loss
    def get_losses(self, imgs, x_shifts, y_shifts, expanded_strides, labels, outputs, origin_preds, dtype):
        """YOLOX losses on the first ``5 + C`` channels plus the corner losses. Returns 9 values."""
        kp0 = 5 + self.num_classes
        det_outputs = outputs[..., :kp0]
        kp_xy = outputs[..., kp0 : kp0 + 2 * NUM_KP]
        kp_vis = outputs[..., kp0 + 2 * NUM_KP :]

        # Run the stock YOLOX assignment/loss and keep the per-image matches for the corner targets.
        self._matches = {}
        loss, iou_loss, conf_loss, cls_loss, l1_loss, num_fg_ratio = super().get_losses(
            imgs, x_shifts, y_shifts, expanded_strides, labels[..., :5], det_outputs, origin_preds, dtype
        )

        pred_xy, pred_vis, gt_xy, gt_v, gt_scale = [], [], [], [], []
        for batch_idx, (fg_mask, matched_gt_inds) in sorted(self._matches.items()):
            gt = labels[batch_idx, matched_gt_inds]  # (F, 17)
            pred_xy.append(kp_xy[batch_idx][fg_mask])
            pred_vis.append(kp_vis[batch_idx][fg_mask])
            gt_xy.append(gt[:, 5 : 5 + 2 * NUM_KP])
            gt_v.append(gt[:, 5 + 2 * NUM_KP :])
            gt_scale.append(self._object_scale(gt))
        num_fg = max(sum(len(p) for p in pred_xy), 1)
        if pred_xy:
            pred_xy = torch.cat(pred_xy).float().view(-1, NUM_KP, 2)
            pred_vis = torch.cat(pred_vis).float()
            gt_xy = torch.cat(gt_xy).float().view(-1, NUM_KP, 2)
            gt_v = torch.cat(gt_v).float()
            scale = torch.cat(gt_scale).float().clamp(min=4.0)  # (F,)
            labelled = (gt_v > 0).float()
            n_lab = labelled.sum(1).clamp(min=1)
            d = pred_xy - gt_xy
            l1 = (d.abs().sum(-1) / scale[:, None] * labelled).sum(1) / n_lab
            d2 = (d**2).sum(-1)
            oks = torch.exp(-d2 / (2 * scale[:, None] ** 2 * (2 * self.kp_sigma) ** 2))
            oks_loss = ((1 - oks) * labelled).sum(1) / n_lab
            vis = (F.binary_cross_entropy_with_logits(pred_vis, (gt_v == 2).float(), reduction="none") * labelled).sum(1) / n_lab
            kp_l1 = self.kp_l1_weight * l1.sum() / num_fg
            kp_oks = self.kp_oks_weight * oks_loss.sum() / num_fg
            kp_vis_loss = self.kp_vis_weight * vis.sum() / num_fg
        else:
            kp_l1 = kp_oks = kp_vis_loss = outputs.sum() * 0.0
        total = loss + kp_l1 + kp_oks + kp_vis_loss
        return total, iou_loss, conf_loss, cls_loss, l1_loss, kp_l1, kp_oks, kp_vis_loss, num_fg_ratio

    @staticmethod
    def _object_scale(gt: torch.Tensor) -> torch.Tensor:
        """sqrt of the area of the box enclosing the object box and its labelled corners (network-input pixels)."""
        cx, cy, w, h = gt[:, 1], gt[:, 2], gt[:, 3], gt[:, 4]
        xy = gt[:, 5 : 5 + 2 * NUM_KP].view(-1, NUM_KP, 2)
        labelled = gt[:, 5 + 2 * NUM_KP :] > 0
        big = torch.finfo(xy.dtype).max
        x0 = torch.minimum(cx - w / 2, torch.where(labelled, xy[..., 0], big).min(1).values)
        y0 = torch.minimum(cy - h / 2, torch.where(labelled, xy[..., 1], big).min(1).values)
        x1 = torch.maximum(cx + w / 2, torch.where(labelled, xy[..., 0], -big).max(1).values)
        y1 = torch.maximum(cy + h / 2, torch.where(labelled, xy[..., 1], -big).max(1).values)
        return ((x1 - x0) * (y1 - y0)).clamp(min=0).sqrt()

    def get_assignments(self, batch_idx, num_gt, *args, **kwargs):
        result = super().get_assignments(batch_idx, num_gt, *args, **kwargs)
        _, fg_mask, _, matched_gt_inds, _ = result
        # keyed by image: images without objects never get here, and the CPU retry after an OOM overwrites
        self._matches[batch_idx] = (fg_mask.clone(), matched_gt_inds.clone())
        return result
