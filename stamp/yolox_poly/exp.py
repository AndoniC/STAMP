"""YOLOX experiment (``yolox.exp.Exp``) for the ground-polygon model on a Roboflow-style COCO keypoints dataset."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.distributed as dist
from yolox.exp import Exp

from .data import PolyCOCODataset, PolyMosaicDetection, PolyTrainTransform


class PolyExp(Exp):
    def __init__(self, data_dir: str, output_dir: str, size: str = "s", input_hw=(576, 1024)):
        super().__init__()
        from .model import SIZES

        self.size = size
        self.depth, self.width = SIZES[size]
        self.data_dir = str(data_dir)
        self.output_dir = str(output_dir)
        self.exp_name = "yolox_poly"
        import contextlib
        import io

        from pycocotools.coco import COCO

        with contextlib.redirect_stdout(io.StringIO()):
            coco = COCO(str(Path(data_dir) / "train" / "_annotations.coco.json"))
        self.class_names = [c["name"] for c in coco.loadCats(sorted(coco.getCatIds()))]
        self.num_classes = len(self.class_names)
        self.input_size = tuple(input_hw)
        self.test_size = tuple(input_hw)
        self.pretrained = None  # COCO YOLOX weights, loaded in get_model
        self.data_num_workers = 4
        self.eval_interval = 5
        self.print_interval = 50
        self.test_conf = 0.01
        self.nmsthre = 0.65
        self.save_history_ckpt = False

    def get_model(self):
        from .model import build_model, load_coco_pretrained

        if getattr(self, "model", None) is None:
            self.model = build_model(self.num_classes, self.size, self.act)
            if self.pretrained:
                load_coco_pretrained(self.model, self.pretrained, self.class_names)
        self.model.train()
        return self.model

    def get_dataset(self, cache: bool = False, cache_type: str = "ram"):
        return PolyCOCODataset(
            Path(self.data_dir) / "train",
            img_size=self.input_size,
            preproc=PolyTrainTransform(max_labels=150, flip_prob=self.flip_prob, hsv_prob=self.hsv_prob),
            cache=cache,
            cache_type=cache_type,
        )

    def get_data_loader(self, batch_size, is_distributed, no_aug=False, cache_img: str = None):
        from yolox.data import DataLoader, InfiniteSampler, YoloBatchSampler, worker_init_reset_seed

        if self.dataset is None:
            self.dataset = self.get_dataset(cache=cache_img is not None, cache_type=cache_img or "ram")
        self.dataset = PolyMosaicDetection(
            dataset=self.dataset,
            mosaic=not no_aug,
            img_size=self.input_size,
            preproc=PolyTrainTransform(max_labels=300, flip_prob=self.flip_prob, hsv_prob=self.hsv_prob),
            degrees=self.degrees,
            translate=self.translate,
            mosaic_scale=self.mosaic_scale,
            mixup_scale=self.mixup_scale,
            shear=self.shear,
            enable_mixup=self.enable_mixup,
            mosaic_prob=self.mosaic_prob,
            mixup_prob=self.mixup_prob,
        )
        if is_distributed:
            batch_size = batch_size // dist.get_world_size()
        sampler = InfiniteSampler(len(self.dataset), seed=self.seed if self.seed else 0)
        batch_sampler = YoloBatchSampler(sampler=sampler, batch_size=batch_size, drop_last=False, mosaic=not no_aug)
        kwargs = {"num_workers": self.data_num_workers, "pin_memory": True, "batch_sampler": batch_sampler}
        if self.data_num_workers:
            kwargs["worker_init_fn"] = worker_init_reset_seed
            kwargs["persistent_workers"] = True
        return DataLoader(self.dataset, **kwargs)

    def preprocess(self, inputs, targets, tsize):
        """Multiscale resize: targets are ``[cls, cx, cy, w, h, x0, y0, .., x3, y3, v0..v3]``."""
        scale_y = tsize[0] / self.input_size[0]
        scale_x = tsize[1] / self.input_size[1]
        if scale_x != 1 or scale_y != 1:
            inputs = torch.nn.functional.interpolate(inputs, size=tsize, mode="bilinear", align_corners=False)
            targets[..., 1:13:2] = targets[..., 1:13:2] * scale_x
            targets[..., 2:13:2] = targets[..., 2:13:2] * scale_y
        return inputs, targets

    def get_eval_dataset(self, split: str = "valid", **kwargs):
        from yolox.data import ValTransform

        return PolyCOCODataset(Path(self.data_dir) / split, img_size=self.test_size, preproc=ValTransform(legacy=False))

    def get_eval_loader(self, batch_size, is_distributed, split: str = "valid", **kwargs):
        dataset = self.get_eval_dataset(split)
        sampler = torch.utils.data.SequentialSampler(dataset)
        return torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, sampler=sampler, num_workers=min(2, self.data_num_workers), pin_memory=True
        )

    def get_evaluator(self, batch_size, is_distributed, testdev=False, legacy=False, split: str = "valid"):
        from .evaluate import PolyEvaluator

        return PolyEvaluator(
            dataloader=self.get_eval_loader(batch_size, is_distributed, split=split),
            img_size=self.test_size,
            confthre=self.test_conf,
            nmsthre=self.nmsthre,
            num_classes=self.num_classes,
        )
