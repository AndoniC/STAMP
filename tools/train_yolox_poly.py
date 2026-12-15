"""Train YOLOX with a ground-polygon head (box + 4 footprint corners) on a COCO keypoints dataset.

Usage:
    python train_yolox_poly.py DATASET_DIR OUTPUT_DIR [--size s] [--input 576x1024] [--epochs 100] [--batch-size 8]
                               [--workers 4] [--fp16] [--cache disk|ram] [--pretrained yolox_s.pth] [--resume]
                               [--eval-interval 5] [--no-aug-epochs 15] [--warmup-epochs 3] [--max-iters N]

DATASET_DIR has ``train/``, ``valid/`` (and ``test/``) with ``_annotations.coco.json`` (Roboflow layout, the same as
train_poly.py). OUTPUT_DIR receives YOLOX's ``train_log.txt``, ``latest_ckpt.pth``, ``best_ckpt.pth`` (best polygon AP
on valid), ``last_epoch_ckpt.pth``, ``metrics.csv`` (one row per evaluation) and tensorboard events.

The model and its losses are in ``stamp/yolox_poly/`` (see docs/yolox_poly.md). The installed YOLOX is not modified.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from argparse import Namespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: the embedded Python ignores PYTHONPATH

import torch
from loguru import logger
from yolox.core import Trainer
from yolox.utils import save_checkpoint

from stamp.yolox_poly.exp import PolyExp


class PolyTrainer(Trainer):
    def train_one_iter(self):
        # Same as Trainer.train_one_iter, but targets stay float32: in fp16 a corner at x ~ 1000 px is rounded to
        # 0.5-1 px, too coarse for a corner error of a few pixels. Autocast still runs the network in fp16.
        iter_start_time = time.time()
        inps, targets = self.prefetcher.next()
        inps = inps.to(self.data_type)
        targets = targets.float()
        targets.requires_grad = False
        inps, targets = self.exp.preprocess(inps, targets, self.input_size)
        data_end_time = time.time()
        with torch.cuda.amp.autocast(enabled=self.amp_training):
            outputs = self.model(inps, targets)
        loss = outputs["total_loss"]
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at epoch {self.epoch + 1}, iter {self.iter + 1}: {outputs}")
        self.optimizer.zero_grad()
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        if self.use_model_ema:
            self.ema_model.update(self.model)
        lr = self.lr_scheduler.update_lr(self.progress_in_iter + 1)
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr
        self.meter.update(
            iter_time=time.time() - iter_start_time, data_time=data_end_time - iter_start_time, lr=lr, **outputs
        )
        if self.args.max_iters and self.progress_in_iter + 1 >= self.args.max_iters:
            raise KeyboardInterrupt  # quick smoke test

    def save_ckpt(self, ckpt_name, update_best_ckpt=False, ap=None):
        if self.rank != 0:
            return
        model = self.ema_model.ema if self.use_model_ema else self.model
        state = {
            "start_epoch": self.epoch + 1,
            "model": model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "best_ap": self.best_ap,
            "curr_ap": ap,
            "poly_meta": {
                "class_names": self.exp.class_names,
                "input_hw": list(self.exp.test_size),
                "size": self.exp.size,
                "num_keypoints": 4,
                "keypoint_names": ["front_left", "front_right", "rear_right", "rear_left"],
                "preprocess": "BGR, letterbox top-left, pad 114, 0-255 float, no normalization",
            },
        }
        save_checkpoint(state, update_best_ckpt, self.file_name, ckpt_name)
        logger.info(f"checkpoint {ckpt_name}" + (" (best)" if update_best_ckpt else ""))

    def evaluate_and_save_model(self):
        super().evaluate_and_save_model()
        if self.rank != 0:
            return
        summary = getattr(self.evaluator, "last_metrics", None) or {}
        path = Path(self.file_name) / "metrics.csv"
        new = not path.exists()
        with path.open("a", newline="") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(["epoch", "poly_ap", "poly_ap50", "box_ap", "box_ap50", "best_poly_ap", "time"])
            writer.writerow(
                [
                    self.epoch + 1,
                    *(round(summary.get(k, float("nan")), 4) for k in ("poly_ap", "poly_ap50", "box_ap", "box_ap50")),
                    round(self.best_ap, 4),
                    time.strftime("%Y-%m-%d %H:%M:%S"),
                ]
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--size", default="s", choices=["nano", "tiny", "s", "m", "l"])
    parser.add_argument("--input", default="576x1024", help="HxW, multiples of 32 (default 576x1024 = 16:9)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--fp16", action="store_true", help="mixed precision")
    parser.add_argument("--cache", choices=["ram", "disk"], default=None, help="cache resized train images")
    parser.add_argument("--pretrained", default=None, help="COCO YOLOX weights (e.g. yolox_s.pth)")
    parser.add_argument("--resume", action="store_true", help="continue from OUTPUT_DIR/latest_ckpt.pth")
    parser.add_argument("--eval-interval", type=int, default=5)
    parser.add_argument("--no-aug-epochs", type=int, default=15)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--multiscale", type=int, default=5, help="+-N*32 px of random input size (0 = off)")
    parser.add_argument("--max-iters", type=int, default=0, help="stop after N iterations (smoke test)")
    args = parser.parse_args()

    h, w = (int(v) for v in args.input.lower().split("x"))
    exp = PolyExp(args.dataset_dir, args.output_dir.parent, args.size, (h, w))
    exp.max_epoch = args.epochs
    exp.data_num_workers = args.workers
    exp.eval_interval = args.eval_interval
    exp.no_aug_epochs = args.no_aug_epochs
    exp.warmup_epochs = args.warmup_epochs
    exp.multiscale_range = args.multiscale
    if args.pretrained and not args.resume:
        if not Path(args.pretrained).is_file():
            raise SystemExit(f"not found: {args.pretrained}")
        exp.pretrained = args.pretrained

    trainer_args = Namespace(
        experiment_name=args.output_dir.name,
        batch_size=args.batch_size,
        fp16=args.fp16,
        cache=args.cache,
        occupy=False,
        logger="tensorboard",
        resume=args.resume,
        ckpt=None,
        start_epoch=None,
        exp_file=None,
        max_iters=args.max_iters,
    )
    torch.backends.cudnn.benchmark = True
    trainer = PolyTrainer(exp, trainer_args)
    try:
        trainer.train()
    except KeyboardInterrupt:
        if not args.max_iters:
            raise
        logger.info(f"smoke test: stopped after {args.max_iters} iterations")


if __name__ == "__main__":
    main()
