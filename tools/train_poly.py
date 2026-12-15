"""Train RFDETRPoly (bbox + 4-point ground-footprint polygon) on a Roboflow COCO keypoint dataset.

Usage:
    python train_poly.py DATASET_DIR OUTPUT_DIR [--epochs 20 --batch-size 2 --grad-accum 4 --lr 1e-4]
    python train_poly.py DATASET_DIR OUTPUT_DIR --resume [CHECKPOINT]   # continue a stopped run
    python train_poly.py DATASET_DIR OUTPUT_DIR --lr-drop 20 --epochs 25   # LR / 10 from epoch 21 on
    python train_poly.py DATASET_DIR OUTPUT_DIR --size nano   # RF-DETR Nano + polygon head (384 px)

--size picks the architecture (default ``poly``, the original RFDETRPoly):

    poly    RFDETRPoly        keypoint preview architecture, 576 px, patch 12, 4 decoder layers, starts from the
                              keypoint preview weights (its keypoint head is reused)
    nano    RFDETRPolyNano    RF-DETR Nano,   384 px, patch 16, 2 decoder layers, rf-detr-nano.pth
    small   RFDETRPolySmall   RF-DETR Small,  512 px, patch 16, 3 decoder layers, rf-detr-small.pth
    medium  RFDETRPolyMedium  RF-DETR Medium, 576 px, patch 16, 4 decoder layers, rf-detr-medium.pth
    large   RFDETRPolyLarge   RF-DETR Large,  704 px, patch 16, 4 decoder layers, rf-detr-large-2026.pth

The nano..large models start from the detection weights of that size: backbone, decoder and box head are pretrained,
the 4-corner head is learned from scratch. --resolution must be a multiple of patch_size x 2 (24 for poly, 32 for the
others). The trained checkpoint records its class, so predict/eval/export/video scripts load it without --size.

--resume without a value takes OUTPUT_DIR/last.ckpt, which the trainer rewrites at the end of every epoch with the
full state (weights, EMA, optimizer, LR scheduler, epoch, best-model tracking). Use the same DATASET_DIR, OUTPUT_DIR
and options as the original run: metrics.csv keeps its rows and training continues from the next epoch.

--lr-drop N divides the learning rate by 10 after N epochs (rf-detr's "step" scheduler; its default, 100, never acts
in our runs). The schedule is a LambdaLR rebuilt from the options, not stored in the checkpoint, so --lr-drop can also
be given when resuming: e.g. resume from checkpoint_19.ckpt (end of epoch 20) with --lr-drop 20 --epochs 25.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rfdetr import RFDETRPoly, RFDETRPolyLarge, RFDETRPolyMedium, RFDETRPolyNano, RFDETRPolySmall

# --size -> model class. All share the 4-corner head and PolyTrainConfig; they differ in backbone/decoder/input size.
SIZES = {
    "poly": RFDETRPoly,
    "nano": RFDETRPolyNano,
    "small": RFDETRPolySmall,
    "medium": RFDETRPolyMedium,
    "large": RFDETRPolyLarge,
}


def count_categories(dataset_dir: Path) -> int:
    data = json.loads((dataset_dir / "train" / "_annotations.coco.json").read_text(encoding="utf-8"))
    return len(data["categories"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset_dir")
    parser.add_argument("output_dir")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--size", choices=list(SIZES), default="poly", help="architecture: poly (default, original RFDETRPoly) or nano..large"
    )
    parser.add_argument(
        "--resolution", type=int, default=None, help="Square input size (multiple of 24 for poly, 32 for nano..large)."
    )
    parser.add_argument("--num-classes", type=int, default=None, help="Default: categories in train/.")
    parser.add_argument(
        "--resume",
        nargs="?",
        const="last",
        default=None,
        help="Continue a stopped run from a full checkpoint (default OUTPUT_DIR/last.ckpt).",
    )
    parser.add_argument("--device", default=None, help="cuda, cuda:N or cpu (default: auto).")
    parser.add_argument("--lr-drop", type=int, default=None, help="Divide the LR by 10 after this many epochs.")
    parser.add_argument(
        "--pretrain",
        default=None,
        help="Start from these weights (.pth, e.g. a previous checkpoint_best_total.pth) instead of the default "
        "pretrained keypoint model. Fresh optimizer and schedule; epochs count from 1.",
    )
    args = parser.parse_args()

    resume = None
    if args.resume:
        resume = Path(args.output_dir) / "last.ckpt" if args.resume == "last" else Path(args.resume)
        if not resume.is_file():
            raise SystemExit(f"Checkpoint to resume from not found: {resume}")
        if resume.suffix != ".ckpt":
            print(
                f"Warning: {resume.name} is not a full checkpoint (.ckpt): weights and epoch are resumed, "
                "but the optimizer and learning rate start from scratch.",
                flush=True,
            )
        print(f"resume={resume}", flush=True)

    # The pretrained keypoint weights have 1 class. Without an explicit num_classes the head keeps that size
    # (2 logits), which only happened to fit the 2-class dataset: take the class count from the dataset.
    num_classes = args.num_classes or count_categories(Path(args.dataset_dir))
    model_kwargs = {"num_classes": num_classes}
    if args.resolution is not None:
        model_kwargs["resolution"] = args.resolution
    if args.pretrain:
        if not Path(args.pretrain).is_file():
            raise SystemExit(f"Pretrained weights not found: {args.pretrain}")
        model_kwargs["pretrain_weights"] = args.pretrain
        print(f"pretrain={args.pretrain}", flush=True)
    model_class = SIZES[args.size]
    print(
        f"model={model_class.__name__} num_classes={num_classes}" + (f" lr_drop={args.lr_drop}" if args.lr_drop else ""),
        flush=True,
    )
    model = model_class(**model_kwargs)
    model.train(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        lr=args.lr,
        num_workers=args.num_workers,
        tensorboard=False,
        **({"resume": str(resume)} if resume else {}),
        **({"device": args.device} if args.device else {}),
        **({"lr_scheduler_kwargs": {"lr_drop": args.lr_drop}} if args.lr_drop else {}),
    )


if __name__ == "__main__":
    main()
