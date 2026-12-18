"""Export a YOLOX-Poly checkpoint (train_yolox_poly.py) to ONNX, with the box/corner decoding inside the graph.

    python tools/export_yolox_poly.py runs/yolox_s_poly/best_ckpt.pth runs/yolox_s_poly/export/yolox_poly.onnx

Graph: input ``images`` (1, 3, H, W) float32, BGR, letterboxed (top-left, grey 114), 0-255, no mean/std.
Output ``output`` (1, N, 5 + C + 12) float32 per anchor point:
``cx, cy, w, h`` (input pixels), ``objectness`` (0-1), ``C`` class probabilities (0-1),
``x0, y0 ... x3, y3`` corners (input pixels), ``v0..v3`` corner visibility (0-1). NMS is NOT in the graph.

The class names, input size and corner order go in the ONNX metadata (key ``poly_meta``) and in a ``.json`` next to the
model, for runtimes that cannot read ONNX metadata (TFLite, some NPU toolchains).
After exporting, the ONNX Runtime output is compared with PyTorch on a real or random image.

``--fp16``: the network runs in half precision (traced on CUDA when available); input and output stay float32, so
every runtime that loads the FP32 model loads this one unchanged. The box/corner decoding stays in float32: in FP16 a
coordinate of ~1000 px is rounded to 0.5-1 px.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: the embedded Python ignores PYTHONPATH
from stamp.yolox_poly.predict import YOLOXPolyPredictor, letterbox  # noqa: E402


class HalfExport(torch.nn.Module):
    """FP16 network with float32 input and output; the decoding to input pixels stays in float32."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model.half().eval()
        self.model.head.decode_in_inference = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.model(x.half()).float()
        return self.model.head.decode_outputs(raw, dtype=raw.type())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path, help="output .onnx")
    parser.add_argument("--input", default=None, help="HxW, multiples of 32 (default: the trained one, e.g. 576x1024)")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--check-image", type=Path, default=None, help="image for the ONNX vs PyTorch check")
    parser.add_argument("--fp16", action="store_true", help="FP16 network (float32 input/output and decoding)")
    args = parser.parse_args()

    input_hw = tuple(int(v) for v in args.input.lower().split("x")) if args.input else None
    predictor = YOLOXPolyPredictor(args.checkpoint, device="cpu", input_hw=input_hw)
    model = predictor.model.float().eval()
    model.head.decode_in_inference = True
    h, w = predictor.input_hw
    if h % 32 or w % 32:
        raise SystemExit(f"--input {h}x{w}: height and width must be multiples of 32")

    export_model, device = model, torch.device("cpu")
    if args.fp16:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        export_model = HalfExport(copy.deepcopy(model)).to(device)

    meta_ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["poly_meta"]
    meta = {
        "model": "YOLOX-Poly",
        "size": meta_ckpt.get("size", "s"),
        "class_names": predictor.class_names,
        "input_hw": [h, w],
        "keypoint_names": meta_ckpt.get("keypoint_names", ["front_left", "front_right", "rear_right", "rear_left"]),
        "preprocess": "BGR, letterbox top-left keeping aspect ratio, pad 114, float 0-255, no mean/std, NCHW",
        "output": "(1, N, 5+C+12): cx, cy, w, h, obj, C class probs, 8 corner coords (x0,y0..x3,y3), 4 corner vis; "
        "input pixels; score = obj * max(class prob); class-aware NMS IoU 0.65 (YOLOX)",
        "precision": "fp16" if args.fp16 else "fp32",
        "source_checkpoint": args.checkpoint.name,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, 3, h, w, device=device)
    with torch.inference_mode():
        torch.onnx.export(
            export_model,
            dummy,
            str(args.output),
            input_names=["images"],
            output_names=["output"],
            opset_version=args.opset,
            do_constant_folding=True,
            dynamo=False,
        )

    import onnx

    proto = onnx.load(str(args.output))
    entry = proto.metadata_props.add()
    entry.key, entry.value = "poly_meta", json.dumps(meta)
    onnx.checker.check_model(proto)
    onnx.save(proto, str(args.output))
    args.output.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    # ---- check: ONNX Runtime (CPU) vs PyTorch on the same input
    import onnxruntime as ort

    if args.check_image:
        import cv2

        x, _ = letterbox(cv2.imread(str(args.check_image)), (h, w))
        x = x[None]
    else:
        x = np.random.default_rng(0).uniform(0, 255, (1, 3, h, w)).astype(np.float32)
    with torch.inference_mode():
        ref = model(torch.from_numpy(x)).numpy()
    session = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    out = session.run(None, {"images": x})[0]
    nc = len(predictor.class_names)
    score = ref[0, :, 4] * ref[0, :, 5 : 5 + nc].max(1)
    top = score > 0.3
    diff = np.abs(out - ref)[0]
    print(f"ONNX: {args.output}  output {out.shape}  ({args.output.stat().st_size / 1e6:.1f} MB)")
    print(f"max diff ONNX/PyTorch: all {diff.max():.4f}; on the {int(top.sum())} anchors with score > 0.3: "
          f"box {diff[top, :4].max(initial=0):.4f} px, corners {diff[top, 5 + nc : 13 + nc].max(initial=0):.4f} px, "
          f"probs {diff[top, 4 : 5 + nc].max(initial=0):.6f}")


if __name__ == "__main__":
    main()
