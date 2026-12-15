"""Export a trained RFDETRPoly checkpoint (any size: poly, nano, small, medium, large) to ONNX and TensorRT.

Usage:
    python export_poly.py CHECKPOINT OUTPUT_DIR [--formats onnx,onnx_fp16,onnx_int8,trt_fp32,trt_fp16,trt_int8]
                          [--calibration IMAGES_DIR] [--calibration-images 300] [--seed 0] [--resolution 768]

Formats (file written in OUTPUT_DIR):
    onnx       model.onnx            FP32 graph (runs with onnxruntime, CPU or CUDA provider)
    onnx_fp16  model_fp16.onnx       FP16 weights and compute, FP32 input/outputs (same interface and metadata as
                                     model.onnx, so RFDETRInference and video_poly.py load it unchanged). Traced from
                                     the network in half precision (see fp16_trace). Pays off on GPU/NPU/iGPU; on a CPU
                                     ONNX Runtime has few FP16 kernels and it is usually slower than FP32
    onnx_int8  model_int8.onnx       static QDQ INT8 on the matrix multiplies, calibrated
    trt_fp32   model_fp32.trt        TensorRT FP32 engine
    trt_fp16   model_fp16.trt        TensorRT FP16 engine
    trt_int8   model_int8.trt        TensorRT INT8 (backbone/decoder INT8, rest FP16, keypoint head FP16), calibrated

TensorRT engines only run on the GPU model and TensorRT version they were built with (here RTX 3060, TRT 10.13).
The INT8 formats need ``--calibration``: a folder of images from the deployment domain. A random sample of
``--calibration-images`` of them is hard-linked into ``OUTPUT_DIR/_calibration`` so every camera is represented,
not just the first files by name.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import torch
from rfdetr import from_checkpoint
from rfdetr.export._onnx.exporter import OnnxExporter
from rfdetr.models.ops.modules.ms_deform_attn import MSDeformAttn
from rfdetr.utilities.tensors import _bilinear_grid_sample

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
ALL_FORMATS = ["onnx", "onnx_fp16", "onnx_int8", "trt_fp32", "trt_fp16", "trt_int8"]


def sample_calibration(source: Path, target: Path, count: int, seed: int) -> Path:
    """Hard-link a random sample of ``count`` images from ``source`` into ``target`` and return ``target``."""
    images = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise SystemExit(f"No images in {source}")
    chosen = random.Random(seed).sample(images, min(count, len(images)))
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    for path in chosen:
        try:
            os.link(path, target / path.name)
        except OSError:
            shutil.copy2(path, target / path.name)
    return target


def export_one(model, fmt: str, output_dir: Path, calibration: Path | None, max_images: int) -> Path:
    common = {"output_dir": str(output_dir), "verbose": False}
    if fmt == "onnx":
        return model.export(format="onnx", output_name="model", **common)
    if fmt == "onnx_fp16":
        with fp16_trace():
            return model.export(format="onnx", output_name="model_fp16", **common)
    if fmt == "onnx_int8":
        return model.export(
            format="onnx",
            quantization="int8",
            calibration_data=str(calibration),
            max_images=max_images,
            output_name="model",
            **common,
        )
    precision = fmt.removeprefix("trt_")
    int8 = {"quantization": "int8", "calibration_data": str(calibration), "max_images": max_images}
    # TensorRT first writes an FP32 ONNX with the engine's stem; a temporary stem keeps it from overwriting
    # model.onnx / model_int8.onnx, and it is deleted once the engine is built.
    temporary = f"_tmp_{fmt}"
    engine = model.export(
        format="tensorrt",
        fp16=precision != "fp32",
        trt_metadata=True,
        output_name=temporary,
        **(int8 if precision == "int8" else {}),
        **common,
    )
    return finish_engine(Path(engine), output_dir, temporary, f"model_{precision}")


def fp32_grid_sample(value: torch.Tensor, grid: torch.Tensor, **kwargs) -> torch.Tensor:
    """The deformable-attention sampler in FP32 inside the FP16 graph.

    ONNX Runtime (1.20) has no FP16 CUDA kernel for GridSample: in an all-FP16 graph its 24 nodes (RFDETRPoly) fall back
    to the CPU and the FP16 model ran 2x slower than FP32 on the GPU. Casting around it keeps it on the GPU.
    """
    return _bilinear_grid_sample(value.float(), grid.float(), **kwargs).to(value.dtype)


class HalfPrecisionIO(torch.nn.Module):
    """Run ``model`` in FP16 behind an FP32 interface: input cast to half, every output cast back to float.

    The deformable-attention sampling stays in FP32 (``fp32_grid_sample``), set on the module instances of this copy.
    """

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model.half()
        for module in self.model.modules():
            if isinstance(module, MSDeformAttn):
                module.grid_sample = fp32_grid_sample

    def forward(self, images: torch.Tensor):
        outputs = self.model(images.half())
        if isinstance(outputs, torch.Tensor):
            return outputs.float()
        return tuple(output.float() for output in outputs)


@contextmanager
def fp16_trace() -> Iterator[None]:
    """Make rfdetr's ONNX exporter trace the network in half precision, for the duration of the block.

    Converting a finished FP32 graph with onnxconverter_common does not work for RF-DETR: the graph casts the image to
    the patch-embedding weight dtype with its own ``Cast(to=float32)`` nodes, which the converter leaves alone, so
    ONNX Runtime refuses the result (float32 meets float16 in Conv, Mul, Gather...). Tracing the half-precision network
    lets PyTorch write every cast itself. Everything else -- graph preparation, output names, the inference metadata
    embedded in the file -- is rfdetr's own export, so the FP16 file has the same interface as model.onnx. The trace
    runs on CUDA when available: several CPU kernels have no FP16 version.
    """
    original = OnnxExporter._trace
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def trace_half(self: OnnxExporter, graph, output_file: str) -> None:
        wrapped = HalfPrecisionIO(graph.model).to(device).eval()
        try:
            original(self, replace(graph, model=wrapped, input_tensors=graph.input_tensors.to(device)), output_file)
        finally:
            wrapped.model.float().cpu()  # the exporter's model copy is reused by nothing, but leave it as found

    OnnxExporter._trace = trace_half
    try:
        yield
    finally:
        OnnxExporter._trace = original


def finish_engine(engine: Path, output_dir: Path, temporary: str, final: str) -> Path:
    """Rename the engine and its two sidecars (the SHA-256 inside them does not depend on the name)."""
    renames = {
        engine: output_dir / f"{final}.trt",
        output_dir / f"{temporary}.trt.rfdetr.json": output_dir / f"{final}.trt.rfdetr.json",  # read by rfdetr
        output_dir / f"{temporary}.json": output_dir / f"{final}.json",  # build description (trt_metadata)
    }
    for source, target in renames.items():
        if source.exists():
            source.replace(target)
    for leftover in output_dir.glob(f"{temporary}*.onnx"):
        leftover.unlink()
    return output_dir / f"{final}.trt"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--formats", default=",".join(ALL_FORMATS), help=f"subset of {','.join(ALL_FORMATS)}")
    parser.add_argument("--calibration", type=Path, help="image folder for INT8 calibration")
    parser.add_argument("--calibration-images", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--resolution",
        type=int,
        default=None,
        help="export at this input size instead of the trained one (multiple of 24; e.g. 768 for a 576 model)",
    )
    args = parser.parse_args()

    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    unknown = sorted(set(formats) - set(ALL_FORMATS))
    if unknown:
        parser.error(f"unknown formats: {unknown}")
    calibration = None
    if any(f.endswith("int8") for f in formats):
        if args.calibration is None:
            parser.error("INT8 formats require --calibration")
        calibration = sample_calibration(
            args.calibration, args.output_dir / "_calibration", args.calibration_images, args.seed
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model = from_checkpoint(args.checkpoint, **({"resolution": args.resolution} if args.resolution else {}))
    if args.resolution:
        print(f"resolution={args.resolution}", flush=True)
    summary = {}
    for fmt in formats:
        start = time.perf_counter()
        print(f"== {fmt} ...", flush=True)
        path = Path(export_one(model, fmt, args.output_dir, calibration, args.calibration_images))
        seconds = time.perf_counter() - start
        size_mb = path.stat().st_size / 2**20
        summary[fmt] = {"file": path.name, "size_mb": round(size_mb, 1), "export_s": round(seconds, 1)}
        print(f"   {path.name}  {size_mb:.1f} MB  {seconds:.0f} s", flush=True)
    for leftover in args.output_dir.glob("*.calibration-*.onnx"):  # ONNX INT8 calibration graph
        leftover.unlink()
    summary_path = args.output_dir / "export_summary.json"
    previous = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    summary_path.write_text(json.dumps({**previous, **summary}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
