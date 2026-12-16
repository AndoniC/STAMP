# models/

Exported models live here. They are **not versioned** (they are 40–160 MB each); get them from the
[GitHub releases](https://github.com/AndoniC/STAMP/releases) or export your own with `tools/export_poly.py` and
`tools/export_yolox_poly.py` (see [INSTALL.md](../INSTALL.md#4-export-a-trained-model)).

Formats, precisions, size variants and where class names come from: [MODELS.md](../MODELS.md).

Naming: `<model>_<subtype>_<precision>_<input>.<ext>`

| File | Model | Runtime |
|---|---|---|
| `rfdetr_poly_fp32_576.onnx`, `rfdetr_poly_int8_576.onnx` | RFDETRPoly (7 classes), 576 px | ONNX Runtime |
| `rfdetr_poly_fp32_576.trt`, `rfdetr_poly_fp16_576.trt`, `rfdetr_poly_int8_576.trt` | RFDETRPoly, 576 px | TensorRT |
| `rfdetr_poly_fp32_768.onnx`, `rfdetr_poly_fp32_768.trt`, `rfdetr_poly_fp16_768.trt` | RFDETRPoly trained at 576, exported at 768 (more accurate) | ONNX Runtime / TensorRT |
| `rfdetr_nano_fp32_384.onnx`, `rfdetr_nano_fp16_384.onnx` | RFDETRPolyNano, 384 px | ONNX Runtime |
| `rfdetr_nano_fp32_512.onnx`, `rfdetr_nano_fp32_576.onnx` | RFDETRPolyNano trained at 384, exported at 512 / 576 | ONNX Runtime |
| `yolox_s_fp32_576x1024.onnx` | YOLOX-Poly-S, 576×1024 | ONNX Runtime (CPU or GPU) |
| `rfdetr_poly_e25.pth` | RFDETRPoly checkpoint (epoch 25), source of every `rfdetr_poly_*` file | PyTorch |
| `rfdetr_nano.pth` | RFDETRPolyNano checkpoint, source of every `rfdetr_nano_*` file | PyTorch |
| `yolox_s.pth` | YOLOX-Poly-S checkpoint, source of `yolox_s_fp32_576x1024.onnx` | PyTorch |

A `.pth` checkpoint is FP32 and has no fixed input size, so its name has no precision or resolution. It runs at its
training resolution (RFDETRPoly 576, Nano 384, YOLOX 576×1024); choose the precision at inference time
(`tools/video_poly.py … --precision fp16`). It is also the file to fine-tune from or to export again.

Files that must travel with a model:
- `<name>.trt` needs `<name>.trt.rfdetr.json` (classes, outputs; read by `RFDETRInference`) and `<name>.json` (build precision).
- `yolox_*.onnx` needs its `.json`.
- RF-DETR ONNX files carry their metadata inside.

A `.trt` engine only runs on the GPU model and TensorRT version it was built with: export it again on each machine.
