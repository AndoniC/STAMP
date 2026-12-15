# Results

## Common setup

- **Data:** DAIR-V2X-I with 7 classes. Test split: 1,008 images and 28,901 objects ([dair_v2x_i.md](dair_v2x_i.md)).
- **Evaluation:** `tools/eval_poly.py --ap --nms 0.7 --contain 0.9`, score threshold 0.3. Each annotation is matched to the prediction with the highest box IoU (≥ 0.5).
- **Hardware:** NVIDIA RTX 3060 (12 GB) and Intel i7-7700K. Latencies are the median of the network alone, unless stated otherwise.

## Models

| | RFDETRPoly @768 | YOLOX-Poly-S @576×1024 | Nano @384 | Nano @512 |
|---|---|---|---|---|
| Training | 576 px, 25 epochs | 576×1024, 100 epochs | 384 px, 30 epochs | the @384 model, inferred at 512 |
| Objects found | **97.4 %** | 96.0 % | 90.9 % | 94.7 % |
| Corner error, median | **3.86 px** | **3.86 px** | 5.31 px | 4.66 px |
| Visible / estimated corners, median | 2.94 / 5.13 px | 2.98 / 5.13 px | 4.37 / 6.51 px | 3.76 / 5.87 px |
| Mean OKS | 0.738 | **0.747** | 0.651 | 0.685 |
| Rotated 180° or mirrored | 3.4 % | 3.5 % | 4.9 % | 4.6 % |
| Box AP 50:95 / 50 | 0.657 / 0.848 | **0.693 / 0.885** | 0.536 / 0.774 | 0.592 / 0.815 |
| Box AP `person` | 0.536 | **0.576** | 0.318 | 0.406 |
| ONNX FP32 size | 141 MB | **39.5 MB** | 117 MB | 124 MB |
| ONNX Runtime, CUDA | 85.9 ms | **11.9 ms** | 17.6 ms | 24.1 ms |
| ONNX Runtime, CPU | 2426 ms | **230 ms** | 284 ms | 495 ms |

Per-class box AP 50:95, RFDETRPoly @768 → YOLOX-Poly-S:

| person | car | van | truck | bus | bicycle | motorcycle |
|---|---|---|---|---|---|---|
| 0.536 → 0.576 | 0.832 → 0.853 | 0.677 → 0.730 | 0.491 → 0.540 | 0.849 → 0.854 | 0.610 → 0.657 | 0.600 → 0.641 |

YOLOX finds fewer motorcycles (89.8 % vs 96.3 %), but the ones it finds have better boxes.

## Inference resolution (RFDETRPoly, trained at 576)

Inferring at a higher resolution improves every measure without retraining. Retraining at 768 got worse every epoch.

| Inference | Matched | Median / mean px | OKS | Box AP 50:95 / 50 | AP `person` |
|---|---|---|---|---|---|
| 576 | 27,922 | 4.12 / 6.42 | 0.721 | 0.633 / 0.835 | 0.487 |
| 672 | 28,076 | 3.95 / 6.25 | 0.732 | 0.647 / 0.844 | 0.514 |
| **768** | 28,160 | **3.86 / 6.15** | **0.738** | **0.657 / 0.848** | **0.536** |
| 864 | 28,202 | 3.84 / 6.18 | 0.739 | 0.661 / 0.849 | 0.547 |
| 960 | 28,159 | 3.79 / 6.11 | 0.744 | 0.664 / 0.847 | 0.556 |

**768 is the chosen trade-off.** Above it the gain is under one AP point, while the cost grows with the square of the resolution.

## Runtimes and precisions

- **RFDETRPoly with TensorRT on the RTX 3060 (576 px):** FP16 13.6 ms, FP32 42 ms, INT8 14.5 ms. INT8 brings no gain over FP16.
- **TensorRT at 768:** FP32 and FP16 give the same accuracy as PyTorch FP32 (300 test images: median corner error 3.38 px, box AP 0.654).
- **ONNX FP16 vs FP32 (RFDETRPoly, 576):**
  - same detections, with differences of 0.27 px in boxes and 0.38 px in corners (medians);
  - on CUDA it is faster, 53 ms vs 72 ms;
  - on CPU it is slower, 1.91 s vs 1.29 s, because ONNX Runtime has few FP16 CPU kernels.
- **ONNX INT8** (QDQ on the matrix multiplications): no speed-up on CUDA.

## Full video pipeline

Time per frame in `tools/video_poly.py` on a 2688×1512 video, RTX 3060. It includes pre-processing, network and post-processing, while GStreamer decodes and encodes on the same CPU:

| Model | Inference | Total FPS |
|---|---|---|
| YOLOX-Poly-S, ONNX CUDA | 36 ms | 15.3 |
| RFDETRPolyNano @384, ONNX FP16 CUDA | 46 ms | 14.6 |
| RFDETRPoly @576, TensorRT INT8 | 46 ms | 16.0 |
| RFDETRPoly @768, TensorRT FP16 | 49–58 ms | 12–16 |
| RFDETRPoly @768, ONNX FP32 CUDA | 107 ms | 8.9 |
