# YOLOX-Poly

RF-DETR (a DINOv2 backbone with attention) is heavy outside TensorRT. YOLOX is convolution-only:
- lighter;
- exportable to ONNX, OpenVINO, TFLite or NPU SDKs;
- quantises well to INT8;
- Apache-2.0, like rf-detr.

YOLOX-Poly adds the footprint branch to YOLOX **without modifying the installed YOLOX**: everything is in `stamp/yolox_poly/`, as subclasses.

## Components

| File | What it does |
|---|---|
| `head.py` | `YOLOXPolyHead(YOLOXHead)`. New branch with two 3×3 convolutions and a 1×1 output: 8 corner coordinates and 4 visibility logits per grid point. The output per point is `[box 4, obj 1, classes C, corners 8, vis 4]`; the first `5 + C` channels are YOLOX's, so its post-processing and box evaluator still work |
| `head.py` (loss) | SimOTA assignment unchanged. On positive points and annotated corners (`v > 0`): L1 divided by `s`, plus OKS `1 − exp(−d² / (2 s² (2σ)²))` with σ = 0.05, plus BCE of visibility against `v = 2`. `s` is the root of the area of the box enclosing the object's box and corners, so occluded objects (small box, large polygon) do not dominate. Weights: L1 2, OKS 5, visibility 1 |
| `data.py` | COCO keypoints dataset (Roboflow layout) and mosaic, mixup, affine, flip and letterbox that also move the corners. The flip swaps `front_left`↔`front_right` and `rear_right`↔`rear_left`. Corners that leave the image are kept, going from `v = 2` to `v = 1`. Objects keeping < 20 % of their box area, < 2 px per side or aspect ratio > 20 are dropped after augmentation |
| `model.py` | `YOLOXPoly(YOLOX)` and loading of the official COCO weights. Each class's classifier row starts from the matching COCO class (`person`←person, `car`/`van`←car, `truck`, `bus`, `bicycle`, `motorcycle`) |
| `exp.py` | `PolyExp(yolox.exp.Exp)`: sizes, data, evaluator and multiscale label rescaling |
| `evaluate.py` | Polygon AP (COCO keypoint AP, 4 points, σ = 0.05) and box AP on `valid`; the best checkpoint is chosen by polygon AP |
| `predict.py` | Post-processing (score = objectness × class, class-wise NMS at IoU 0.65) and `YOLOXPolyPredictor`, with the same interface as `RFDETRInference.predict()` (returns `sv.KeyPoints`) |

Pre-processing differs from RF-DETR:
- **BGR** image;
- letterbox to the input **keeping the aspect ratio** (top-left aligned, grey 114 padding);
- values 0–255 without normalisation.

## Training setup of the reference model

- **Input:** 576×1024 (16:9, the format of DAIR and of typical cameras), with YOLOX multiscale of ±5×32 px.
- **Schedule:** 100 epochs, batch 8, FP16; SGD with LR 0.01/64 per image; 3 warm-up epochs; cosine schedule; EMA. Mosaic and mixup are off for the last 15 epochs.
- **Starting weights:** the official YOLOX-S COCO weights (`yolox_s.pth`, release 0.1.1rc0).
- **Cost:** about 10 h on an RTX 3060, using 4 GB of VRAM.

Command line: see [INSTALL.md](../INSTALL.md#34-step-by-step-yolox-poly).

## Behaviour during training

Polygon AP on `valid`:

| Epoch | 5 | 20 | 40 | 60 | 80 | 85 | 90 | 100 |
|---|---|---|---|---|---|---|---|---|
| Polygon AP | 0.146 | 0.265 | 0.297 | 0.304 | 0.297 | 0.319 | 0.368 | **0.388** |
| Box AP | 0.531 | 0.607 | 0.622 | 0.623 | 0.620 | 0.638 | 0.674 | **0.689** |

From epoch 40 to 85 it barely moves. The jump comes in the last 15 epochs without mosaic or mixup: +9 points of polygon AP. This is normal YOLOX behaviour.

## Export and deployment

`tools/export_yolox_poly.py` writes an ONNX (opset 17, fixed input) with the box and corner decoding inside the graph; NMS stays outside. The metadata goes inside the ONNX and in a `.json` next to it. `--fp16` writes an FP16 network with float32 input, output and decoding (half the size, same detections; see INSTALL.md §4.2).

`deploy/yolox_poly_onnx.py` runs it with numpy, OpenCV and onnxruntime only. For any other runtime, use its `preprocess()` and `decode()` functions.
