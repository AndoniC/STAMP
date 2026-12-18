# Deployment: using STAMP models in another project

This page explains how to run the exported models outside this repository: which files to copy, what the graphs take and return, and how to check that an integration is correct.

There are two model families. They predict the same 7 classes and the same 4-corner polygon, and return the same `sv.Detections` format:

| | RF-DETR-Poly (Part 1) | YOLOX-Poly (Part 2) |
|---|---|---|
| Target hardware | NVIDIA GPU (TensorRT, ONNX Runtime CUDA) | CPU, integrated GPU, NPU (ONNX Runtime, OpenVINO, DirectML) |
| Runtime dependencies | rf-detr ≥ `d7d7e4ca` (no STAMP patches needed), or numpy only for ONNX/TRT with your own runner | numpy + onnxruntime |
| Entry point | `deploy/poly_infer.py` → `PolyDetector` | `deploy/yolox_poly_onnx.py` → `YOLOXPolyONNX` |

`deploy/` is self-contained: it depends only on `numpy`, `opencv-python` and `supervision` (plus rf-detr or onnxruntime), not on the rest of the repository. Copy the folder as it is.

**Common conventions**

- Classes (ids start at 0): `person, car, van, truck, bus, bicycle, motorcycle`. The COCO training files use ids starting at 1, so match by name when comparing against annotations.
- Corner order: `front_left, front_right, rear_right, rear_left`. The front/rear orientation is unreliable: about 3.5 % of the objects come out rotated 180° or mirrored. Treat the polygon as an unoriented quadrilateral.
- All output coordinates are pixels of the **original** image.

---

## Part 1 — RF-DETR-Poly

### 1.1 What differs from a plain rf-detr detector

The model is an rf-detr `RFDETRKeypointPreview` with **4 keypoints per class**: DINOv2-S backbone with patch size 12, 4 decoder layers and 100 queries. The patched rf-detr calls it `RFDETRPoly`. For inference, `RFDETRPoly` is the same as `RFDETRKeypointPreview(num_classes=7, num_keypoints_per_class=[4]*7)`.

It differs from a detection model in five ways:

1. `RFDETRInference.predict()` returns `sv.KeyPoints`, not `sv.Detections`. Convert the result with `keypoints_to_polygon_detections()` from `deploy/ground_polygon.py`. Code that expects `.xyxy` directly fails with `AttributeError: 'KeyPoints' object has no attribute 'xyxy'`.
2. The exported graph has **3 outputs** (`dets`, `labels`, `keypoints`), not 2.
3. The final score is not the sigmoid of the class logit. It is fused with the uncertainty of the corners (§1.5).
4. The original rf-detr `from_checkpoint()` cannot load the `.pth`, because it does not know `RFDETRPoly`. See §1.3.
5. A post-processing step is required afterwards: NMS plus the `van=car` merge (§1.4).

### 1.2 Requirements and files

- **rf-detr:** you need `rfdetr.inference.RFDETRInference`, which was added in `roboflow/rf-detr` commit `d7d7e4ca` (PR #1563).
  - The STAMP patches are needed only to train or export, not to run inference.
  - Check with `python -c "from rfdetr.inference import RFDETRInference; from rfdetr import RFDETRKeypointPreview"`.
  - rf-detr 1.6 from PyPI is too old. Without rf-detr, use the numpy decoder in §1.5 (ONNX/TRT only).
- **Tested with the unpatched rf-detr at `d5069fc4`:**
  - `.trt` gives identical results to the patched rf-detr;
  - `.onnx` and `.pth` (FP32 and FP16) give the same detections, with corners within 0.6 px on a 2688 px frame.
- **Other dependencies:**
  - `onnxruntime-gpu` for ONNX on the GPU. It cannot be installed alongside `onnxruntime`: if a `pip install` pulls in `onnxruntime`, uninstall it and reinstall `onnxruntime-gpu --no-deps`.
  - `tensorrt` for `.trt`.

| File in `deploy/` | Purpose |
|---|---|
| `poly_infer.py` | `PolyDetector`: loads `.pth`/`.onnx`/`.trt`, predicts, converts to polygons, applies NMS and class merging. Also a CLI |
| `ground_polygon.py` | `keypoints_to_polygon_detections()` and `draw_ground_polygons()`, copied from the patched rf-detr |
| `poly_post.py` | Post-processing: background slot, class merging, class-agnostic NMS + containment. Same code as `stamp/postprocess.py` |
| `raw_decode.py` | Pure-numpy pre- and post-processing of the exported graph, for your own runner (§1.5) |
| `reference/` | Test images and expected outputs (§1.7) |

**Model files**

| Precision | File | Notes |
|---|---|---|
| ONNX FP32 | `rfdetr_poly_fp32_768.onnx` | metadata embedded in the `.onnx` |
| **TensorRT FP16** (recommended) | `rfdetr_poly_fp16_768.trt` + `rfdetr_poly_fp16_768.trt.rfdetr.json` | |
| TensorRT FP32 | `rfdetr_poly_fp32_768.trt` + sidecar | |
| ONNX / TensorRT INT8 | `rfdetr_poly_int8_576.*` | not recommended (§1.6) |

- **The `<engine>.trt.rfdetr.json` sidecar must stay next to the `.trt`, with the same name plus `.rfdetr.json`.**
  - `RFDETRInference` reads the classes, normalisation, output names and the engine's SHA-256 from it.
  - It fails if the sidecar is missing or the hash does not match.
  - The plain `<engine>.json` is informational only (precision, TensorRT version, GPU).
- **A `.trt` engine only runs on the GPU architecture and TensorRT version it was built with.** The released engines were built on an RTX 3060 (sm 8.6) with TensorRT 10.13.3.9. On any other setup, rebuild them from the `.pth` or the `.onnx` (§1.6).

### 1.3 Using `PolyDetector` or `RFDETRInference`

The simplest option is `PolyDetector`:

```python
import cv2
from deploy.poly_infer import PolyDetector

det = PolyDetector("models/rfdetr_poly_fp16_768.trt")          # or .onnx (device="cpu"/"cuda:0") or .pth
bgr = cv2.imread("image.jpg")
detections = det(bgr)                                          # sv.Detections, post-processed
for box, cls, score, poly in zip(detections.xyxy, detections.class_id,
                                 detections.confidence, detections.data["polygon"]):
    print(det.class_names[cls], score, box, poly)
```

Defaults are threshold 0.4, NMS IoU 0.7, containment 0.9 and the `van=car` merge.

With ONNX Runtime, `PolyDetector` resizes the frame to the network size in uint8 on the CPU before calling rf-detr (`cpu_resize=True`). This is about twice as fast on large frames and gives the same detections within 0.1 px. Disable it with `cpu_resize=False` or `--no-cpu-resize`.

If your project already uses `RFDETRInference`, this is the equivalent logic:

```python
import numpy as np, torch, rfdetr
from rfdetr.inference import RFDETRInference
from deploy.ground_polygon import keypoints_to_polygon_detections, draw_ground_polygons
from deploy.poly_post import merge_ids, parse_merge, postprocess

predictor = RFDETRInference("rfdetr_poly_fp16_768.trt")                 # TensorRT (always GPU)
# predictor = RFDETRInference("rfdetr_poly_fp32_768.onnx", device="cuda:0")

# .pth with the ORIGINAL rf-detr: rebuild it as RFDETRKeypointPreview from the stored config
if hasattr(rfdetr, "RFDETRPoly"):                                       # patched rf-detr
    native = rfdetr.from_checkpoint(pth, device="cuda:0", resolution=768)
else:
    cfg = torch.load(pth, map_location="cpu", weights_only=False)["model_config"]
    native = rfdetr.RFDETRKeypointPreview(pretrain_weights=pth, device="cuda:0", resolution=768,
                                          num_classes=cfg["num_classes"],
                                          num_keypoints_per_class=cfg["num_keypoints_per_class"])
# predictor = native.inference(compile=True, dtype=torch.float16)      # PyTorch FP16

kp = predictor.predict(np.ascontiguousarray(bgr[:, :, ::-1]), threshold=0.4)   # RGB input
det = keypoints_to_polygon_detections(kp)
names = list(predictor.class_names)
det = postprocess(det, merge_ids(names, parse_merge("van=car")), names, nms_iou=0.7)

det.xyxy, det.class_id, det.confidence           # (N,4) px, (N,), (N,)
det.data["polygon"]                              # (N,4,2) px
det.data["polygon_confidence"]                   # (N,4) "findable" probability of each corner
det.data["class_name"]                           # names, updated by the merge
```

Notes on these calls:

- **Input is RGB.** OpenCV images are BGR.
- **Resolution:**
  - for `.pth` it is chosen when loading. Use 768: the model was trained at 576 but is more accurate at 768 (see [results.md](results.md)).
  - for `.onnx`/`.trt` it is fixed in the file. `predictor.runtime_info["default_shape"]` returns it.
- **Loading the `.pth` is local:** nothing is downloaded. Warnings about positional encodings and patch size 12 are normal.
- **`polygon_confidence`** is the probability that the corner can be located, not that it is visible.

### 1.4 Mandatory post-processing

rf-detr is trained without NMS, but in practice it returns the same object more than once: from another query, or the same box with another class. `poly_post.postprocess()` applies, in order:

1. **Drop the background slot.**
   - The logits have `num_classes + 1 = 8` columns, and the last one (id 7) is "no object".
   - rf-detr may return it as `class_name="__background__"` with no keypoints. Remove `class_id >= 7`.
2. **Class merging.**
   - `van=car` is the default: the model often confuses vans with cars, and in video the label flickers.
   - `motorcycle=bicycle` is optional.
   - `merge_ids` skips a pair whose source class is missing but whose target exists: a model trained with the classes already merged (`--classes fine_merged`) works with the default `van=car`.
3. **Class-agnostic greedy NMS**, IoU 0.7.
4. **Containment.** Drop a box if at least 90 % of its area lies inside a higher-scoring box **of the same class**. This removes partial duplicates, such as a pedestrian's legs.

On DAIR-V2X-I `test`, NMS + containment raises box AP from 0.624 to 0.634, and the `person` AP from 0.478 to 0.569.

### 1.5 Running the graph with your own ONNX/TensorRT runner

`deploy/raw_decode.py` is the reference implementation in pure numpy.

It was checked against `RFDETRInference` on ONNX Runtime CPU: the same 38/38 detections, boxes and corners within 0.0002 px, scores within 5e-6. CUDA and CPU differ by about 0.4 px, which is normal.

**Input** `input`: 1×3×H×W float32, NCHW, batch 1. H = W = 768 or 576, depending on the file.

1. Convert the image to RGB and divide by 255.
2. **Stretch** it to H×W: no letterbox, aspect ratio not kept, bilinear, half-pixel centres, no antialias.
3. Normalise with mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`.

**Outputs**

| Name | Shape | Content |
|---|---|---|
| `dets` | (1, 100, 4) | boxes `cx, cy, w, h`, normalised to [0, 1] |
| `labels` | (1, 100, 8) | logits: 7 classes + 1 "no object" (last) |
| `keypoints` | (1, 100, 28, 8) | per query, 7 classes × 4 corners, 8 channels each |

**Keypoint channels**

| Channel | Content |
|---|---|
| 0–1 | x, y, normalised to the image. Already decoded and not clipped: they can leave [0, 1] when the corner is outside the image |
| 2 | *findable* logit |
| 3 | *visible* logit |
| 4–6 | Cholesky factor of the precision: `log l11, l21, log l22` |
| 7 | contribution to the class logit. Already added inside the graph; ignore it |

**Decoding**

1. `prob = sigmoid(labels[0])` (100×8). Take the top 100 over the flattened array (stable, descending): `query = idx // 8`, `class = idx % 8`, `score = prob`.
2. **Box:** convert cxcywh → xyxy, multiply by (W, H, W, H) of the original image, and clip to the image.
3. **Corners:**
   - take `keypoints[0][query].reshape(7, 4, 8)[class]`, the 4 corners of the chosen class;
   - multiply x by W and y by H;
   - corner confidence = `sigmoid(channel 2)`.
4. **Score fusion** (`trace_alpha = 0.2`):
   - for each corner, compute the log-trace of the covariance:
     - `log_t1 = -2·c4`
     - `log_t2 = -2·c6`
     - `log_t3 = 2·log|c5| + log_t1 + log_t2`
     - `log_trace = logsumexp(log_t1, log_t2, log_t3)`
   - with `w = sigmoid(c2)`, take the weighted mean in log space: `L = logsumexp(log_trace + log w) − logsumexp(log w)`;
   - `score = sigmoid(log(score) − 0.2·L)`, clipped below 1.
5. Keep `score > threshold` and `class < 7`, then apply §1.4.

Read the class names, normalisation, `num_select`, `trace_alpha` and `num_keypoints_per_class` from the metadata instead of hard-coding them:

- ONNX: `metadata_props["rfdetr_inference"]` (JSON);
- TensorRT: `<engine>.trt.rfdetr.json` → `metadata`.

### 1.6 Precisions and rebuilding engines

Accuracy is relative to PyTorch FP32, measured on DAIR-V2X-I `test` (300 images) at 768. Speed is on an RTX 3060.

| Format | Accuracy | Speed | Recommendation |
|---|---|---|---|
| PyTorch FP32 | AP 0.654, median corner error 3.38 px | — | reference |
| PyTorch FP16 | same detections, ≤ 0.6 px | — | fine without TensorRT |
| ONNX FP32 | same as PyTorch | slower than TensorRT on GPU | fine; CPU fallback |
| **TensorRT FP16** | AP 0.654, 3.39 px | ~50 ms per 2688×1512 frame including pre- and post-processing | **use this** |
| TensorRT INT8 (576) | −0.7 AP vs FP16 | no faster than FP16 (14.5 vs 13.6 ms) | no |
| ONNX INT8 QDQ (576) | −2 AP, worse corners | slower than FP32 on CUDA | no |

INT8 gives no gain with this model on TensorRT 10.13. The 12 attention blocks of the backbone stay in FP16, and rf-detr's INT8 figures were measured with TensorRT ≥ 10.16, which has not been tested here.

To rebuild engines for another GPU or TensorRT version, export from the `.pth` with the patched rf-detr (see [INSTALL.md](../INSTALL.md)):

```bash
python tools/export_poly.py checkpoint.pth out_dir --formats onnx,trt_fp32,trt_fp16 --resolution 768
# INT8 needs ~300 in-domain images for calibration:
#   --formats trt_int8,onnx_int8 --calibration data/dair_v2x_i/coco/train --calibration-images 300
```

Do not reuse an existing `.onnx` name as the output: the TensorRT export first writes an ONNX file with the engine's name. `export_poly.py` already avoids this.

If you build the engine with `trtexec` instead, the sidecar is not created. Copy another engine's `.trt.rfdetr.json` and update `artifact_sha256`, or use the numpy runner from §1.5. Neither route has been tested.

### 1.7 Validating an integration

`deploy/reference/` contains two images, the expected JSON outputs and annotated JPEGs. They were generated with `poly_infer.py` using the 768 model, threshold 0.4, NMS 0.7, containment 0.9 and `van=car`.

| Image | Expected | Objects |
|---|---|---|
| `video_frame2000.jpg` (2688×1512) | `video_frame2000_trt_fp16.json`, `video_frame2000_onnx_cpu.json` | 2 cars |
| `dair_test_005146.jpg` (1920×1080, DAIR-V2X-I) | `dair_test_005146_trt_fp16.json`, `dair_test_005146_onnx_cpu.json` | 19 objects |

Each JSON file is a list of `{class, confidence, box [x0,y0,x1,y1], polygon [[x,y]×4]}` in pixels.

**Pass criteria:**

- the same number of objects and the same classes;
- boxes and corners within about 1 px (TRT FP16 and ONNX CPU already differ by about 0.3 px);
- scores within about 0.01.

Swapped channels (BGR) or letterboxing instead of stretching show up as fewer detections and corners shifted by several pixels.

```bash
python deploy/poly_infer.py models/rfdetr_poly_fp16_768.trt deploy/reference/video_frame2000.jpg --out out.jpg
python deploy/raw_decode.py models/rfdetr_poly_fp32_768.onnx deploy/reference/dair_test_005146.jpg   # numpy vs rfdetr
```

### 1.8 Pitfalls

- **Use RGB, not BGR.**
- **Stretch the image; do not letterbox it.**
- **Keep the `.trt` sidecar** next to the engine, with a matching SHA-256.
- **A `.trt` engine is tied to one GPU and one TensorRT version.**
- **Class ids start at 0** in the output, but at 1 in the COCO annotations.
- **Id 7 is the background slot** (§1.4).
- **The original rf-detr `from_checkpoint()` cannot load the `.pth`** (§1.3).
- **Embedded Windows Python ignores `PYTHONPATH`.** Use `sys.path.insert(...)` before importing.

---

## Part 2 — YOLOX-Poly

Running the ONNX model needs **neither rf-detr nor PyTorch nor YOLOX**. See [yolox_poly.md](yolox_poly.md) for the design and the results.

### 2.1 Files

| File | Purpose |
|---|---|
| `yolox_s_fp32_576x1024.onnx` | The model: FP32, fixed 576×1024 input, opset 17. The metadata is embedded under the key `poly_meta` |
| `yolox_s_fp32_576x1024.json` | The same metadata as a separate file, for runtimes that cannot read ONNX metadata. It must sit next to the `.onnx`, with the same name |
| `deploy/yolox_poly_onnx.py` | `YOLOXPolyONNX` (ONNX Runtime), plus `preprocess()` and `decode()` in numpy for any other runtime. Also a CLI |
| `deploy/poly_post.py` | The same post-processing as Part 1 |
| `deploy/ground_polygon.py` | Needed only for drawing |
| `deploy/reference/*_yolox_onnx_cpu.{json,jpg}` | Expected outputs (§2.5) |

Dependencies: `numpy`, `opencv-python`, `onnxruntime` (the CPU build is enough) and `supervision`.

### 2.2 Option A (recommended): ONNX Runtime

```python
import cv2
from deploy.yolox_poly_onnx import YOLOXPolyONNX

det = YOLOXPolyONNX("models/yolox_s_fp32_576x1024.onnx")   # CPU; threshold 0.4, nms_iou 0.7, merge "van=car"
# det = YOLOXPolyONNX(path, providers=["OpenVINOExecutionProvider"])   # Intel GPU/NPU (onnxruntime-openvino)
# det = YOLOXPolyONNX(path, providers=["DmlExecutionProvider"])        # DirectML on Windows (onnxruntime-directml)
bgr = cv2.imread("image.jpg")                               # BGR, any size
detections = det(bgr)                                       # sv.Detections, same format as PolyDetector
for box, cls, score, poly in zip(detections.xyxy, detections.class_id,
                                 detections.confidence, detections.data["polygon"]):
    print(det.class_names[cls], score, box, poly)
```

Notes:

- `data["polygon_confidence"]` is the predicted **visibility** of each corner. In RF-DETR the same field is the "findability" probability; in both cases a low value marks an estimated corner.
- Post-processing runs in two stages:
  1. YOLOX's **per-class** NMS (IoU 0.65), inside `decode`;
  2. `poly_post.postprocess` (class merge, agnostic NMS 0.7, containment 0.9).
  
  Pass `merge=None` to keep all classes, and `nms_iou=None` to skip the second stage.
- `det.raw(bgr)` returns a numpy dict after the first stage only. This is what `tools/eval_poly.py` measures.
- `num_threads=N` limits ONNX Runtime threads. On a board, try the number of physical cores.

```bash
python deploy/yolox_poly_onnx.py models/yolox_s_fp32_576x1024.onnx image.jpg --out out.jpg          # JSON to stdout
python deploy/yolox_poly_onnx.py models/yolox_s_fp32_576x1024.onnx image.jpg --bench 20 --threads 4  # timing
```

### 2.3 Option B: another runtime (OpenVINO native, TFLite, NPU SDK)

Run the graph with your runtime, and use the two numpy functions from `deploy/yolox_poly_onnx.py`. They do not import onnxruntime.

```python
from deploy.yolox_poly_onnx import preprocess, decode
x, ratio = preprocess(bgr, (576, 1024))         # (1,3,576,1024) float32
out = run_your_runtime(x)                       # (1, 12096, 24) float32
r = decode(out, num_classes=7, ratio=ratio, threshold=0.4)
# r["xyxy"] (N,4), r["confidence"] (N,), r["class_id"] (N,), r["polygon"] (N,4,2), r["polygon_confidence"] (N,4)
```

**Graph contract**, for reimplementing the pre- and post-processing in another language:

**Input** `images`: (1, 3, 576, 1024) float32, NCHW.

1. Keep the image in **BGR**.
2. Resize it **keeping the aspect ratio**: `r = min(576/h, 1024/w)`, bilinear.
3. Paste it at the **top-left** of a 576×1024 canvas filled with **114**.
4. Keep the values in **0–255**: no division by 255, no mean or std.

**Output** `output`: (1, 12096, 24) float32. The 12096 grid points are 72·128 + 36·64 + 18·32 (strides 8, 16 and 32). Each point holds:

| Indices | Content |
|---|---|
| 0–3 | box `cx, cy, w, h`, in pixels of the 576×1024 input |
| 4 | objectness (sigmoid already applied) |
| 5–11 | class probabilities (sigmoid already applied) |
| 12–19 | corners `x0, y0, … x3, y3`, in input pixels |
| 20–23 | per-corner visibility (sigmoid already applied) |

**Post-processing**

1. `score = objectness × max(class prob)`, and the class is the argmax.
2. Drop points below the threshold.
3. Compute the box as `xyxy = cx ± w/2, cy ± h/2`.
4. Apply **per-class** NMS with IoU 0.65.
5. Divide boxes and corners by `r`. The letterbox is at the top-left, so there is no offset to subtract.
6. Optionally apply `poly_post.postprocess`.

**TFLite and NPU targets** need the ONNX converted first (onnx2tf, a vendor toolchain…). This has not been tested. The graph uses only standard ops: conv, SiLU, concat, reshape and exp. If the converter struggles with the final decoding, export without it and decode outside the graph.

### 2.4 Option C: PyTorch checkpoint

This option makes sense only if the target system already runs PyTorch.

Requirements:

- YOLOX 0.3.0, commit `6ddff4824372906469a7fae2dc3206c7aa4bbaee`;
- `torch`, `torchvision` and `supervision`;
- the `stamp/yolox_poly/` package. For inference, `predict.py`, `model.py` and `head.py` are enough.

```python
from stamp.yolox_poly.predict import YOLOXPolyPredictor
from deploy.ground_polygon import keypoints_to_polygon_detections
from deploy.poly_post import postprocess, parse_merge, merge_ids

pred = YOLOXPolyPredictor("best_ckpt.pth", device="cpu")    # or "cuda:0", fp16=True
kp = pred.predict(rgb, threshold=0.4)       # NOTE: expects RGB (like RFDETRInference) and returns sv.KeyPoints
detections = keypoints_to_polygon_detections(kp)
names = pred.class_names
detections = postprocess(detections, merge_ids(names, parse_merge("van=car")), names, 0.7)
```

### 2.5 Validating an integration

1. Run the two reference images with the defaults: threshold 0.4, NMS 0.7, `van=car`.
2. Compare with `<image>_yolox_onnx_cpu.json`. You should get **3 and 16 detections**, with the same classes, and boxes and corners within 1 px.

For reference: on 52 images at threshold 0.3, the ONNX model (via `yolox_poly_onnx.py`) and the `.pth` (via PyTorch) gave the same 1149 detections, with differences under 0.001 px.

### 2.6 Re-exporting (other input size or opset)

```bash
python tools/export_yolox_poly.py best_ckpt.pth models/yolox_s_fp32_576x1024.onnx --check-image deploy/reference/video_frame2000.jpg
python tools/export_yolox_poly.py best_ckpt.pth models/yolox_s_fp32_448x800.onnx --input 448x800   # multiples of 32
```

- At the end, the script compares ONNX Runtime with PyTorch. At 576×1024 the maximum difference is 0.0004 px.
- **A new input size does not require retraining.** The model was trained with multi-scale inputs from 416×736 to 736×1312. Small-object accuracy drops at smaller sizes, so check it with `tools/eval_poly.py --yolox-input HxW` first.
- **CPU speed** (i7-7700K, ONNX Runtime, pre + network + post): 246 ms at 576×1024 and 130 ms at 448×800.
- **INT8 and FP16 have not been tested.**

### 2.7 Pitfalls (different from RF-DETR)

- **Do not normalise the input; keep it in 0–255.** With RF-DETR's preprocessing (divide by 255 + ImageNet mean/std), the model detects **nothing**.
- **Use BGR, not RGB.** RGB still detects objects, so the error is easy to miss, but accuracy drops.
  - The exception is `YOLOXPolyPredictor.predict()` (PyTorch), which takes RGB so it can be swapped for `RFDETRInference`.
- **Letterbox; do not stretch.** On 16:9 frames this makes no difference. On other aspect ratios, stretching distorts the objects.
- **Outputs are in pixels of the 576×1024 input.** Divide them by `r`. With a centred letterbox, also subtract the offset.
- **NMS is not part of the graph.** Without it you get dozens of boxes per object.
- **Sigmoids are already applied** in the graph. Do not apply them again.
- **Keep the `.json` metadata next to the `.onnx`** if your runtime cannot read ONNX metadata.
