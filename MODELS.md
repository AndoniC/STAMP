# Models

Everything about the models in STAMP: where they come from, how the polygon versions are built on top of the upstream
repositories, which file formats and precisions exist, how the size variants are handled and where each model reads
its class names from.

For running the models in another project see [docs/deployment.md](docs/deployment.md). For the method itself see
[docs/method.md](docs/method.md).

**Contents**

1. [Two families](#1-two-families)
2. [Upstream repositories and checkpoints](#2-upstream-repositories-and-checkpoints)
3. [RF-DETR-Poly: a patched rf-detr](#3-rf-detr-poly-a-patched-rf-detr)
4. [YOLOX-Poly: subclasses, no patches](#4-yolox-poly-subclasses-no-patches)
5. [Formats and precisions](#5-formats-and-precisions)
6. [Size variants and input resolution](#6-size-variants-and-input-resolution)
7. [Class names](#7-class-names)
8. [How the tools pick the runtime](#8-how-the-tools-pick-the-runtime)
9. [Post-processing shared by every model](#9-post-processing-shared-by-every-model)
10. [Models in Docker and in the web demo](#10-models-in-docker-and-in-the-web-demo)
11. [Checklist: which files travel with a model](#11-checklist-which-files-travel-with-a-model)

---

## 1. Two families

Both families predict, for every object, a 2D box and the **4 ordered corners of its footprint on the ground**
(`front_left, front_right, rear_right, rear_left`). Both return the same `sv.Detections` and share the evaluation,
video and web tools.

| | RF-DETR-Poly | YOLOX-Poly |
|---|---|---|
| Base | `roboflow/rf-detr` (DINOv2 backbone + DETR decoder) | `Megvii-BaseDetection/YOLOX` (CNN) |
| How the polygon is added | **Patches** to rf-detr (`patches/rf-detr/`) | **Subclasses** in `stamp/yolox_poly/`. The installed YOLOX is not modified |
| Best on | NVIDIA GPU (TensorRT FP16) | CPU, integrated GPU, NPU (ONNX) |
| Training | `tools/train_poly.py` | `tools/train_yolox_poly.py` |
| Export | `tools/export_poly.py` (ONNX FP32/FP16/INT8, TensorRT FP32/FP16/INT8) | `tools/export_yolox_poly.py` (ONNX FP32) |
| Inference outside STAMP | `deploy/poly_infer.py` (`PolyDetector`) | `deploy/yolox_poly_onnx.py` (`YOLOXPolyONNX`) |

Plain box detectors also load in the tools: RF-DETR detection `.pth`, `.onnx` or `.trt` files. They are drawn with boxes
only.

---

## 2. Upstream repositories and checkpoints

### 2.1 Repositories

| Repository | Version | Where it is installed | What STAMP does to it |
|---|---|---|---|
| [`roboflow/rf-detr`](https://github.com/roboflow/rf-detr) | commit `d5069fc4` | Docker: cloned into `/opt/rf-detr`, installed in `site-packages`. Windows/host: `third_party/rf-detr` (`scripts/setup_rfdetr.{sh,bat}`) | 4 patches from `patches/rf-detr/` ([§3](#3-rf-detr-poly-a-patched-rf-detr)) |
| [`Megvii-BaseDetection/YOLOX`](https://github.com/Megvii-BaseDetection/YOLOX) | commit `6ddff48` | Docker: `pip install --no-deps` from GitHub. Its own requirements pin packages without Python 3.12 wheels, and the rest come from `requirements/` | Nothing: STAMP subclasses it ([§4](#4-yolox-poly-subclasses-no-patches)) |

Where the patched rf-detr ends up in the image, and how to change it: [INSTALL.md §2.5](INSTALL.md#25-where-the-patched-rf-detr-lives-in-the-image).

### 2.2 Starting weights (used only to train)

| Model | Starting weights | Where they come from |
|---|---|---|
| `RFDETRPoly` (`--size poly`) | rf-detr **keypoint preview** (17 COCO person keypoints). Its keypoint head is reused and resized to 4 corners | Downloaded by rf-detr on first use |
| `RFDETRPolyNano` … `Large` | rf-detr **detection** weights of that size: `rf-detr-nano.pth`, `rf-detr-small.pth`, `rf-detr-medium.pth`, `rf-detr-large-2026.pth`. The corner head starts from scratch | Downloaded by rf-detr on first use |
| YOLOX-Poly | Official YOLOX COCO weights (e.g. `yolox_s.pth`, release 0.1.1rc0). Each class's classifier row starts from the matching COCO class (`person`, `car`→`car`/`van`, `truck`, `bus`, `bicycle`, `motorcycle`) | **Not downloaded**: pass the file with `train_yolox_poly.py --pretrained yolox_s.pth` |

rf-detr downloads go to `RF_HOME`:
- Docker: `/models_cache/rfdetr`, the host folder `MODELS_CACHE` (default `./models/cache`);
- Windows: `%USERPROFILE%\.roboflow\models\`.

### 2.3 Checkpoints written by training

| Training | Files in `OUTPUT_DIR` | Which one to use |
|---|---|---|
| `train_poly.py` (rf-detr trainer) | `checkpoint_best_total.pth`, `last.ckpt` (full state, for `--resume`), `checkpoint_<N>.ckpt`, `metrics.csv` | `checkpoint_best_total.pth` for inference and export |
| `train_yolox_poly.py` (YOLOX trainer) | `best_ckpt.pth` (best polygon AP on `valid`), `latest_ckpt.pth`, `last_epoch_ckpt.pth`, `train_log.txt`, `metrics.csv` | `best_ckpt.pth` |

A `.pth` keeps the weights in FP32 and records what is needed to rebuild the model ([§6](#6-size-variants-and-input-resolution),
[§7](#7-class-names)). It is the file to fine-tune from, to export again and to keep. Exported files can always be
regenerated from it.

### 2.4 Released models

The reference models (DAIR-V2X-I, 7 classes) are in the [GitHub releases](https://github.com/AndoniC/STAMP/releases). The
list and naming are in [models/README.md](models/README.md): `rfdetr_poly_e25.pth`, `rfdetr_nano.pth`, `yolox_s.pth`
and the files exported from them.

---

## 3. RF-DETR-Poly: a patched rf-detr

### 3.1 What the model is

There is no new layer. rf-detr already has a keypoint model (`RFDETRKeypointPreview`: GroupPose decoder, one token per
keypoint). `RFDETRPoly` is that model with:
- **4 keypoints per class**, the footprint corners, instead of COCO's 17;
- its own classes (the classification head is resized, as in any fine-tuning);
- training settings for corners: keep corners outside the image, flip pairs `[0, 1, 2, 3]`, OKS sigma 0.05.

Each corner token gives `x, y`, a *findable* logit, a *visible* logit, a 2D precision (Cholesky factor, so the model
also predicts each corner's uncertainty) and a contribution to the class score. Details, loss and matcher:
[docs/method.md](docs/method.md#rf-detr-with-a-footprint-head-rfdetrpoly).

### 3.2 The patches

Applied in order on top of commit `d5069fc4` (`patches/rf-detr/`):

| Patch | Files in rf-detr | What it does |
|---|---|---|
| `0001` datasets | `config.py`, `datasets/*`, `training/module_data.py` | `TrainConfig.keypoint_keep_out_of_image`: augmentations keep labelled corners that fall outside the image (visible ones go from `v=2` to `v=1`) instead of zeroing them. Needed for objects cut by the image border. Passed to DataLoader workers through the `RFDETR_KEYPOINT_KEEP_OUT_OF_IMAGE` environment variable |
| `0002` models | `__init__.py`, `config.py`, `detr.py`, `variants.py` | `RFDETRPoly` (`RFDETRPolyConfig` + `PolyTrainConfig`). Loading the 17-keypoint preview weights resizes the head to 4. Registered in `rfdetr.__all__` and in the checkpoint name map, so `from_checkpoint` reloads trained models as `RFDETRPoly` |
| `0003` visualize | `visualize/ground_polygon.py` | `keypoints_to_polygon_detections()` (`sv.KeyPoints` → `sv.Detections` with `data["polygon"]`) and `draw_ground_polygons()` |
| `0004` models | `config.py`, `detr.py`, `variants.py` | `RFDETRPolyNano`, `Small`, `Medium` and `Large`: each detection size with the 4-corner head. 100 queries instead of 300 (the keypoint branch runs per query and corner). Also registered for `from_checkpoint` |

### 3.3 What is needed at inference time

- **Training and export** need the patched rf-detr (`RFDETRPoly` and `from_checkpoint`).
- **Inference** does not. For inference `RFDETRPoly` is just `RFDETRKeypointPreview(num_classes=7, num_keypoints_per_class=[4]*7)`:
  - `.onnx` and `.trt` run with the original rf-detr ≥ `d7d7e4ca` (`rfdetr.inference.RFDETRInference`), or with no rf-detr at all using the numpy decoder `deploy/raw_decode.py`;
  - `.pth` with the original rf-detr: `deploy/poly_infer.py` rebuilds it as `RFDETRKeypointPreview` from the `model_config` stored in the checkpoint;
  - `deploy/ground_polygon.py` is a copy of patch `0003`, so the polygon helpers work without the patches.

Checked against the original rf-detr `d5069fc4`: `.trt` identical, `.onnx` and `.pth` within 0.6 px
([docs/deployment.md](docs/deployment.md)).

### 3.4 What STAMP adds around it

| Where | What |
|---|---|
| `tools/video_poly.py` → `PolyModel` | One `predict()` for `.pth`, `.onnx` and `.trt` ([§8](#8-how-the-tools-pick-the-runtime)). It converts `sv.KeyPoints` to polygons and applies the shared post-processing |
| `PolyModel` (`cpu_resize`) | rf-detr ONNX: the frame is resized to the network size in uint8 with OpenCV before `predict()`, and the results are mapped back to the original pixels. rf-detr would otherwise convert the **full** frame to float on the CPU, which at 2688×1512 costs more than the network. `--no-cpu-resize` (web: "RF-DETR ONNX: preproceso original de rfdetr") restores rf-detr's own path |
| `PolyModel` (`compile`) | `.pth`: `native.inference(compile=True)` traces the network with TorchScript. `--no-compile` turns it off |
| `tools/export_poly.py` (`onnx_fp16`) | Traces the network in half precision, with the deformable-attention sampler kept in FP32 ([§5.3](#53-rf-detr-poly-precisions)) |
| `stamp/postprocess.py` | Class merge and class-agnostic NMS ([§9](#9-post-processing-shared-by-every-model)) |

---

## 4. YOLOX-Poly: subclasses, no patches

YOLOX has extension points for this (the `Exp`, the head and the dataset are replaced by subclassing), so the polygon
branch lives entirely in `stamp/yolox_poly/` and the installed YOLOX stays as it is.

| File | Class | Base class | What it adds |
|---|---|---|---|
| `head.py` | `YOLOXPolyHead` | `YOLOXHead` | Corner branch (two 3×3 convs + 1×1): 8 coordinates and 4 visibility logits per grid point. Output per point `[box 4, obj 1, classes C, corners 8, vis 4]`; the first `5 + C` channels are YOLOX's own, so its post-processing and box evaluator still work. Loss: L1 + OKS + visibility BCE |
| `model.py` | `YOLOXPoly` | `YOLOX` | Model, size presets (`SIZES`) and loading of the COCO weights (`load_coco_pretrained`) |
| `exp.py` | `PolyExp` | `yolox.exp.Exp` | Sizes, input, dataset, evaluator. Reads the class names from the dataset ([§7](#7-class-names)) |
| `data.py` | `PolyCOCODataset`, `PolyMosaicDetection` | `CacheDataset`, `MosaicDetection` | COCO keypoints dataset; mosaic, mixup, affine, flip and letterbox also move the corners |
| `evaluate.py` | `PolyEvaluator` | — | Polygon AP and box AP; the best checkpoint is chosen by polygon AP |
| `predict.py` | `YOLOXPolyPredictor` | — | Loads a checkpoint and predicts with the same interface as `RFDETRInference.predict()` (returns `sv.KeyPoints`) |

`tools/train_yolox_poly.py` subclasses YOLOX's `Trainer` as `PolyTrainer`:
- it keeps the targets in FP32 under `--fp16`, because in FP16 a corner at x ≈ 1000 px rounds to 0.5–1 px;
- it saves `poly_meta` in every checkpoint: class names, input size, YOLOX size, corner names.

`poly_meta` is how every tool recognises a YOLOX-Poly file, `.pth` or `.onnx` ([§8](#8-how-the-tools-pick-the-runtime)).

Pre-processing is YOLOX's own, not rf-detr's: **BGR**, letterbox keeping the aspect ratio (top-left, grey 114 padding),
values 0–255 without normalisation.

More: [docs/yolox_poly.md](docs/yolox_poly.md).

---

## 5. Formats and precisions

### 5.1 Overview

| Family | Format | Written by | Runs with | Precision decided | Precision read from |
|---|---|---|---|---|---|
| RF-DETR-Poly | `.pth` | `train_poly.py` | PyTorch + patched rf-detr (or `deploy/poly_infer.py`) | **At run time**: `--precision fp32\|fp16` (web: "Precisión (.pth)"). FP16 needs CUDA | The option |
| RF-DETR-Poly | `.onnx` | `export_poly.py` | ONNX Runtime via `RFDETRInference` (CUDA provider if available, else CPU) | **At export** (`onnx`, `onnx_fp16`, `onnx_int8`) | The **file name** (`fp16`/`int8` in it, else FP32). Only a label for the panel |
| RF-DETR-Poly | `.trt` / `.engine` | `export_poly.py` | TensorRT via `RFDETRInference` (GPU only) | **At export** (`trt_fp32`, `trt_fp16`, `trt_int8`) | `<name>.json` → `build.precision`, else the file name. Only a label |
| YOLOX-Poly | `.pth` | `train_yolox_poly.py` | PyTorch + YOLOX + `stamp/yolox_poly` | **At run time**: `fp32\|fp16`. FP16 needs CUDA | The option |
| YOLOX-Poly | `.onnx` | `export_yolox_poly.py` | ONNX Runtime directly, numpy pre/post (`deploy/yolox_poly_onnx.py`). No YOLOX or PyTorch needed | Always FP32 | — |

Not available:
- **INT8 from a `.pth`:** export to ONNX or TensorRT.
- **TensorRT for YOLOX-Poly:** STAMP's `.trt` path loads rf-detr engines only.
- **FP16 or INT8 ONNX for YOLOX-Poly:** `export_yolox_poly.py` writes FP32 only.

The `--precision` option (and the web's "Precisión (.pth)") **only acts on `.pth`**. For exported files it is ignored with a
warning, because the precision is inside the file.

### 5.2 When precision matters

| Stage | What happens |
|---|---|
| Training | rf-detr: its trainer's settings. YOLOX: `--fp16` = mixed precision (autocast) with FP32 targets. Both **save FP32 weights** |
| Export | The precision of `.onnx` and `.trt` is fixed here. INT8 needs `--calibration IMAGES_DIR` (≈300 images of the deployment domain) |
| Inference | Only `.pth` chooses: FP32 or FP16 (CUDA). Exported files run as they were built |

### 5.3 RF-DETR-Poly precisions

`export_poly.py --formats …` (all from the same `.pth`):

| `--formats` | File | Notes |
|---|---|---|
| `onnx` | `model.onnx` | FP32. Portable; the format for CPUs |
| `onnx_fp16` | `model_fp16.onnx` | FP16 weights and compute behind an FP32 interface, so it loads like `model.onnx`. It is traced from the network in half precision (converting a finished FP32 graph does not work for rf-detr). `GridSample`, the deformable-attention sampler, stays in FP32: ONNX Runtime has no FP16 CUDA kernel for it, and in FP16 its nodes fell back to the CPU. Faster on GPU, NPU or iGPU; **slower on CPU** |
| `onnx_int8` | `model_int8.onnx` | Static QDQ INT8 on the matrix multiplications, calibrated. −2 AP and no speed-up on CUDA |
| `trt_fp32` / `trt_fp16` | `model_fp32.trt` / `model_fp16.trt` | **FP16 is the recommended format**: same AP as FP32 |
| `trt_int8` | `model_int8.trt` | Backbone and decoder INT8, the rest FP16, calibrated. −0.7 AP and no faster than FP16 with TensorRT 10.13 |

Measured accuracy and speed: [docs/deployment.md §1.6](docs/deployment.md#16-precisions-and-rebuilding-engines).

**TensorRT engines are tied to the machine**: they only run on the GPU architecture and TensorRT version they were built
with. The released engines were built on an RTX 3060 with TensorRT 10.13. The Docker image has TensorRT 10.4, and this
server has a Tesla T4. Build engines **inside the container, on the machine that will run them**, from the `.pth`:

```bash
docker compose run --rm stamp python3.12 tools/export_poly.py models/rfdetr_poly_e25.pth runs/export_768 \
    --formats trt_fp16 --resolution 768
```

`.onnx` and `.pth` are portable.

### 5.4 YOLOX-Poly precisions

- `.pth` → FP32 or FP16 at run time (FP16 on CUDA only).
- `.onnx` → FP32. The box and corner decoding are inside the graph; NMS runs outside, in numpy.
- On ONNX Runtime with CUDA, the first inferences of a session are slow: cuDNN initialisation and convolution algorithm
  search. The web shows them as "Warming up the model" and logs how long they took.

---

## 6. Size variants and input resolution

### 6.1 RF-DETR-Poly

`tools/train_poly.py --size …`:

| `--size` | Class | Default input | Patch | Decoder layers | Starting weights |
|---|---|---|---|---|---|
| `poly` (default) | `RFDETRPoly` | 576 | 12 | 4 | keypoint preview |
| `nano` | `RFDETRPolyNano` | 384 | 16 | 2 | `rf-detr-nano.pth` |
| `small` | `RFDETRPolySmall` | 512 | 16 | 3 | `rf-detr-small.pth` |
| `medium` | `RFDETRPolyMedium` | 576 | 16 | 4 | `rf-detr-medium.pth` |
| `large` | `RFDETRPolyLarge` | 704 | 16 | 4 | `rf-detr-large-2026.pth` |

How the variant travels:
- **`.pth`:** the checkpoint records its model class. `from_checkpoint` (patches `0002` and `0004`) rebuilds the right
  variant, so predict, eval, export, video and the web load it **without `--size`**.
- **`.onnx`:** the variant and its whole configuration are in the metadata (`"variant": "rfdetr-poly"`, input shape,
  patch size…). Every variant loads the same way.
- **`.trt`:** the same metadata, in `<name>.trt.rfdetr.json`.

Input resolution:
- square, a multiple of `patch_size × 2`: 24 for `poly`, 32 for the others;
- set at training with `--resolution`;
- **another resolution without retraining** (a 576 model at 768 is more accurate):
  - `.pth`: `eval_poly.py --resolution 768` or `PolyDetector(..., resolution=768)`. `video_poly.py`, `online_poly.py`
    and the web run a `.pth` at its training resolution;
  - exported files: `export_poly.py --resolution 768` fixes it in the `.onnx` or `.trt`.

### 6.2 YOLOX-Poly

`tools/train_yolox_poly.py --size …`, YOLOX's own presets (depth, width) in `stamp/yolox_poly/model.py`:

| `--size` | depth | width |
|---|---|---|
| `nano` | 0.33 | 0.25 |
| `tiny` | 0.33 | 0.375 |
| `s` (default) | 0.33 | 0.50 |
| `m` | 0.67 | 0.75 |
| `l` | 1.0 | 1.0 |

The size and the input (`--input HxW`, multiples of 32, default `576x1024`) are saved in `poly_meta`. The predictor
rebuilds the model with `build_model(num_classes, size)`, so no option is needed at inference. `export_yolox_poly.py
--input HxW` exports at another input size. `eval_poly.py --yolox-input HxW` evaluates at another size.

### 6.3 File names

`models/` uses `<model>_<subtype>_<precision>_<input>.<ext>`, e.g. `rfdetr_poly_fp16_768.trt`, `rfdetr_nano_fp32_384.onnx`,
`yolox_s_fp32_576x1024.onnx`. A `.pth` has no precision or input in its name: it is FP32 and runs at its training
resolution.

The name matters for rf-detr ONNX: the panel takes its precision from it (`fp16`, `int8`). Rename the sidecars
together with the model ([§11](#11-checklist-which-files-travel-with-a-model)).

---

## 7. Class names

The class names and their order come from the **training dataset**: the `categories` of
`train/_annotations.coco.json` (Roboflow COCO layout). They are stored with the model and read back from it. No tool
has a hard-coded list.

| Model file | Where the names are | Who reads them |
|---|---|---|
| rf-detr `.pth` | Inside the checkpoint, written by rf-detr's trainer | `from_checkpoint` → `model.class_names` |
| rf-detr `.onnx` | ONNX metadata, key `rfdetr_inference` (JSON with `class_names`, `class_id_to_name`, `num_classes`, means/stds, outputs, `num_keypoints_per_class`…) | `RFDETRInference` |
| rf-detr `.trt` | `<name>.trt.rfdetr.json` → `metadata` (same JSON plus the engine's SHA-256). **Without it the engine does not load** | `RFDETRInference` |
| YOLOX `.pth` | `poly_meta["class_names"]` in the checkpoint. `PolyExp` takes the categories of `train/_annotations.coco.json`, sorted by id | `YOLOXPolyPredictor` |
| YOLOX `.onnx` | ONNX metadata, key `poly_meta`; if the runtime cannot read ONNX metadata, `<name>.json` next to it | `deploy/yolox_poly_onnx.read_meta` |

For example, `rfdetr_poly_fp32_768.onnx` carries
`"class_names": ["person","car","van","truck","bus","bicycle","motorcycle"]`.

Ids and order:
- Model class ids start at **0**, in the order of `class_names`. COCO annotation files start at 1. `eval_poly.py`
  matches predictions to annotations **by name**, never by id.
- rf-detr COCO detectors (plain box models) return the COCO category id (gaps up to 90). `PolyModel` maps it back to
  the position in `class_names` by name.

What the names drive:
- the info panel and the web's per-class counts;
- class merging: `van=car` is applied by default (`auto`) **only if the model has both classes**. A custom merge with a
  class the model does not have is rejected;
- the colours, by class index.

---

## 8. How the tools pick the runtime

`PolyModel` (`tools/video_poly.py`) is used by `video_poly.py`, `online_poly.py` and the web API. It decides in this
order:

| Order | Condition | Runtime |
|---|---|---|
| 1 | `.pth`/`.pt` with `poly_meta` inside | PyTorch **YOLOX** (`YOLOXPolyPredictor`) |
| 2 | `.onnx` with `poly_meta` in its metadata, or a `.json` beside it whose `model` contains `yolox` | ONNX Runtime **YOLOX** (`YOLOXOnnxPredictor`, BGR input) |
| 3 | any other `.pth`/`.pt` | PyTorch **rf-detr** (`from_checkpoint` + `native.inference`) |
| 4 | any other `.onnx` | ONNX Runtime **rf-detr** (`RFDETRInference`) |
| 5 | `.trt` / `.engine` | TensorRT **rf-detr** (`RFDETRInference`) |

The extension sets the runtime; the metadata sets the family. Renaming a file to another extension does not convert it.

`--device`: `auto` (CUDA if available), `cpu` or `cuda:N`. TensorRT is GPU only. ONNX Runtime falls back to the CPU if
the CUDA provider cannot start.

---

## 9. Post-processing shared by every model

`stamp/postprocess.py` (copied as `deploy/poly_post.py`), the same for both families and every format:

1. **Class merge** (`--merge van=car`, web: "Fusionar clases"). Default `auto` = `van=car` when the model has both.
2. **Class-agnostic NMS** at IoU 0.7 (`--nms`, web: "NMS entre clases"; ≥ 1 turns it off). RF-DETR is trained without NMS but can
   give the same object twice (two classes, or two queries).
3. Drops boxes at least 90 % inside a better box of the same class.

YOLOX-Poly also has its own class-aware NMS at IoU 0.65 before this, as in YOLOX.

---

## 10. Models in Docker and in the web demo

| Folder in the container | Host folder | Contents |
|---|---|---|
| `/hostmodels/stamp` | `HOST_MODELS` (default `/demos/models/stamp`) | Models for the web and the tools. Models uploaded from the web go here |
| `/workspace/models`, `/workspace/runs` | `models/` and `runs/` of the repository | Released models, trainings |
| `/models_cache` | `MODELS_CACHE` (default `./models/cache`) | rf-detr starting weights (`RF_HOME`) |

- The web lists `.pth`, `.pt`, `.onnx`, `.trt` and `.engine` from those folders. Sidecar `.json` files are not
  listed but are read next to the model.
- The upload button next to the model accepts a model plus its `.json`, with the same name.
- The API keeps the model loaded while only the input changes. It reloads when the file changes (path or modification
  time), or when the device, precision, compile or CPU-resize options change.
- The web's **advanced options** ("Opciones avanzadas") map to `PolyModel`:
  - "Dispositivo" → `--device`;
  - "Precisión (.pth)" → `--precision`;
  - "PyTorch: sin trazado TorchScript" → `--no-compile` (rf-detr `.pth`);
  - "RF-DETR ONNX: preproceso original de rfdetr" → `--no-cpu-resize` (rf-detr `.onnx`).

---

## 11. Checklist: which files travel with a model

| Model | Files to copy together |
|---|---|
| any `.pth` | the `.pth` |
| rf-detr `.onnx` | the `.onnx` (metadata inside) |
| rf-detr `.trt` | `<name>.trt` + **`<name>.trt.rfdetr.json`** (required: classes, outputs, SHA-256) + `<name>.json` (build precision, TensorRT version, GPU; informational) |
| YOLOX `.onnx` | `<name>.onnx` + `<name>.json` (needed by runtimes that cannot read ONNX metadata) |

Rename the sidecars together with the model; for `.trt`, the SHA-256 in the sidecar does not depend on the name. A
`.trt` built on another GPU or TensorRT version will not load: export it again from the `.pth` on the target machine.
