# Installation and usage

This guide covers:
1. setting up an environment;
2. the full workflow: train, export, run inference and make videos.

| Environment | When | Section |
|---|---|---|
| **Portable Python on Windows** (`stamp_python\`) | Windows PC with an NVIDIA GPU. Nothing is installed system-wide | [1](#1-windows-portable-python) |
| **Docker on Windows** (Docker Desktop + WSL2) | Windows, with the same Linux environment as servers | [2](#2-docker-windows-and-linux) |
| **Docker on Linux** | Linux servers or workstations with an NVIDIA GPU | [2](#2-docker-windows-and-linux) |

Then: [3. Training](#3-training), [4. Export](#4-export-a-trained-model), [5. Inference](#5-inference-with-code-examples) and [6. Videos with GStreamer](#6-annotated-videos-with-gstreamer).

**About rf-detr.** STAMP needs rf-detr with the `RFDETRPoly` models, which is `roboflow/rf-detr` at commit `d5069fc4` plus the 4 patches in `patches/rf-detr/`. Both environments build it automatically:
- `scripts/setup_rfdetr.{bat,sh}` clones it into `third_party/rf-detr` and applies the patches;
- the Dockerfile does the same inside the image (where it ends up and how to change it: [2.5](#25-where-the-patched-rf-detr-lives-in-the-image)).

---

## 1. Windows: portable Python

### 1.1 Requirements

- **System:** Windows 10/11, 64-bit.
- **GPU:** an NVIDIA GPU with a recent driver that supports **CUDA 12.8**. CUDA and cuDNN do not need to be installed, because torch ships them. Without a GPU everything runs on the CPU, but training is not practical.
- **Tools in `PATH`:** `git`, `curl` (included in Windows 10/11) and [7-Zip](https://www.7-zip.org).
- **Disk:** about 25 GB free for the environment, plus space for datasets and trainings.
- **Internet:** needed to build the environment and to download pretrained weights the first time.

### 1.2 Build the environment (once)

From a `cmd` or PowerShell window at the repository root:

```bat
env\windows\create_package.bat stamp_python
:: unattended:
env\windows\create_package.bat stamp_python --non-interactive
```

It creates `stamp_python\` and `gstreamer\` at the repository root. The steps:
1. Installs an embedded Python 3.12.2.
2. Installs `requirements\windows.txt`: torch 2.9.1 + CUDA 12.8, TensorRT 10.13, YOLOX…
3. Builds the patched rf-detr in `third_party\rf-detr` and installs it in editable mode, together with STAMP.
4. Replaces `onnxruntime` with `onnxruntime-gpu` 1.24.4.
5. Copies a portable GStreamer 1.28.1.
6. Checks everything with `env\windows\verify_portable.py`.

It downloads several GB and takes a while.

> Do not `pip install` other packages into `stamp_python\` by hand. If one brings back `onnxruntime` (CPU), ONNX stops using the GPU. Fix it with:
> ```powershell
> .\stamp_python\python.exe -m pip uninstall -y onnxruntime
> .\stamp_python\python.exe -m pip install --no-deps -r requirements\onnxruntime-gpu.txt
> ```

### 1.3 Check the environment

```powershell
cd C:\path\to\STAMP
$PY = ".\stamp_python\python.exe"
$env:PYTHONIOENCODING = "utf-8"      # logs with non-ASCII characters
& $PY env\windows\verify_portable.py
```

It must finish without errors and list:
- torch with CUDA;
- ONNX Runtime with `CUDAExecutionProvider`;
- TensorRT;
- `rfdetr` with `RFDETRPoly`.

### 1.4 Running the tools

Every command in this guide runs **from the repository root**:

```powershell
& $PY tools\<tool>.py <arguments>
```

- **Copying to another PC:** the folder is self-contained, so copying it to another Windows PC is enough. TensorRT engines (`.trt`) are the exception: export them again on each GPU ([4](#4-export-a-trained-model)).
- **`PYTHONPATH`:** the embedded Python ignores it. The tools add the repository root to `sys.path` themselves. In your own scripts, either run them from the repository root after `pip install -e .`, which `create_package.bat` already did, or add `sys.path.insert(0, r"C:\path\to\STAMP")`.

---

## 2. Docker: Windows and Linux

`docker/Dockerfile` is the Linux counterpart of `create_package.bat`:
- Ubuntu 22.04, CUDA 12.8 and Python 3.12;
- torch 2.9.1 and YOLOX;
- the patched rf-detr, cloned and patched during the build;
- onnxruntime-gpu and GStreamer from apt (with x264);
- STAMP itself in `/app`.

### 2.1 Requirements

| | Windows | Linux |
|---|---|---|
| Docker | Docker Desktop with the **WSL2** backend | Docker Engine + the `docker compose` plugin |
| GPU | NVIDIA Windows driver with WSL2 GPU support (Docker Desktop uses it automatically) | NVIDIA driver + **NVIDIA Container Toolkit** ([guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit)) |
| Check | `docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu22.04 nvidia-smi` | same |

### 2.2 Configuration (optional)

`docker-compose.yaml` works as is on both systems. These variables can be set in the shell or in a `.env` file next to it:

| Variable | Default | Purpose |
|---|---|---|
| `UID`, `GID` | `1000` | User inside the container. On Linux, set them to `$(id -u)` and `$(id -g)` so the files written to the repository belong to you |
| `GPU` | `0` | GPU index, or `all` |
| `MODELS_CACHE` | `./models/cache` | Host folder where the pretrained weights are downloaded (`RF_HOME`) |
| `HOST_MODELS` | `/demos/models/stamp` | Host folder with the models, mounted at `/hostmodels/stamp` |
| `HOST_MEDIA` | `/demos/media/STAMP` | Host folder with videos, images and ground JSONs, mounted read-only at `/hostmedia/STAMP` |

The repository is mounted read-write at `/workspace`, so data, runs and models written there persist on the host.

### 2.3 Build and enter

From the repository root:

```bash
docker compose build              # first time: ~20-30 min
docker compose run --rm stamp     # bash inside the container, in /workspace (= the repository)
```

`.dockerignore` only sends these to the build context:
- `requirements/`, `docker/` and `patches/`;
- `pyproject.toml`, `README.md` and `LICENSE.txt`;
- `stamp/`, `tools/` and `deploy/`.

Datasets, runs and models never enter the image.

### 2.4 Running the tools in the container

```bash
python3.12 tools/<tool>.py <arguments>
```

The examples below use Windows syntax (`& $PY tools\...`). In the container:
- write `python3.12 tools/...`;
- use `/` in paths.

For example:

```bash
python3.12 -u tools/train_poly.py data/my_dataset runs/my_model_nano --size nano --epochs 30 \
    --batch-size 4 --grad-accum 2 --num-workers 4 2>&1 | tee runs/my_model_nano.log
```

Differences with Windows:
- **TensorRT** is 10.4 in the image (10.13 on Windows). Engines built on Windows do not load in the container: export them inside it. `.onnx` and `.pth` files are portable.
- **GStreamer** comes from the system (apt); the `gstreamer\` folder is only for Windows.
- **DataLoader workers** (`--num-workers 4`) work on Linux. The Windows trainings used `0`.
- **Live window** (`video_poly.py --show`): needs X11 on a Linux host (run `xhost +local:` first). On Docker Desktop for Windows, write the video and open it afterwards.

### 2.5 Where the patched rf-detr lives in the image

`docker/Dockerfile` builds it during `docker compose build`:

1. It clones `roboflow/rf-detr` into **`/opt/rf-detr`**, at commit `d5069fc4`.
2. It applies the 4 patches of `patches/rf-detr/` as commits on a branch named `stamp-ground-polygon`.
3. It installs it with `pip install "/opt/rf-detr[plus,train,onnx]"`. This is a regular install, not an editable one: pip copies the package into Python 3.12's `site-packages`.

The code that runs (in training, `video_poly.py`, `online_poly.py` and the web API `stamp-api`) is that copy in `site-packages`, not `/opt/rf-detr`. To see where it is and which patches it has:

```bash
docker exec stamp-api python3.12 -c "import rfdetr; print(rfdetr.__file__)"
docker exec stamp-api git -C /opt/rf-detr log --oneline -5      # the 4 patches, as commits
```

The patches:

| Patch | Adds |
|---|---|
| `0001` | Datasets: option to keep keypoints that fall outside the image |
| `0002` | `RFDETRPoly`: the ground-footprint polygon head |
| `0003` | Helpers to draw the polygons (`draw_ground_polygons`, `keypoints_to_polygon_detections`) |
| `0004` | Size variants: Nano, Small, Medium, Large |

**Changing rf-detr.** Edits made inside the container are lost when it is recreated. Editing `/opt/rf-detr` has no effect anyway, because the install is not editable. `patches/rf-detr/` in the repository is the source of truth:

```bash
scripts/setup_rfdetr.sh                      # host copy in third_party/rf-detr (same commit + patches)
# ... edit and commit in third_party/rf-detr ...
git -C third_party/rf-detr format-patch d5069fc4 -o "$PWD/patches/rf-detr"
docker compose build                         # rebuilds from the rf-detr layer onwards
```

Delete the old `.patch` files first if the number or names of the patches change.

---

## 3. Training

### 3.1 Models

All models output the same thing (box + 4 corners) and share the evaluation, export and video tools.

**RF-DETR with footprint** (`tools/train_poly.py --size ...`):

| `--size` | Class | Default input | Starting weights | Notes |
|---|---|---|---|---|
| `poly` (default) | `RFDETRPoly` | 576 (multiple of 24) | rf-detr keypoint-preview (its keypoint head is reused) | Most accurate on NVIDIA GPUs; even better inferred at 768 without retraining |
| `nano` | `RFDETRPolyNano` | 384 (multiple of 32) | `rf-detr-nano.pth` (COCO detection) | Fastest RF-DETR |
| `small` | `RFDETRPolySmall` | 512 | `rf-detr-small.pth` | |
| `medium` | `RFDETRPolyMedium` | 576 | `rf-detr-medium.pth` | |
| `large` | `RFDETRPolyLarge` | 704 | `rf-detr-large-2026.pth` | |

Starting weights download automatically on first use:
- on Windows, to `%USERPROFILE%\.roboflow\models\`;
- in Docker, to `MODELS_CACHE`.

In `nano`…`large` the corner head starts from scratch, so the polygon AP stays at 0 for the first couple of epochs.

**YOLOX-Poly** (`tools/train_yolox_poly.py --size ...`): YOLOX with a footprint branch. It is convolution-only and recommended for **devices without an NVIDIA GPU** (CPU, NPU, OpenVINO).

| `--size` | COCO starting weights (`--pretrained`) |
|---|---|
| `nano`, `tiny`, `s`, `m`, `l` | `yolox_nano.pth`, `yolox_tiny.pth`, `yolox_s.pth`, `yolox_m.pth`, `yolox_l.pth` from the [YOLOX 0.1.1rc0 release](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0). Download the one you need (e.g. into `models/`) |

Reference results are in the [README](README.md#results) and in [docs/results.md](docs/results.md).

### 3.2 Input dataset

**Format: COCO keypoints in the Roboflow folder layout.** Both trainers and `eval_poly.py` read it.

```text
data/my_dataset/
├── train/
│   ├── _annotations.coco.json
│   └── *.jpg            (images in the same folder; "file_name" is relative to it)
├── valid/
│   ├── _annotations.coco.json
│   └── *.jpg
└── test/
    ├── _annotations.coco.json
    └── *.jpg
```

All three splits are required:
- `valid/` selects the best checkpoint;
- `test/` is what `eval_poly.py` reports on.

Each `_annotations.coco.json`:

```json
{
  "images": [
    {"id": 1, "file_name": "000123.jpg", "width": 1920, "height": 1080}
  ],
  "categories": [
    {"id": 1, "name": "person", "keypoints": ["front_left", "front_right", "rear_right", "rear_left"], "skeleton": [[1,2],[2,3],[3,4],[4,1]]},
    {"id": 2, "name": "car",    "keypoints": ["front_left", "front_right", "rear_right", "rear_left"], "skeleton": [[1,2],[2,3],[3,4],[4,1]]}
  ],
  "annotations": [
    {
      "id": 1, "image_id": 1, "category_id": 2, "iscrowd": 0,
      "bbox": [412.0, 230.0, 260.0, 150.0],
      "area": 39000.0,
      "num_keypoints": 4,
      "keypoints": [430.0, 372.0, 2,  618.0, 380.0, 2,  660.0, 330.0, 1,  470.0, 322.0, 1]
    }
  ]
}
```

Rules:
- **`bbox`:** `[x, y, width, height]` in pixels, covering the visible part of the object only.
- **`keypoints`:** exactly **4 points** `x, y, v` in image pixels, always in the order `front_left, front_right, rear_right, rear_left`. They are the corners of the object's base on the ground, with left and right **of the object itself**, not of the image. The front is the vehicle's nose, or the direction a person faces.
- **Visibility `v`:**
  - `2`: the corner is visible;
  - `1`: the corner is hidden or estimated, and is still annotated at its estimated position;
  - `0`: only when it cannot be estimated at all.
- **Corners outside the image** (object cut by the border): annotate them with out-of-range coordinates (negative, or beyond the width or height) and `v=1`. Training keeps them.
- **Classes:** any set. The number of classes comes from `train/`. Every category has the same 4 keypoints.
- **People:** the base is a small rectangle under the feet, as wide as the shoulders.
- **Annotation `id`s** start at 1: the COCO evaluator reserves 0.

The full convention (occlusions, hard cases, CVAT setup) is in [docs/annotation.md](docs/annotation.md). Any tool that exports COCO keypoints works: CVAT, Roboflow, Label Studio.

**Ready-made data:**
- `tools/datasets/` downloads **DAIR-V2X-I** (roadside cameras, 3D cuboids) and converts it to this format: 7 classes, 5042/1008/1008 images. See [docs/dair_v2x_i.md](docs/dair_v2x_i.md).
- `tools/make_synthetic_dataset.py` generates a small **synthetic** dataset to test the pipeline:

  ```powershell
  & $PY tools\make_synthetic_dataset.py data\synthetic --train 200 --valid 40 --test 20
  ```

### 3.3 Step by step: RF-DETR with footprint

**Step 0. Console** (Windows; for Docker see [2.4](#24-running-the-tools-in-the-container)):

```powershell
cd C:\path\to\STAMP
$PY = ".\stamp_python\python.exe"
$env:PYTHONIOENCODING = "utf-8"
```

**Step 1. Check the annotations by eye.** The tool draws boxes (green) and polygons (magenta) in grids:
- corner 0 has the largest dot;
- visible corners are white and estimated ones black.

Check above all that the front edge goes from corner 0 to corner 1.

```powershell
& $PY tools\check_annotations.py data\my_dataset\train runs\check_train --limit 40
```

**Step 2. Short test (optional, a few minutes).** Checks that the chosen size starts, downloads its weights and fits in the GPU:

```powershell
& $PY -u tools\train_poly.py data\my_dataset runs\smoke_nano --size nano --epochs 1 --batch-size 4 --grad-accum 1 --num-workers 0
```

**Step 3. Train.** Keep the log in a file so you can follow it:

```powershell
# RFDETRPoly (576 px): the most accurate model
& $PY -u tools\train_poly.py data\my_dataset runs\my_model_576 --epochs 30 --batch-size 2 --grad-accum 4 --num-workers 0 *> runs\my_model_576.log
# Nano (384 px)
& $PY -u tools\train_poly.py data\my_dataset runs\my_model_nano --size nano --epochs 30 --batch-size 4 --grad-accum 2 --num-workers 0 *> runs\my_model_nano.log
```

| Option | Purpose |
|---|---|
| `--size poly\|nano\|small\|medium\|large` | Architecture ([3.1](#31-models)) |
| `--epochs N` | 25–30 on DAIR-V2X-I |
| `--batch-size B --grad-accum A` | Effective batch = B × A (8 in our runs). If it does not fit in the GPU, lower B and raise A |
| `--resolution N` | Square input; multiple of 24 for `poly`, 32 for the others. Default: the size's own |
| `--lr 1e-4` | Learning rate |
| `--lr-drop N` | Divide the LR by 10 from epoch N+1 on |
| `--pretrain WEIGHTS.pth` | Start from a previous checkpoint **of the same size**, e.g. to fine-tune on new data |
| `--resume [CKPT]` | Continue a stopped run, by default from `OUTPUT\last.ckpt`. Use the same command and options |
| `--num-classes N` | Default: the categories in `train/` |
| `--device cuda\|cuda:N\|cpu` | Default: automatic |
| `--num-workers N` | DataLoader workers (`0` on Windows, `4` on Linux) |

**Step 4. Follow the training** from another console. It shows the metrics per epoch, the pace, the estimated end time, errors and VRAM use:

```powershell
& $PY tools\watch_train.py runs\my_model_576 --log runs\my_model_576.log --gpu
& $PY tools\watch_train.py runs\my_model_576 --status     # one summary and exit
```

When it finishes, `runs\my_model_576\` contains:
- **`checkpoint_best_total.pth`**, the best model on `valid`, which is the one to use;
- `last.ckpt`, the full state, for `--resume`;
- `metrics.csv` and `training_config.json`.

The checkpoint records its architecture, so later tools do not need `--size`.

**Step 5. Evaluate on test:**

```powershell
& $PY tools\eval_poly.py runs\my_model_576\checkpoint_best_total.pth data\my_dataset\test --per-class --ap --nms 0.7 --contain 0.9
# Same model inferred at a higher resolution, without retraining (.pth only)
& $PY tools\eval_poly.py runs\my_model_576\checkpoint_best_total.pth data\my_dataset\test --resolution 768 --ap --nms 0.7 --contain 0.9 --quiet
```

It reports:
- the corner error in pixels, for visible and estimated corners;
- the OKS;
- the polygons that fit better rotated 180° or mirrored;
- with `--ap`, the COCO box AP;
- with `--per-class`, the breakdown per class.

`--merge van=car` evaluates with merged classes.

> **Windows pitfall:** `CUDA out of memory` with plenty of free VRAM, or `DefaultCPUAllocator: not enough memory`, usually comes from Windows' committed memory, not from the GPU. Close browsers and Docker Desktop, and do not run other heavy jobs at the same time.

### 3.4 Step by step: YOLOX-Poly

Same dataset and console (Step 0 above). Put the COCO weights, e.g. `yolox_s.pth`, in `models/`.

```powershell
# Short test
& $PY tools\train_yolox_poly.py data\my_dataset runs\yolox_smoke --pretrained models\yolox_s.pth --max-iters 400 --workers 0
# Full training (reference model: 100 epochs, about 10 h on an RTX 3060)
& $PY -u tools\train_yolox_poly.py data\my_dataset runs\my_yolox_s --size s --input 576x1024 --pretrained models\yolox_s.pth `
    --epochs 100 --batch-size 8 --workers 6 --fp16 --eval-interval 5 *> runs\my_yolox_s.log
# Continue a stopped run: same command with --resume and without --pretrained
```

| Option | Purpose |
|---|---|
| `--size nano\|tiny\|s\|m\|l` | YOLOX size; `--pretrained` must be the COCO `.pth` of the same size |
| `--input HxW` | Input size (multiples of 32). Default `576x1024` (16:9); match your cameras' aspect ratio |
| `--fp16` | Mixed precision (faster, less VRAM) |
| `--multiscale N` | ±N×32 px random input size (0 = off) |
| `--no-aug-epochs N` | Last N epochs without mosaic or mixup |
| `--cache ram\|disk` | Cache the resized training images |
| `--eval-interval N` | Evaluate on `valid` every N epochs |
| `--max-iters N` | Stop after N iterations (smoke test) |

Outputs in `runs\my_yolox_s\`:
- **`best_ckpt.pth`**, the best polygon AP on `valid`;
- `latest_ckpt.pth`;
- `metrics.csv` and `train_log.txt`.

Evaluate with the same metrics as RF-DETR:

```powershell
& $PY tools\eval_poly.py runs\my_yolox_s\best_ckpt.pth data\my_dataset\test --ap --nms 0.7 --contain 0.9 --quiet --fp16
```

Design details are in [docs/yolox_poly.md](docs/yolox_poly.md).

---

## 4. Export a trained model

### 4.1 RF-DETR with footprint: `export_poly.py`

```powershell
# ONNX FP32 and FP16 (portable: any machine with ONNX Runtime)
& $PY tools\export_poly.py runs\my_model_576\checkpoint_best_total.pth runs\my_model_576\export --formats onnx,onnx_fp16
# TensorRT FP32 and FP16 (NVIDIA only; export on the machine that will run it)
& $PY tools\export_poly.py runs\my_model_576\checkpoint_best_total.pth runs\my_model_576\export --formats trt_fp32,trt_fp16
# INT8 (needs domain images for calibration)
& $PY tools\export_poly.py runs\my_model_576\checkpoint_best_total.pth runs\my_model_576\export `
    --formats onnx_int8,trt_int8 --calibration data\my_dataset\train --calibration-images 300
# Another input size without retraining (e.g. a 576 model at 768)
& $PY tools\export_poly.py runs\my_model_576\checkpoint_best_total.pth runs\my_model_576\export_768 --resolution 768 --formats onnx,trt_fp16
```

| `--formats` | File | Runtime | When |
|---|---|---|---|
| `onnx` | `model.onnx` | ONNX Runtime (CUDA or CPU) | Portable; the format for CPUs |
| `onnx_fp16` | `model_fp16.onnx` | ONNX Runtime | Half the size; faster on GPU, NPU or iGPU, **slower on CPU** |
| `onnx_int8` | `model_int8.onnx` | ONNX Runtime | INT8 in the matrix multiplications; no speed-up on CUDA |
| `trt_fp32` / `trt_fp16` | `model_fp32.trt` / `model_fp16.trt` | TensorRT | NVIDIA GPU. FP16 is the fastest option at the same accuracy |
| `trt_int8` | `model_int8.trt` | TensorRT | NVIDIA GPU, with calibration |

- **ONNX metadata:** the ONNX files carry the classes, normalisation and outputs inside.
- **Files that go with a `.trt`:** each engine is written with `model_*.trt.rfdetr.json` and `model_*.json`, and both **must travel with it**.
- **A `.trt` only runs on the GPU model and TensorRT version it was built with.** On another machine, or in Docker, export it again from the `.pth`.

### 4.2 YOLOX-Poly: `export_yolox_poly.py`

```powershell
& $PY tools\export_yolox_poly.py runs\my_yolox_s\best_ckpt.pth runs\my_yolox_s\export\yolox_poly.onnx --check-image deploy\reference\video_frame2000.jpg
# Another input (multiples of 32): smaller is faster and worse on small objects
& $PY tools\export_yolox_poly.py runs\my_yolox_s\best_ckpt.pth runs\my_yolox_s\export\yolox_poly_448x800.onnx --input 448x800
```

- **Graph:** the box and corner decoding are inside the graph; NMS runs outside, in Python.
- **Metadata:** a `.json` with the same name is written next to the `.onnx` and must go with it.
- **Check:** `--check-image` compares ONNX Runtime with PyTorch on that image.
- **FP16:** `--fp16` exports the network in half precision (traced on CUDA when available), at half the size.
  - Input, output and the decoding to pixels stay float32, so every runtime that loads the FP32 model loads it unchanged; the metadata says `"precision": "fp16"`.
  - Tested against the FP32 ONNX on 100 test images (7-class YOLOX-S): same detections and classes, 0.03 px median box difference and 0.02 px corner difference; 19.9 vs 39.5 MB; 22 vs 36 ms per image with ONNX Runtime CUDA on an RTX 3060.

### 4.3 Naming convention

`models/` keeps exported models as `<model>_<subtype>_<precision>_<input>.<ext>`, for example:
- `rfdetr_poly_fp16_768.trt`;
- `rfdetr_nano_fp32_384.onnx`;
- `yolox_s_fp32_576x1024.onnx`.

When copying a `.trt` or a YOLOX ONNX, rename its `.json` files the same way. See [models/README.md](models/README.md).

---

## 5. Inference with code examples

Every path returns a `supervision.Detections` with:

| Field | Contents |
|---|---|
| `xyxy` | (N, 4) boxes in original-image pixels |
| `class_id`, `confidence` | (N,) class and score |
| `data["polygon"]` | (N, 4, 2) corners in pixels: `front_left, front_right, rear_right, rear_left` |
| `data["polygon_confidence"]` | (N, 4) confidence of each corner |

### 5.1 Recommended: `PolyDetector` (RF-DETR `.pth`, `.onnx` or `.trt`)

`deploy/poly_infer.py`:
- **Post-processing:** applies NMS 0.7 and merges `van` into `car`.
- **ONNX:** resizes the image to the network size before `predict()`, about 2× faster on large frames.
- **Other projects:** also works with the **original** rf-detr; copy `deploy/` (see [docs/deployment.md](docs/deployment.md)).

```python
import cv2
from deploy.poly_infer import PolyDetector              # run from the repository root, or add deploy/ to sys.path
from deploy.ground_polygon import draw_ground_polygons

det = PolyDetector("models/rfdetr_poly_fp16_768.trt")                    # TensorRT FP16
# det = PolyDetector("models/rfdetr_nano_fp32_384.onnx", device="cpu")   # ONNX on the CPU
# det = PolyDetector("runs/my_model_576/checkpoint_best_total.pth", fp16=True, resolution=768)  # PyTorch FP16 at 768
# Options: threshold=0.4, nms_iou=0.7 (None = off), merge="van=car" ("none" = off), cpu_resize=True

cap = cv2.VideoCapture("input.mp4")          # or a camera index, or an rtsp:// URL
while True:
    ok, bgr = cap.read()
    if not ok:
        break
    detections = det(bgr)
    for cls, score, poly in zip(detections.class_id, detections.confidence, detections.data["polygon"]):
        print(det.class_names[cls], round(float(score), 2), poly.round(1).tolist())   # poly: (4, 2) px
    cv2.imshow("STAMP", draw_ground_polygons(bgr, detections))
    if cv2.waitKey(1) == ord("q"):
        break
```

Command line (prints a JSON with class, confidence, box and polygon):

```powershell
& $PY deploy\poly_infer.py models\rfdetr_poly_fp16_768.trt deploy\reference\video_frame2000.jpg --out out.jpg
```

### 5.2 Directly with rf-detr: `RFDETRInference`

The same three runtimes through the patched rf-detr API, without STAMP's post-processing:

```python
import cv2
from rfdetr.inference import RFDETRInference
from rfdetr.visualize import draw_ground_polygons, keypoints_to_polygon_detections

model = RFDETRInference("models/rfdetr_poly_fp16_768.trt")                    # TensorRT (GPU)
# model = RFDETRInference("models/rfdetr_nano_fp32_384.onnx", device="auto")  # ONNX: CUDA if available ("cpu" to force)
# model = RFDETRInference("runs/my_model_576/checkpoint_best_total.pth", device="cuda:0")  # PyTorch

bgr = cv2.imread("image.jpg")
key_points = model.predict(bgr[:, :, ::-1].copy(), threshold=0.4, include_source_image=False)  # expects RGB
detections = keypoints_to_polygon_detections(key_points)
for cls, score, poly in zip(detections.class_id, detections.confidence, detections.data["polygon"]):
    print(model.class_names[cls], round(float(score), 2), poly.round(1).tolist())
cv2.imwrite("out.jpg", draw_ground_polygons(bgr, detections))
```

### 5.3 YOLOX-Poly ONNX without PyTorch or YOLOX

`deploy/yolox_poly_onnx.py` only needs numpy, OpenCV, onnxruntime and supervision, so it is the one for boards without an NVIDIA GPU:

```python
import cv2
from deploy.yolox_poly_onnx import YOLOXPolyONNX
from deploy.ground_polygon import draw_ground_polygons

det = YOLOXPolyONNX("models/yolox_s_fp32_576x1024.onnx")   # CPU by default; providers=[...] for CUDA/OpenVINO/DirectML
bgr = cv2.imread("image.jpg")
detections = det(bgr)                                      # same fields as PolyDetector
cv2.imwrite("out.jpg", draw_ground_polygons(bgr, detections))
```

With another runtime (OpenVINO, TFLite, an NPU SDK…), run the graph yourself and use `preprocess()` and `decode()` from the same file; the example is in its header.

YOLOX checkpoint (PyTorch, not exported):

```python
from stamp.yolox_poly.predict import YOLOXPolyPredictor
from rfdetr.visualize import keypoints_to_polygon_detections

det = YOLOXPolyPredictor("runs/my_yolox_s/best_ckpt.pth", device="cuda:0", fp16=True)
detections = keypoints_to_polygon_detections(det.predict("image.jpg", threshold=0.4))
```

### 5.4 A folder of images

```powershell
& $PY tools\predict_poly.py runs\my_model_576\checkpoint_best_total.pth data\some_images runs\my_model_576\pred --threshold 0.4 --merge van=car
```

It writes the annotated images and a `predictions.json`.

---

## 6. Annotated videos with GStreamer

`tools/video_poly.py` reads a video, a URI (`rtsp://`, `http://`, `file://`) or a folder of images through GStreamer. It writes an annotated video with:
- the boxes and footprint polygons;
- an information panel: model, runtime, precision, device, detections per class, inference time and FPS.

It runs `gst-launch-1.0` as a subprocess, so the GStreamer Python bindings are not needed:
- on Windows it uses the portable `gstreamer\` folder;
- in Docker/Linux, the apt one.

### 6.1 One model

```powershell
& $PY tools\video_poly.py MODEL INPUT OUTPUT.mp4 [options]

# Examples
& $PY tools\video_poly.py models\rfdetr_poly_fp16_768.trt media\video.mp4 runs\videos\poly_768_trt.mp4
& $PY tools\video_poly.py models\yolox_s_fp32_576x1024.onnx media\video.mp4 runs\videos\yolox.mp4 --device cpu
& $PY tools\video_poly.py runs\my_model_576\checkpoint_best_total.pth media\video.mp4 runs\videos\test.mp4 --precision fp16 --max-frames 300
& $PY tools\video_poly.py models\rfdetr_nano_fp32_384.onnx rtsp://camera/stream runs\videos\camera.mp4 --max-frames 1000
```

**`MODEL`:** the file extension selects the runtime.

| Extension | Runtime | Models | Precision |
|---|---|---|---|
| `.pth` | PyTorch | RF-DETR footprint checkpoint (any size) or YOLOX-Poly `best_ckpt.pth` | `--precision fp32\|fp16` |
| `.onnx` | ONNX Runtime | Exported RF-DETR footprint or YOLOX-Poly model | From the file |
| `.trt` | TensorRT | Exported RF-DETR footprint model | From the engine |

Plain RF-DETR box detectors are accepted too; they are drawn without a polygon.

| Option | Default | Purpose |
|---|---|---|
| `--info top\|left\|overlay` | `top` | Panel position: above the image, on the left, or over the image |
| `--threshold` | 0.4 | Score threshold |
| `--nms IOU` | 0.7 | Class-agnostic NMS against duplicates; `--nms 1` or `--all-classes` turn it off |
| `--merge` | `van=car` | Class merging; `none` turns it off; `van=car,motorcycle=bicycle` also merges two-wheelers. A pair whose source class the model does not have (a model trained with `--classes fine_merged`) is skipped |
| `--device auto\|cpu\|cuda:0` | `auto` | Device (`.pth` and `.onnx`) |
| `--max-frames N` | all | Only process N frames |
| `--fps F` | the input's | Force the output FPS (image folders: 10 by default) |
| `--encoder x264\|nvh264\|openh264` | `x264` | H.264 encoder (`nvh264` = the GPU's NVENC) |
| `--reader` / `--writer gstreamer\|opencv` | `gstreamer` | Use OpenCV instead of GStreamer |
| `--panel-size`, `--font-scale` | | Panel and font size |
| `--show` | | Live window (`q` to stop) |
| `--no-cpu-resize` | | RF-DETR ONNX: turn off the resize before `predict()` (original, slower path) |

**Outputs:**
- **Container:** chosen by the output extension: `.mp4`, `.mkv`, `.mov` or `.avi`.
- **Timing summary:** `OUTPUT.mp4.stats.json` is written next to the video, with the mean, median and p95 inference time and the model and total FPS.
- **What "inference" means:** in the panel it includes pre-processing, network and post-processing on the full frame. It is therefore higher than the network-only latency in the README.

### 6.2 Ground plane: metric grid and object positions (`--ground`)

With a calibration JSON, `video_poly.py` computes the ground homography and draws, on the image:
- **a metric grid:**
  - lines parallel to the X axis are red and lines parallel to the Y axis are green;
  - the 50 cm lines are dashed and faint, and the metre lines are solid and stronger;
  - the lines `y = 0` (X axis) and `x = 0` (Y axis) are wider;
  - every line runs to its vanishing point or leaves the image;
  - far away, lines that would be closer than 14 px (50 cm) or 10 px (metre) are not drawn.
- **the horizon and the vanishing points:**
  - the horizon is a white line;
  - each vanishing point of the grid that falls inside the image is circled and labelled.
- **the axes:** arrows from (0, 0) to (100, 0) in red and from (0, 0) to (0, 100) in green.
- **distance marks every 5 m** from the origin: under the X axis ("−5 m", "5 m", …) and to the right of the Y axis ("5 m", "10 m", …). Towards the horizon, a mark that would overlap the previous one is skipped.
- **three vectors per object**, where (cx, cy) is the centre of its footprint polygon on the ground. For a box-only detector it is the centre of the bottom edge of the box. Each vector has a black outline so it stands out from the grid.
  - origin → (cx, cy), in yellow;
  - (0, cy) → (cx, cy), parallel to X, in magenta;
  - (cx, 0) → (cx, cy), parallel to Y, in cyan.

Every vector is labelled with its length in centimetres, written along the vector.

**Drawing order:** first the floor (grid, horizon, vanishing points, axes and distance marks), then the detections (boxes and footprint polygons), then the position vectors.

**Detections over the grid:**
- they are drawn thicker, with a black outline and a stronger fill;
- they use their own class palette, without the red and green of the grid or the magenta, cyan and yellow of the vectors: person white, car orange, truck blue, bus violet, bicycle peach, motorcycle steel blue;
- the panel uses the same colours;
- without `--ground`, the usual palette and line widths are kept.

```bash
python tools/video_poly.py models/rfdetr_poly_fp16_768.trt media/video.mp4 media/out/video_ground.mp4 --ground media/video.json
```

The JSON can take one of three forms. Lengths are in cm, unless `"units": "m"` or `"mm"` is given. The full reference of the file, with every key, default, error message and an example of each form, is [docs/ground_plane.md](docs/ground_plane.md).

| Form | Keys | Origin (0, 0) |
|---|---|---|
| Camera | `K` (3x3), `height`, `angles: {tilt, roll, yaw}` (degrees) | ground point under the camera |
| Camera, explicit extrinsics | `K`, `R` (3x3, world→camera), `t`, optional `ground_z` | world origin, ground at Z = `ground_z` |
| Point correspondences | `points: {image: [[u, v], …], ground: [[x, y], …]}`, at least 4 | the one in your ground coordinates |
| Matrix | `homography` (3x3, ground→image; `"direction": "image_to_ground"` for the inverse) | the one in the matrix |

**Camera form**

```json
{"K": [[2527.45, 0, 1344], [0, 2527.45, 756], [0, 0, 1]], "d": [0, 0, 0, 0, 0],
 "img_size": [2688, 1512], "height": 508, "angles": {"tilt": -15.0, "roll": 0.0, "yaw": 0.0}}
```

With all angles at 0, the camera is level and looks along +Y. X points to its right and Z up.
- `tilt` **negative looks down**. `pitch` is accepted as a synonym.
- `yaw` positive turns the camera towards +X. `pan` is accepted as a synonym.
- `roll` positive turns the camera clockwise around its optical axis, as seen from behind it.

**Optional keys, in every form**

| Key | Effect |
|---|---|
| `img_size` | Size of the calibration image. A video of another resolution is scaled |
| `origin` or `displacement` (`[x, y]` or `{"x": .., "y": ..}`) | Moves (0, 0) to that ground point, given in the calibration's coordinates. With the camera form the default origin, under the camera, is usually outside the image, so the axes are not visible. Example: `"displacement": {"x": 0, "y": 1000}` puts the origin 10 m in front of the camera |
| `grid: {step, major, max_distance, ticks}` | Grid spacing, spacing of the stronger lines, how far to draw, and spacing of the distance marks on the axes (defaults 50, 100, 5000 and 500 cm; `ticks: 0` turns the marks off). `ticks` can also go at the top level, one value for both axes (`"ticks": 1000`) or one per axis (`{"x": 500, "y": 1000}` or `[500, 1000]`; a missing axis keeps 500). Any other value (text, `true`, a list of 3…) stops with a clear error. The marks are drawn once and copied onto each frame, so a small spacing costs only at startup |
| `axes` | Length of the axes (default 100 cm) |
| `labels: {vanishing_point, horizon}` | Texts drawn on the image (defaults `"vanishing point"` and `"horizon"`), e.g. `{"vanishing_point": "punto de fuga", "horizon": "horizonte"}` |

**Notes**
- **Is the origin visible?** The ground point at the bottom edge of the image must be closer to the camera than the origin. For the example camera (508 cm high, tilt −15°), the bottom edge is about 825 cm in front of the camera, so `displacement` must be larger than about 830 cm in `y`. With 1000 cm the origin sits about 220 px above the bottom edge.
- **Startup log:** the console prints the source of the homography and the image row of the horizon. With point correspondences it also prints the reprojection RMS.
- **Lens distortion:** if `d` is non-zero, it is removed from the detection points before projecting them to the ground. The grid and the vectors are still drawn with the pinhole model.
- **Accuracy:** the distances are only as good as the calibration. The `height` sets the scale.

### 6.3 Every model in a folder

`tools/make_videos.ps1` (Windows) and `tools/make_videos.sh` (Linux/Docker) process one video with every `.onnx`/`.trt` in `models/`. They write `models/videos/<model>_<ext>.mp4`, e.g. `rfdetr_nano_fp16_384_onnx.mp4`, with its `.stats.json` and `.log`. Existing videos are skipped unless forced.

```powershell
powershell -ExecutionPolicy Bypass -File tools\make_videos.ps1 -Video media\video.mp4
powershell -ExecutionPolicy Bypass -File tools\make_videos.ps1 -Video media\video.mp4 -Filter "rfdetr_*.onnx" -Force
```

```bash
tools/make_videos.sh media/video.mp4                 # MODELS_DIR and OUT_DIR are optional 2nd and 3rd arguments
FORCE=1 tools/make_videos.sh media/video.mp4 models models/videos
```

The `.trt` files built on Windows do not run in Docker: export them inside the container first.

### 6.4 Live window: `online_poly.py`

`tools/online_poly.py` runs the same model, postprocess, panel and ground drawing as `video_poly.py` (it imports them from there), but shows the frames in a window instead of writing a video.

```powershell
& $PY tools\online_poly.py MODEL INPUT [options]

# Examples
& $PY tools\online_poly.py models\rfdetr_poly_fp16_576.trt media\video.mp4 --ground media\video.json
& $PY tools\online_poly.py models\rfdetr_poly_fp16_576.trt data\images\              # folder, 10 images/s (--fps)
& $PY tools\online_poly.py models\rfdetr_poly_fp16_576.trt data\images\frame_0001.jpg
& $PY tools\online_poly.py models\rfdetr_nano_fp16_384.onnx 0 --camera-size 1280x720  # local camera 0
& $PY tools\online_poly.py models\rfdetr_poly_fp16_576.trt rtsp://user:pass@192.168.1.10/stream1 --fullscreen
```

| INPUT | What it does |
|---|---|
| video file | Played at its own frame rate. `--no-sync` plays it as fast as possible. |
| image folder | Shown at `--fps` (10 by default). |
| one image | Stays on screen until ESC; the keys still work. |
| `0`, `1`, … | Local camera (DirectShow on Windows). `--camera-size WxH` asks the camera for that size. |
| `rtsp://`, `rtsps://`, `rtmp://`, `udp://`, `srt://`, `http://` | Network stream (GStreamer; `--reader opencv` uses FFmpeg through OpenCV instead). |

Keys (window focused):

| Key | Action |
|---|---|
| `S` | Show / hide the ground plane (needs `--ground`). |
| `F1` | Full screen on / off. `--fullscreen` starts in full screen. |
| `Ctrl+P` | Move the panel: top → left → overlay → top. `--info` sets the first position. |
| `Space` | Pause / resume. While paused, `N` shows the next frame (files and folders). |
| `ESC` | Quit. Closing the window also quits. |

How it works:
- **Threads:** inference runs in a background thread. Drawing and display stay in the main thread, because OpenCV windows must. With the 2688×1512 test video, the TensorRT FP16 576 model and the ground plane, this raised the shown rate from 5.8 to 9.9 FPS on an RTX 3060. Drawing costs about 55 ms per frame at that size: floor 11 ms, detections 22 ms, vectors 14 ms, panel 6 ms.
- **Live sources** (cameras and streams): a reader thread keeps only the newest frame, and the inference thread keeps only its newest result. When the model is slower than the camera, old frames are dropped, so the delay does not grow. The console prints how many frames were dropped.
- **Files and folders** are never skipped. While paused, the reader waits.
- **Window:** resizable. The frame is letterboxed into the window and keeps its aspect ratio. The window first opens at up to 90 % of the screen. The pause label is drawn on the image, so pausing does not change the window size.
- **Panel:** with `--ground` it has an extra `Ground: on/off` line. The colours follow `video_poly.py`: the ground palette whenever `--ground` is given.
- **Docker / Linux:** needs a display (X11). See the note about `video_poly.py --show` in section 2.4.
