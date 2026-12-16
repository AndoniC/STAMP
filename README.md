# STAMP

**S**ingle-view **T**ransformer and **A**lternative **M**odels for **P**olygons.

**Ground-footprint polygons for people and vehicles from a single camera.**

STAMP extends two real-time detectors, [RF-DETR](https://github.com/roboflow/rf-detr) and [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX), so that every detection carries its 2D box **and the 4 ordered corners of the object's footprint on the ground**:
- `front_left`, `front_right`, `rear_right`, `rear_left`;
- each corner with a visibility flag and, for RF-DETR, a 2D uncertainty.

With a ground-plane homography, those corners turn directly into position, heading, length and width in metres. No 3D annotation or camera calibration is needed at training time.

<p align="center">
  <img src="paper/figures/rfdetr_dair_test.jpg" width="85%" alt="STAMP footprint polygons on a DAIR-V2X-I roadside image">
  <br><em>RF-DETR + footprint head on a DAIR-V2X-I test image (TensorRT FP16). The thick edge is the front of each object.</em>
</p>

## Highlights

- **One model, one stage:** detection, class and footprint come from the same network. No crop-and-regress second stage.
- **Ordered corners:** the front edge is known, so the heading on the ground comes for free.
- **Hidden corners:** corners hidden by the object itself or by other objects are still predicted, and so are corners outside the image.
- **Five RF-DETR sizes:** `RFDETRPoly` and `RFDETRPoly{Nano, Small, Medium, Large}`, through four small patches on top of rf-detr.
- **YOLOX-Poly:** a convolution-only alternative for CPUs, NPUs and boards without an NVIDIA GPU.
- **Export:** ONNX (FP32, FP16, INT8) and TensorRT (FP32, FP16, INT8).
- **Video tool:** a GStreamer-based tool that writes annotated videos with a timing panel.
- **Metric ground plane:** from a camera calibration or point correspondences, the video tool draws a metric grid and each object's position on the ground in centimetres (calibration file format: [docs/ground_plane.md](docs/ground_plane.md)).
- **Training data:** conversion from DAIR-V2X-I 3D cuboids to the footprint format, plus a synthetic dataset for smoke tests.

## Results

DAIR-V2X-I, 7 classes (person, car, van, truck, bus, bicycle, motorcycle), 1,008 test images, 28,901 objects. Settings for all models:
- score threshold 0.3;
- class-agnostic NMS at IoU 0.7;
- latency is the network only, ONNX Runtime 1.24 FP32, measured on an RTX 3060 and an i7-7700K.

| | RFDETRPoly @768 | YOLOX-Poly-S @576×1024 | RFDETRPolyNano @384 |
|---|---|---|---|
| Objects found | **97.4 %** | 96.0 % | 90.9 % |
| Median corner error | **3.86 px** | **3.86 px** | 5.31 px |
| Mean OKS | 0.738 | **0.747** | 0.651 |
| Box AP 50:95 / 50 | 0.657 / 0.848 | **0.693 / 0.885** | 0.536 / 0.774 |
| ONNX size | 141 MB | **39.5 MB** | 117 MB |
| GPU latency | 85.9 ms | **11.9 ms** | 17.6 ms |
| CPU latency | 2426 ms | **230 ms** | 284 ms |

Which model to use:
- **NVIDIA GPU:** `RFDETRPoly` with TensorRT FP16 is the most accurate (13.6 ms for the network at 576 px).
- **CPU, NPU or anything else:** YOLOX-Poly-S has the best accuracy for its cost.

More numbers and per-class results are in [docs/results.md](docs/results.md).

## Quick start

```bash
git clone https://github.com/AndoniC/STAMP.git
cd STAMP
```

Then pick one environment (details in [INSTALL.md](INSTALL.md)):

| Environment | Command |
|---|---|
| Windows, portable Python (nothing installed system-wide) | `env\windows\create_package.bat stamp_python` |
| Docker (Windows with WSL2, or Linux) | `docker compose build` and then `docker compose run --rm stamp` |
| Web demo in Docker (browser on any PC of the network) | `docker compose build` and then `docker compose up -d`; open `http://<host>:9998` |

Run a trained model on a video. Download the models from the [releases](https://github.com/AndoniC/STAMP/releases) into `models/`, or train your own.

```bash
python tools/video_poly.py models/rfdetr_poly_fp16_768.trt input.mp4 output.mp4 --info top
python tools/video_poly.py models/yolox_s_fp32_576x1024.onnx input.mp4 output.mp4 --device cpu
python tools/video_poly.py models/rfdetr_poly_fp16_768.trt input.mp4 output.mp4 --ground calib.json   # metric ground plane
python tools/online_poly.py models/rfdetr_poly_fp16_576.trt rtsp://camera/stream --ground calib.json  # live window
```

`online_poly.py` shows the result in a window instead of writing a video. It reads a video, an image folder, one image, a local camera (`0`) or an RTSP stream. Keys: `S` ground plane, `F1` full screen, `Ctrl+P` panel position, `Space` pause, `ESC` quit. See [INSTALL.md §6.4](INSTALL.md#64-live-window-online_polypy).

### Web demo (`server/` + `web/`)

`docker compose up -d` starts two containers:

- `stamp-api` (port 5060): `server/app.py`, a Flask API around the same engine as `online_poly.py`. It draws the frame on the server (ground plane, polygons, panel) and serves it as MJPEG. As in parkedge_v1.0, it runs as a systemd service inside the container: `deploy/run_docker.sh` enables `deploy/api_docker.service` (`stamp-api.service`) and hands PID 1 to systemd. Restart only the API with `docker exec -it stamp-api systemctl restart stamp-api`. Follow its log with `docker compose logs -f stamp-api` or `docker exec -it stamp-api journalctl -u stamp-api -f`.
- `stamp-web` (port 9998): a React app served by nginx, which proxies `/api` to `stamp-api`.

From the browser you choose the model, the input and the ground JSON. Models are listed from `/hostmodels/stamp` (host `HOST_MODELS`, default `/demos/models/stamp`), `models/` and `runs/`. Inputs and ground JSONs are listed from `/hostmedia/STAMP` (host `HOST_MEDIA`, default `/demos/media/STAMP`, read-only), `media/` and `uploads/` (files uploaded from the web). The upload button next to the model sends a model (`.pth`, `.pt`, `.onnx`, `.trt`, `.engine`, plus its `.json` if it has one) to `/hostmodels/stamp` (`STAMP_MODEL_UPLOAD_DIR`); it asks before replacing a file with the same name. The input can be a video, an image folder, an image or an RTSP URL. Threshold, NMS, class merge, ground plane on/off (grid, horizon and distance marks), coordinate system on/off (the X/Y arrows and their "x 100 cm"/"y 100 cm" labels, drawn over the grid), position vectors on/off, panel position, pause and step change while the video runs. The keys are `S` (ground plane), `C` (coordinate system), `V` (vectors), `Space`, `N`, `P` and `F`.

Under the video, a timing bar (as in parkedge_v1.0) shows the moving average of each stage. The detector thread covers waiting for the frame, inference and postprocess. The drawing thread covers floor, detections, vectors, panel, resize and JPEG. The two run in parallel, so the frame rate is set by the longer bar.

The server messages panel under the video has the same controls as parkedge_v1.0: filter, auto-scroll, no-focus, pause, select all, copy and clear (clearing also empties the list on the server, `DELETE /api/logs`).

The device selector in the top bar lists other STAMP APIs (`server/devices.json`) and shows which ones are online. CORS is on, so one web can control any of them. `stamp-api` is privileged (systemd needs it), so local USB cameras (`/dev/video*`) are visible without mapping them. Set `UID`/`GID` in `.env`: the service runs with them, so `uploads/` and `server/*.json` belong to you.

For development without Docker, run `python3.12 server/app.py` (port 5002). For the web, run `cd web && npm install && STAMP_DEV_API=http://localhost:5002 npm start` (port 3000).

Use it from Python:

```python
import cv2
from deploy.poly_infer import PolyDetector              # RF-DETR: .pth, .onnx or .trt
from deploy.ground_polygon import draw_ground_polygons

detector = PolyDetector("models/rfdetr_poly_fp16_768.trt")
image = cv2.imread("image.jpg")
detections = detector(image)                # supervision.Detections
detections.data["polygon"]                  # (N, 4, 2) px: front_left, front_right, rear_right, rear_left
cv2.imwrite("out.jpg", draw_ground_polygons(image, detections))
```

Train on your own data (COCO keypoints with 4 corners per object; see [docs/annotation.md](docs/annotation.md)):

```bash
python tools/train_poly.py data/my_dataset runs/my_model --size nano --epochs 30 --batch-size 4 --grad-accum 2
python tools/eval_poly.py runs/my_model/checkpoint_best_total.pth data/my_dataset/test --ap --nms 0.7 --contain 0.9
python tools/export_poly.py runs/my_model/checkpoint_best_total.pth runs/my_model/export --formats onnx,onnx_fp16
```

The full workflow (dataset, training, export, inference, video) is in [INSTALL.md](INSTALL.md).

## How it works

- **Representation:** the footprint is 4 keypoints in a fixed order, defined in the object's own frame. Visibility `v` is `2` (visible), `1` (hidden or out of the image, position estimated) or `0` (cannot be inferred). Horizontal flips swap left and right (`flip_idx = [1, 0, 3, 2]`). See [docs/annotation.md](docs/annotation.md).
- **RF-DETR:**
  - reuses the GroupPose keypoint decoder of RF-DETR's keypoint model;
  - each corner gets a position relative to the box, a visibility logit and a Cholesky-parametrised 2D precision;
  - the corners are trained with L1 plus a Gaussian negative log-likelihood;
  - the patches keep corners that leave the image after augmentation, instead of dropping them.
- **YOLOX-Poly:** adds a corner branch to the YOLOX head (8 coordinates and 4 visibility logits per anchor) with L1, OKS and BCE losses. The installed YOLOX is not modified.
- **Why the footprint instead of the bottom of the box:** the bottom-centre of a box is biased for long or oblique vehicles. The footprint gives the true contact area, whose image-to-ground homography is exact. See [docs/method.md](docs/method.md).

## Repository layout

```text
STAMP/
├── stamp/                 Python library: post-processing (NMS, class merging), ground-plane homography, YOLOX-Poly
├── server/                Web API (Flask) around the online_poly.py engine: MJPEG stream, live parameters, devices
├── web/                   React app for the web demo (built and served by nginx in the stamp-web container)
├── tools/                 Command-line tools: train, evaluate, export, predict, video, live window, dataset checks
│   └── datasets/          DAIR-V2X-I download and conversion to the footprint format
├── deploy/                Self-contained inference for other projects (works with the original rf-detr), reference outputs
├── patches/rf-detr/       The 4 patches that add RFDETRPoly to roboflow/rf-detr (base commit d5069fc4)
├── scripts/               setup_rfdetr.{bat,sh}: clone rf-detr into third_party/ and apply the patches
├── env/windows/           Portable Windows environment (create_package.bat) and its checks
├── docker/                Dockerfile (CUDA 12.8, Python 3.12); docker-compose.yaml is at the root
├── requirements/          Pinned requirements for Windows and Docker
├── docs/                  Annotation convention, method, ground-plane calibration, dataset, results, deployment, YOLOX-Poly
├── paper/                 LaTeX sources of the accompanying article
├── models/                Exported models (not versioned; see models/README.md)
├── INSTALL.md             Installation and step-by-step usage
└── LICENSE.txt            MIT
```

`data/`, `runs/`, `media/`, `third_party/` and the environment folders are created locally and ignored by git.

## Documentation

| Document | Contents |
|---|---|
| [INSTALL.md](INSTALL.md) | Environments (portable Windows, Docker on Windows and Linux), training step by step, export, inference examples, videos |
| [docs/annotation.md](docs/annotation.md) | Corner order, visibility, occlusions, COCO keypoints format |
| [docs/method.md](docs/method.md) | Model changes, loss, ground homography |
| [docs/ground_plane.md](docs/ground_plane.md) | Ground-plane calibration JSON for `video_poly.py --ground`: forms, keys, units, conventions, examples |
| [docs/dair_v2x_i.md](docs/dair_v2x_i.md) | Converting DAIR-V2X-I 3D cuboids to footprints |
| [docs/yolox_poly.md](docs/yolox_poly.md) | YOLOX-Poly design and training |
| [docs/deployment.md](docs/deployment.md) | Using the models in another project, raw outputs, runtimes |
| [docs/results.md](docs/results.md) | Detailed results and speed |
| [MODELS.md](MODELS.md) | Everything about the models: upstream repos and checkpoints, rf-detr patches and YOLOX subclasses, formats and precisions, size variants, class names |
| [ERRORS.md](ERRORS.md) | Known errors and their fixes (Docker build, web demo, …), in Spanish |

## Citation

If you use STAMP, please cite it (see also [CITATION.cff](CITATION.cff)):

```bibtex
@software{cortes2026stamp,
  author  = {Cort{\'e}s Vidal, Andoni and Barandiar{\'a}n Martirena, Javier},
  title   = {{STAMP}: Single-view Transformer and Alternative Models for Polygons},
  year    = {2026},
  url     = {https://github.com/AndoniC/STAMP}
}
```

## License

The STAMP code is released under the [MIT License](LICENSE.txt).

Third-party components keep their own licenses:
- **rf-detr:** Apache-2.0. The files in `patches/rf-detr/` modify it. `RFDETRPoly` starts from rf-detr's keypoint-preview weights.
- **YOLOX:** Apache-2.0.
- **DAIR-V2X-I:** the dataset is not redistributed here. Check its terms of use before using models trained on it outside research.

## Acknowledgements

- [RF-DETR](https://github.com/roboflow/rf-detr) by Roboflow, and [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) by Megvii.
- [DAIR-V2X](https://github.com/AIR-THU/DAIR-V2X) by Tsinghua AIR and Baidu Apollo.
- [GStreamer](https://gstreamer.freedesktop.org/) for video input and output.
