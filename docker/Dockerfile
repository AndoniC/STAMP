# ─────────────────────────────────────────────────────────────────────────────
# STAMP: RF-DETR / YOLOX with a 4-corner ground-footprint polygon head
# Base: NVIDIA CUDA 12.8 devel + Ubuntu 22.04 + Python 3.12
#
# Linux counterpart of env/windows/create_package.bat:
#   1. Python 3.12 (deadsnakes PPA) and pip
#   2. torch 2.9.1 + torchvision 0.24.1 (CUDA 12.8)
#   3. requirements/docker.txt
#   4. YOLOX (Megvii) from GitHub (--no-deps)
#   5. GStreamer (gst-launch-1.0 for tools/video_poly.py, x264 included) + PyGObject
#   6. roboflow/rf-detr d5069fc4 + patches/rf-detr (RFDETRPoly) instead of the PyPI rfdetr
#   7. onnxruntime-gpu instead of onnxruntime (ONNX on the GPU)
#   8. Flask + flask-cors for the web API (requirements/api.txt, server/app.py)
#   9. systemd: stamp-api runs the API as a service (deploy/api_docker.service, deploy/run_docker.sh)
#  10. STAMP itself (stamp/, tools/, deploy/) in /app, installed with --no-deps
#
# Build from the repository root:  docker compose build   (or: docker build -f docker/Dockerfile .)
# .dockerignore only lets requirements/, docker/, patches/, pyproject.toml, stamp/, tools/ and deploy/ through.
# ─────────────────────────────────────────────────────────────────────────────
FROM nvidia/cuda:12.8.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CUDA_HOME=/usr/local/cuda \
    # Low parallelism: with more jobs nvcc exhausts WSL2 RAM and crashes BuildKit
    MAX_JOBS=2 \
    NVCC_THREADS=1

# ── System packages ───────────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common \
        curl \
        git \
        # OpenGL / display (needed at runtime by headless OpenCV)
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender-dev \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3.12 \
        python3.12-dev \
        python3.12-venv \
    && curl -sS https://bootstrap.pypa.io/get-pip.py | python3.12 \
    && rm -rf /var/lib/apt/lists/*

# ── pip / build tools ─────────────────────────────────────────────────────────
RUN python3.12 -m pip install --upgrade pip setuptools wheel ninja

# ── PyTorch 2.9.1 with CUDA 12.8 ─────────────────────────────────────────────
RUN python3.12 -m pip install \
    torch==2.9.1 \
    torchvision==0.24.1 \
    --index-url https://download.pytorch.org/whl/cu128

# ── Remaining dependencies ────────────────────────────────────────────────────
# Constraints so that rfdetr does not replace torch with the CUDA 13 build from PyPI.
COPY requirements/docker.txt /tmp/requirements_docker.txt
RUN printf "torch==2.9.1\ntorchvision==0.24.1\n" > /tmp/constraints.txt \
    && python3.12 -m pip install -r /tmp/requirements_docker.txt \
        -c /tmp/constraints.txt \
        --extra-index-url https://download.pytorch.org/whl/cu128

# ── YOLOX (Megvii) ───────────────────────────────────────────────────────────
# --no-deps: its requirements pin thop 0.1.1
# and onnx-simplifier==0.4.10 (no wheel for Python 3.12); thop and onnxsim are already installed.
# loguru and tabulate come from requirements/docker.txt.
# --no-build-isolation: setup.py builds FastCOCOEval against the installed torch.
ARG YOLOX_COMMIT=6ddff4824372906469a7fae2dc3206c7aa4bbaee
RUN git clone https://github.com/Megvii-BaseDetection/YOLOX.git /tmp/YOLOX \
    && git -C /tmp/YOLOX checkout ${YOLOX_COMMIT} \
    && python3.12 -m pip install --no-deps --no-build-isolation /tmp/YOLOX \
    && rm -rf /tmp/YOLOX

# ── GStreamer + PyGObject ─────────────────────────────────────────────────────
# tools/video_poly.py only needs gst-launch-1.0 (gstreamer1.0-tools) and gst-discoverer-1.0 (gstreamer1.0-plugins-base-apps:
# it is not in -tools). It runs them as subprocesses and passes raw frames over stdin/stdout. x264enc is in plugins-ugly; software H.264/H.265 decoding
# is in libav. PyGObject is kept for scripts that use the Python API (gi).
# Separate layer near the end so the torch cache is not invalidated.
# python3-gi from apt is for the system Python (3.10), not 3.12, so PyGObject
# is built with pip. <3.51 because newer versions require girepository-2.0,
# which Ubuntu 22.04 does not ship. --ignore-installed because pip sees apt's python3-gi
# in /usr/lib/python3/dist-packages, treats it as installed and builds nothing.
RUN apt-get update && apt-get install -y --no-install-recommends \
        gstreamer1.0-tools \
        gstreamer1.0-plugins-base-apps \
        gstreamer1.0-plugins-base \
        gstreamer1.0-plugins-good \
        gstreamer1.0-plugins-bad \
        gstreamer1.0-plugins-ugly \
        gstreamer1.0-libav \
        gstreamer1.0-x \
        gir1.2-gstreamer-1.0 \
        gir1.2-gst-plugins-base-1.0 \
        libgirepository1.0-dev \
        libcairo2-dev \
        pkg-config \
    && rm -rf /var/lib/apt/lists/* \
    && python3.12 -m pip install --no-cache-dir --ignore-installed "PyGObject<3.51"

# ── rf-detr with RFDETRPoly: roboflow/rf-detr d5069fc4 + patches/rf-detr ──────
# requirements/docker.txt installs rfdetr 1.11.1 from PyPI (its dependencies stay in a cached layer); here it is
# replaced by the patched rf-detr, which provides RFDETRPoly (same as scripts/setup_rfdetr.sh). This goes before
# onnxruntime-gpu because rfdetr[onnx] pulls the CPU onnxruntime back in.
ARG RFDETR_COMMIT=d5069fc42be5d4e88465c9f13d3f8202395a0f64
COPY patches/rf-detr /tmp/rf-detr-patches
RUN git clone https://github.com/roboflow/rf-detr.git /opt/rf-detr \
    && git -C /opt/rf-detr checkout -q -b stamp-ground-polygon ${RFDETR_COMMIT} \
    && git -C /opt/rf-detr -c user.name=stamp -c user.email=stamp@localhost am --quiet /tmp/rf-detr-patches/*.patch \
    && python3.12 -m pip install --no-cache-dir "/opt/rf-detr[plus,train,onnx]" \
        -c /tmp/constraints.txt \
        --extra-index-url https://download.pytorch.org/whl/cu128 \
    && python3.12 -c "from rfdetr import RFDETRPoly, RFDETRPolyNano; print('RFDETRPoly OK')"

# ── onnxruntime with CUDA (ONNX on the GPU) ──────────────────────────────────
# rfdetr[onnx] installs "onnxruntime" (CPU only). onnxruntime-gpu installs
# the same Python package (onnxruntime/), so the two cannot coexist: the CPU one is
# removed and the GPU one installed (PyPI wheel for CUDA 12 + cuDNN 9, which torch already ships).
# --no-deps to leave numpy alone (pinned to 1.26.4 in requirements/docker.txt). If a later "pip install" brings
# onnxruntime back, repeat these two commands. Version in requirements/onnxruntime-gpu.txt.
COPY requirements/onnxruntime-gpu.txt /tmp/requirements_onnxruntime_gpu.txt
RUN python3.12 -m pip uninstall -y onnxruntime \
    && python3.12 -m pip install --no-cache-dir --no-deps -r /tmp/requirements_onnxruntime_gpu.txt \
    && python3.12 -c "import onnxruntime as o; p = o.get_available_providers(); print(o.__version__, p); assert 'CUDAExecutionProvider' in p" \
    && gst-inspect-1.0 x264enc > /dev/null && gst-inspect-1.0 mp4mux > /dev/null && command -v gst-discoverer-1.0 > /dev/null \
    && echo "GStreamer x264enc/mp4mux/gst-discoverer OK"

# ── Web API (server/app.py: Flask) ───────────────────────────────────────────
# Own layer after the heavy ones: changing requirements/api.txt only rebuilds from here.
# Flask needs blinker>=1.9, but apt left blinker 1.4 in /usr/lib/python3/dist-packages (distutils-installed, so pip
# fails with "Cannot uninstall blinker 1.4"). --ignore-installed installs the new one over it without uninstalling.
COPY requirements/api.txt /tmp/requirements_api.txt
RUN python3.12 -m pip install --no-cache-dir --ignore-installed "blinker>=1.9" \
    && python3.12 -m pip install --no-cache-dir -r /tmp/requirements_api.txt -c /tmp/constraints.txt \
    && python3.12 -c "import flask, flask_cors; print('Flask', flask.__version__, 'OK')"

# ── systemd (stamp-api) ──────────────────────────────────────────────────────
# stamp-api starts with deploy/run_docker.sh, which enables deploy/api_docker.service (mounted by docker-compose.yaml)
# and hands PID 1 to systemd, as parkedge_v1.0 does. No USER/CMD here: systemd has to run as root.
RUN apt-get update && apt-get install -y --no-install-recommends systemd \
    && rm -rf /var/lib/apt/lists/*

# ── STAMP ─────────────────────────────────────────────────────────────────────
# Copy of the code in /app (stamp/ installed with --no-deps: its dependencies are already in place). docker-compose.yaml
# also mounts the host repository at /workspace to use the host's version without rebuilding.
COPY pyproject.toml README.md LICENSE.txt /app/
COPY stamp/ /app/stamp/
COPY tools/ /app/tools/
COPY deploy/ /app/deploy/
RUN python3.12 -m pip install --no-cache-dir --no-deps -e /app \
    && python3.12 -c "import stamp.postprocess, stamp.yolox_poly.predict; print('STAMP OK')"

WORKDIR /app
