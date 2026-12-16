"""STAMP web API: RF-DETR / YOLOX polygon inference (online_poly.py) driven from a browser.

    python3.12 server/app.py [--host 0.0.0.0] [--port 5002]

Endpoints (all under /api; CORS on, so a web served by another machine can control this one):
    GET  /health                       alive check (the web's device list uses it)
    GET  /status                       state, run config, live params, model, source, figures of the last frame
    POST /start      {run config}      load the model (kept if unchanged) and open the input; optional "params"
    POST /stop                         stop the run (the model stays loaded)
    POST /unload                       stop and free the model
    POST /params     {live params}     threshold, nms, merge, show_ground, show_axes, show_vectors, panel, paused, jpeg_quality, max_width...
    POST /step                         next frame while paused (files and folders)
    GET  /stream                       MJPEG of the annotated frames (<img src=".../api/stream">)
    GET  /snapshot                     the last annotated frame as one JPEG
    GET  /files                        models, inputs and ground JSONs found in the configured folders
    GET  /download?path=P              a model or ground JSON from those folders; a model with sidecar .json files
                                       (TensorRT, YOLOX ONNX) comes as a .zip with them
    POST /upload     multipart "file"  save a video / image / ground JSON in the upload folder
    POST /upload_model  multipart "file" (one or more): a model (.pth .pt .onnx .trt .engine) and its optional .json
                     sidecar, saved in the model upload folder; ?overwrite=1 replaces existing files (else 409)
    GET  /logs?since=id                engine messages after that id, plus the API "session" (changes on restart)
    DELETE /logs                       empty the message list
    GET|POST|PUT|DELETE /devices       list of STAMP APIs shown in the web's device selector

Folders (environment variables, ":"-separated):
    STAMP_MODEL_DIRS    models: .pth .pt .onnx .trt .engine  (default: models:runs)
    STAMP_MEDIA_DIRS    inputs (videos, image folders, images) and ground JSONs  (default: /media:media:uploads)
    STAMP_UPLOAD_DIR    where /upload writes  (default: uploads)
    STAMP_MODEL_UPLOAD_DIR  where /upload_model writes  (default: the first of STAMP_MODEL_DIRS)
    STAMP_AUTOSTART     1 = start the last run config (server/last_run.json) when the API starts
Relative paths are taken from the repository root.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from flask import Blueprint, Flask, Response, jsonify, request, send_file, stream_with_context
from flask_cors import CORS
from werkzeug.utils import secure_filename

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import Engine, RunConfig  # noqa: E402
from gpu import GpuMonitor  # noqa: E402

SERVER_DIR = Path(__file__).resolve().parent
DEVICES_PATH = SERVER_DIR / "devices.json"
LAST_RUN_PATH = SERVER_DIR / "last_run.json"

MODEL_SUFFIXES = {".pth", ".pt", ".onnx", ".trt", ".engine"}
VIDEO_SUFFIXES = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".m4v", ".ts", ".mpg", ".mpeg", ".h264", ".h265"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
GROUND_KEYS = ("points", "homography", "K", "H")
# Folders not worth walking (big and full of irrelevant files).
SKIP_DIRS = {".git", "node_modules", "__pycache__", "checkpoints_tmp", "wandb"}
MAX_DEPTH = 4
MAX_ENTRIES = 2000


def _dirs(variable: str, default: str) -> list[Path]:
    out = []
    for item in os.environ.get(variable, default).split(":"):
        if item.strip():
            path = Path(item.strip())
            out.append(path if path.is_absolute() else ROOT / path)
    return out


MODEL_DIRS = _dirs("STAMP_MODEL_DIRS", "models:runs")
MEDIA_DIRS = _dirs("STAMP_MEDIA_DIRS", "/media:media:uploads")
UPLOAD_DIR = _dirs("STAMP_UPLOAD_DIR", "uploads")[0]
MODEL_UPLOAD_DIR = (_dirs("STAMP_MODEL_UPLOAD_DIR", "") or MODEL_DIRS or [ROOT / "models"])[0]

engine = Engine()
gpu_monitor = GpuMonitor()
app = Flask(__name__)
# Keep the model's class order in the per-class counts (Flask sorts JSON keys by default).
app.json.sort_keys = False
CORS(app)
api = Blueprint("api", __name__, url_prefix="/api")
# Browsers do not cache the status or file lists (they change under the same URL).
NO_CACHE = {"Cache-Control": "no-store"}


def _error(message: str, code: int = 400):
    return jsonify({"error": message}), code


# ------------------------------------------------------------------------------------------------------ status
@api.route("/health", methods=["GET"])
def health():
    return jsonify({"ok": True, "service": "stamp", "state": engine.state}), 200, NO_CACHE


@api.route("/status", methods=["GET"])
def status():
    return jsonify({**engine.status(), "gpu": gpu_monitor.latest()}), 200, NO_CACHE


@api.route("/logs", methods=["GET"])
def logs():
    try:
        since = int(float(request.args.get("since", 0) or 0))
    except ValueError:
        return jsonify({"error": "since must be a number"}), 400
    return jsonify({"session": engine.log_session, "logs": engine.logs_since(since)}), 200, NO_CACHE


@api.route("/logs", methods=["DELETE"])
def clear_logs():
    engine.clear_logs()
    return jsonify({"ok": True}), 200, NO_CACHE


# ----------------------------------------------------------------------------------------------------- control
@api.route("/start", methods=["POST"])
def start():
    data = request.get_json(silent=True) or {}
    try:
        params = data.pop("params", None)
        config = RunConfig.from_dict(data)
        if params:
            engine.set_params(params)
        engine.start(config)
    except (ValueError, TypeError) as error:
        return _error(str(error))
    try:
        LAST_RUN_PATH.write_text(json.dumps({**config.__dict__, "params": engine.params.__dict__}, indent=2))
    except OSError as error:
        logging.warning("cannot save %s: %s", LAST_RUN_PATH, error)
    return jsonify(engine.status()), 200


@api.route("/stop", methods=["POST"])
def stop():
    engine.stop()
    return jsonify(engine.status()), 200


@api.route("/unload", methods=["POST"])
def unload():
    engine.unload()
    return jsonify(engine.status()), 200


@api.route("/params", methods=["POST"])
def params():
    data = request.get_json(silent=True) or {}
    try:
        engine.set_params(data)
    except (ValueError, TypeError) as error:
        return _error(str(error))
    return jsonify(engine.status()), 200


@api.route("/step", methods=["POST"])
def step():
    try:
        engine.step()
    except ValueError as error:
        return _error(str(error))
    return jsonify(engine.status()), 200


@api.route("/last_run", methods=["GET"])
def last_run():
    try:
        return jsonify(json.loads(LAST_RUN_PATH.read_text())), 200, NO_CACHE
    except (OSError, ValueError):
        return jsonify({}), 200, NO_CACHE


# ------------------------------------------------------------------------------------------------------ stream
@api.route("/stream", methods=["GET"])
def stream():
    """MJPEG: one JPEG part per new annotated frame (the same frame for every viewer)."""

    def generate():
        engine.viewers += 1
        seq = 0
        last_sent = 0.0
        try:
            while True:
                jpeg, new_seq = engine.wait_jpeg(seq, timeout=1.0)
                # A new frame, or the same one again every 2 s so proxies and browsers keep the connection. Without
                # a frame yet (model loading, warm-up) a tiny placeholder goes out instead: the server only notices
                # that a client has gone when a write fails, and a viewer that never got a part stayed forever.
                if new_seq == seq and time.time() - last_sent < 2.0:
                    continue
                if jpeg is None:
                    jpeg = PLACEHOLDER_JPEG
                seq, last_sent = new_seq, time.time()
                yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpeg)).encode()
                       + b"\r\n\r\n" + jpeg + b"\r\n")
        finally:
            engine.viewers -= 1

    headers = {**NO_CACHE, "X-Accel-Buffering": "no"}
    return Response(stream_with_context(generate()), mimetype="multipart/x-mixed-replace; boundary=frame",
                    headers=headers)


# Sent by /stream while there is no frame yet (dark grey, 16x9; the web shows its own message on top).
PLACEHOLDER_JPEG = cv2.imencode(".jpg", np.full((9, 16, 3), 24, np.uint8))[1].tobytes()


@api.route("/snapshot", methods=["GET"])
def snapshot():
    jpeg, _ = engine.wait_jpeg(-1, timeout=0)
    if jpeg is None:
        # Nothing drawn yet (or nobody was watching): ask for a drawing and wait a little for it.
        jpeg, _ = engine.wait_jpeg(engine.jpeg_seq, timeout=2.0)
    if jpeg is None:
        return _error("no frame yet", 404)
    return Response(jpeg, mimetype="image/jpeg", headers=NO_CACHE)


# ------------------------------------------------------------------------------------------------------- files
def _walk(root: Path):
    """Files and folders under root, depth-limited, skipping hidden and heavy folders."""
    stack = [(root, 0)]
    count = 0
    while stack:
        folder, depth = stack.pop()
        try:
            entries = sorted(folder.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            continue
        for entry in entries:
            if entry.name.startswith(".") or entry.name in SKIP_DIRS:
                continue
            count += 1
            if count > MAX_ENTRIES:
                return
            yield entry
            if entry.is_dir() and depth + 1 < MAX_DEPTH:
                stack.append((entry, depth + 1))


def _is_ground(path: Path) -> bool:
    if path.stat().st_size > 200_000:
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return False
    return isinstance(data, dict) and any(key in data for key in GROUND_KEYS)


def _entry(path: Path, kind: str, **extra) -> dict:
    stat = path.stat()
    return {"path": str(path), "name": path.name, "kind": kind, "size": stat.st_size, "mtime": stat.st_mtime,
            **extra}


@api.route("/files", methods=["GET"])
def files():
    models, inputs, grounds = [], [], []
    seen = set()
    for root in MODEL_DIRS:
        if not root.is_dir():
            continue
        for path in _walk(root):
            if path.is_file() and path.suffix.lower() in MODEL_SUFFIXES and path not in seen:
                seen.add(path)
                models.append(_entry(path, path.suffix.lower().lstrip("."), root=str(root)))
    folders = set()
    for root in MEDIA_DIRS:
        if not root.is_dir():
            continue
        for path in _walk(root):
            if path in seen:
                continue
            seen.add(path)
            suffix = path.suffix.lower()
            if path.is_dir():
                try:
                    images = sum(1 for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
                except OSError:
                    images = 0
                if images:
                    inputs.append(_entry(path, "folder", images=images, root=str(root)))
                    folders.add(path)
            elif suffix in VIDEO_SUFFIXES:
                inputs.append(_entry(path, "video", root=str(root)))
            elif suffix in IMAGE_SUFFIXES and path.parent not in folders:
                # Images of a listed image folder are not listed one by one (the folder is enough), except in
                # the media roots themselves.
                inputs.append(_entry(path, "image", root=str(root)))
            elif suffix == ".json" and _is_ground(path):
                grounds.append(_entry(path, "ground", root=str(root)))
    return jsonify({
        "models": models,
        "inputs": inputs,
        "grounds": grounds,
        "model_dirs": [str(p) for p in MODEL_DIRS],
        "media_dirs": [str(p) for p in MEDIA_DIRS],
        "upload_dir": str(UPLOAD_DIR),
        "model_upload_dir": str(MODEL_UPLOAD_DIR),
    }), 200, NO_CACHE


@api.route("/upload", methods=["POST"])
def upload():
    file = request.files.get("file")
    if file is None or not file.filename:
        return _error("no file (multipart field 'file')")
    name = secure_filename(file.filename)
    suffix = Path(name).suffix.lower()
    if suffix not in VIDEO_SUFFIXES | IMAGE_SUFFIXES | {".json"}:
        return _error(f"unsupported file type {suffix or '(none)'}: videos, images or a ground JSON")
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    target = UPLOAD_DIR / name
    file.save(target)
    if suffix == ".json" and not _is_ground(target):
        target.unlink(missing_ok=True)
        return _error("the JSON is not a ground-plane calibration (needs points, homography or K)")
    engine.log(f"Uploaded {target}")
    return jsonify({"path": str(target), "name": name}), 200


@api.route("/upload_model", methods=["POST"])
def upload_model():
    """A model file plus, optionally, its .json sidecar (TensorRT build metadata, YOLOX-Poly meta) with the same name."""
    uploads = [f for f in request.files.getlist("file") if f and f.filename]
    if not uploads:
        return _error("no file (multipart field 'file')")
    names = [secure_filename(f.filename) for f in uploads]
    models = [n for n in names if Path(n).suffix.lower() in MODEL_SUFFIXES]
    if len(models) != 1:
        return _error(f"send exactly one model ({', '.join(sorted(MODEL_SUFFIXES))}) and, optionally, its .json")
    stem = Path(models[0]).stem
    for name in names:
        if name != models[0] and not (Path(name).suffix.lower() == ".json" and Path(name).stem == stem):
            return _error(f"{name}: only the model and its .json ({stem}.json) can go together")
    overwrite = request.args.get("overwrite", "0").lower() in ("1", "true", "yes")
    targets = [MODEL_UPLOAD_DIR / name for name in names]
    existing = [t.name for t in targets if t.exists()]
    if existing and not overwrite:
        return jsonify({"error": f"already in {MODEL_UPLOAD_DIR}: {', '.join(existing)}", "exists": existing}), 409
    try:
        MODEL_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        for upload, target in zip(uploads, targets):
            # Write to a hidden temporary name and rename: /files never lists a half-written model, and a model
            # already loaded from the old file keeps working.
            partial = target.with_name(f".{target.name}.part")
            upload.save(partial)
            os.replace(partial, target)
    except OSError as error:
        for target in targets:
            target.with_name(f".{target.name}.part").unlink(missing_ok=True)
        return _error(f"could not write in {MODEL_UPLOAD_DIR}: {error}", 500)
    model = MODEL_UPLOAD_DIR / models[0]
    engine.log(f"Model uploaded: {model}" + (f" (+ {stem}.json)" if len(targets) > 1 else ""))
    return jsonify({"path": str(model), "name": model.name, "files": [str(t) for t in targets]}), 200


# ---------------------------------------------------------------------------------------------------- download
def _allowed_file(text: str) -> Path | None:
    """``text`` resolved, if it is a file inside one of the folders the API lists (no other file can be downloaded)."""
    try:
        path = Path(text).resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    roots = [*MODEL_DIRS, MODEL_UPLOAD_DIR, *MEDIA_DIRS, UPLOAD_DIR]
    for root in roots:
        try:
            if path.is_file() and path.is_relative_to(root.resolve()):
                return path
        except OSError:
            continue
    return None


def _sidecars(path: Path) -> list[Path]:
    """Files a model needs next to it: <name>.trt.rfdetr.json and <name>.json (TensorRT), <name>.json (YOLOX ONNX)."""
    if path.suffix.lower() not in MODEL_SUFFIXES:
        return []
    candidates = [path.with_name(path.name + ".rfdetr.json"), path.with_suffix(".json")]
    return [c for c in candidates if c.is_file()]


class _ZipStream:
    """Write-only file object for zipfile that hands the written bytes to a generator (a .zip streamed as it is made)."""

    def __init__(self) -> None:
        self.chunks: list[bytes] = []
        self.offset = 0

    def write(self, data) -> int:
        self.chunks.append(bytes(data))
        self.offset += len(data)
        return len(data)

    def tell(self) -> int:
        return self.offset

    def flush(self) -> None:
        pass

    def take(self) -> bytes:
        data, self.chunks = b"".join(self.chunks), []
        return data


def _zip_files(files: list[Path]):
    import zipfile

    stream = _ZipStream()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED) as archive:  # models do not compress
        for path in files:
            with path.open("rb") as source, archive.open(zipfile.ZipInfo.from_file(path, path.name), "w",
                                                       force_zip64=True) as target:
                while chunk := source.read(1 << 20):
                    target.write(chunk)
                    yield stream.take()
    yield stream.take()


@api.route("/download", methods=["GET"])
def download():
    path = _allowed_file(request.args.get("path", ""))
    if path is None:
        return _error("not a file in the model or media folders", 404)
    sidecars = _sidecars(path)
    if not sidecars:
        return send_file(path, as_attachment=True, download_name=path.name, max_age=0)
    name = f"{path.stem}.zip"
    headers = {**NO_CACHE, "Content-Disposition": f'attachment; filename="{name}"'}
    return Response(stream_with_context(_zip_files([path, *sidecars])), mimetype="application/zip", headers=headers)


# ----------------------------------------------------------------------------------------------------- devices
# Same as parkedge_v1.0: the list lives on the machine that serves the web (server/devices.json); the web calls
# http://<address>/api of each device directly (CORS is on).
_DEVICE_ADDRESS_RE = re.compile(r"^[A-Za-z0-9.-]+:\d{1,5}$")
_devices_lock = threading.Lock()


def _read_devices() -> list[dict]:
    try:
        devices = json.loads(DEVICES_PATH.read_text(encoding="utf-8")).get("devices", [])
    except FileNotFoundError:
        return []
    return [d for d in devices if isinstance(d, dict) and d.get("address")]


def _write_devices(devices: list[dict]) -> None:
    tmp = DEVICES_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"devices": devices}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, DEVICES_PATH)


def _device_error(name: str, address: str) -> str | None:
    if not name:
        return "Falta el nombre del dispositivo"
    if not _DEVICE_ADDRESS_RE.match(address) or not 0 < int(address.rsplit(":", 1)[1]) < 65536:
        return f"Dirección no válida: '{address}' (formato ip:puerto)"
    return None


@api.route("/devices", methods=["GET"])
def get_devices():
    with _devices_lock:
        return jsonify({"devices": _read_devices()}), 200, NO_CACHE


@api.route("/devices", methods=["POST"])
def add_device():
    data = request.get_json(silent=True) or {}
    name, address = str(data.get("name", "")).strip(), str(data.get("address", "")).strip()
    error = _device_error(name, address)
    if error:
        return _error(error)
    with _devices_lock:
        devices = _read_devices()
        existing = next((d for d in devices if d["address"] == address), None)
        if existing:
            existing["name"] = name
        else:
            devices.append({"name": name, "address": address})
        _write_devices(devices)
    return jsonify({"devices": devices}), 200


@api.route("/devices", methods=["PUT"])
def edit_device():
    data = request.get_json(silent=True) or {}
    old = str(data.get("old_address", "")).strip()
    name, address = str(data.get("name", "")).strip(), str(data.get("address", "")).strip()
    error = _device_error(name, address)
    if error:
        return _error(error)
    with _devices_lock:
        devices = _read_devices()
        target = next((d for d in devices if d["address"] == old), None)
        if target is None:
            return _error(f"{old} no está registrado", 404)
        if address != old and any(d["address"] == address for d in devices):
            return _error(f"{address} ya está registrado")
        target.update(name=name, address=address)
        _write_devices(devices)
    return jsonify({"devices": devices}), 200


@api.route("/devices", methods=["DELETE"])
def delete_device():
    address = request.args.get("address", "").strip()
    with _devices_lock:
        devices = [d for d in _read_devices() if d["address"] != address]
        _write_devices(devices)
    return jsonify({"devices": devices}), 200


app.register_blueprint(api)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5002)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    # The access log of every /status poll and MJPEG part would bury the engine messages.
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    print(f"STAMP API on http://{args.host}:{args.port}/api | models: {[str(p) for p in MODEL_DIRS]} | "
          f"media: {[str(p) for p in MEDIA_DIRS]}", flush=True)
    if os.environ.get("STAMP_AUTOSTART", "0") == "1" and LAST_RUN_PATH.exists():
        try:
            data = json.loads(LAST_RUN_PATH.read_text())
            params = data.pop("params", None)
            if params:
                engine.set_params({k: v for k, v in params.items() if k != "paused"})
            engine.start(RunConfig.from_dict(data))
        except Exception as error:  # noqa: BLE001 - the API must come up anyway
            engine.log(f"Autostart failed: {error}", "error")
    # threaded: every MJPEG viewer holds a thread. One process only: the model lives in this process.
    app.run(host=args.host, port=args.port, threaded=True, debug=False)


if __name__ == "__main__":
    main()
