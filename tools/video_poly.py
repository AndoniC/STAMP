"""Run RFDETRPoly on a video or an image folder and write an annotated video with an information panel.

Usage:
    python video_poly.py MODEL INPUT OUTPUT [--info left|top|overlay] [--precision fp32|fp16] [--device auto|cpu|cuda:0]
                         [--threshold 0.4] [--reader gstreamer|opencv] [--writer gstreamer|opencv]
                         [--encoder x264|nvh264|openh264] [--fps 10] [--max-frames N] [--show]
                         [--nms 0.7] [--merge van=car | van=car,motorcycle=bicycle | none] [--ground calib.json]

MODEL selects the runtime by its extension:
    .pth   PyTorch checkpoint (the original model). --precision fp32|fp16, --device cpu|cuda:0.
    .onnx  ONNX Runtime. Precision comes from the file name (model.onnx FP32, model_fp16.onnx FP16, model_int8.onnx
           INT8). Any RFDETRPoly size (poly, nano, small, medium, large) loads the same way. --device auto uses
           CUDA (onnxruntime-gpu, installed), --device cpu forces the CPU.
    .trt   TensorRT engine (GPU only). Precision comes from the engine (model_fp32/_fp16/_int8.trt).
YOLOX-Poly is detected by its ``poly_meta``: a train_yolox_poly.py checkpoint (.pth, PyTorch, fp32/fp16) or an
export_yolox_poly.py ONNX (ONNX Runtime, CPU or CUDA). Plain box detectors (RF-DETR detection .pth/.onnx/.trt) work
too: they are drawn with boxes only, and with more than 12 classes the panel lists only the classes in the frame.

INPUT is a video file, a URI (rtsp://, http://, file://) or a folder of images. Frames are decoded with GStreamer
(``gst-launch-1.0`` run as a subprocess, raw BGR frames read from its stdout) and the output video is encoded with
GStreamer too (raw frames written to its stdin, H.264 in MP4/MKV). ``--reader opencv`` / ``--writer opencv`` use
OpenCV instead. The panel shows the model, runtime, precision, device, frame number or file name, detections per
class, inference time and FPS; ``--info`` puts it left of the image, above it, or over the top of the image.

Detections go through stamp/postprocess.py: class merging (``--merge``, ``van=car`` by default when the model has both
classes, ``none`` to turn it off), then a class-agnostic NMS (``--nms``,
IoU 0.7 by default, plus same-class boxes 90 % inside a better one; ``--nms 1`` or ``--all-classes`` turns it off) that removes the same object found twice, with
another class or by another query.

``--ground calib.json`` adds the ground plane (stamp/ground_plane.py): a homography from point correspondences, a
3x3 matrix, or a camera (K, height, tilt/roll/yaw), with an optional ``displacement`` of the origin. It draws a
metric grid every 50 cm (dashed) and every metre (solid) up to the vanishing points, the wider X (red) and
Y (green) axis lines, the horizon and the vanishing points, distance marks every 5 m (``ticks``) along the axes,
and per object three vectors with their length in cm: origin -> footprint centre (cx, cy) in yellow,
(0, cy) -> centre in magenta and (cx, 0) -> centre in cyan.

A ``OUTPUT.stats.json`` with the timing summary is written next to the video.
"""

# Allows modern type annotations (int | None, list[str]) on any Python 3 version.
from __future__ import annotations

# Command-line argument parsing.
import argparse
# Writes the .stats.json summary and reads the .json that accompanies TensorRT engines.
import json
# Environment variables and PATH separator for launching GStreamer.
import os
# Queues between threads (frame prefetch and background drawing/encoding).
import queue
# Regular expressions to parse gst-discoverer-1.0 output.
import re
# shutil.which: find executables on PATH.
import shutil
# Launch gst-launch-1.0 / gst-discoverer-1.0 as child processes.
import subprocess
# sys.path, to import the stamp package from the repository root.
import sys
# Threads to read and to draw/encode in parallel with inference.
import threading
# High-resolution timer (perf_counter) for timings.
import time
# Bounded deque: moving averages over the last 30 frames.
from collections import deque
# Iterator type to annotate the frame generators.
from collections.abc import Iterator
# dataclass: simple data classes (Frame, SourceInfo, Stats).
from dataclasses import dataclass, field
# Cross-platform file paths.
from pathlib import Path

# OpenCV: alternative video reading/writing, resizing and text drawing.
import cv2
# Numeric arrays for images and statistics.
import numpy as np
# supervision: sv.Detections container and per-class colour palette.
import supervision as sv
# PyTorch: runs the .pth checkpoint and synchronises CUDA.
import torch
# PIL: read only an image's size without decoding it fully.
from PIL import Image
# rfdetr (patched) helpers: draw ground polygons and turn keypoints into polygon detections.
from rfdetr.visualize import draw_ground_polygons, keypoints_to_polygon_detections
# Per-corner pixel covariance from the Cholesky precision (for ONNX --cpu-resize).
from rfdetr.utilities.keypoints import precision_cholesky_to_pixel_covariance

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: the embedded Python ignores PYTHONPATH
# Shared postprocess: default NMS IoU, class merging (van=car) and class-agnostic NMS.
from stamp.ground_plane import GroundPlane
from stamp.postprocess import DEFAULT_NMS_IOU, merge_ids, parse_merge, postprocess
# Detects whether a .pth is a YOLOX-Poly checkpoint (without importing the yolox package).
from stamp.yolox_poly.predict import is_yolox_checkpoint

# Extensions treated as images when the input is a folder.
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
# Default class merge for video: vans are counted as cars.
DEFAULT_VIDEO_MERGE = "van=car"  # --merge default; 'none' turns it off
# Up to this many classes the panel lists them all; above it, only those present in the frame.
MAX_PANEL_CLASSES = 12
# Class colours (boxes, polygons, panel). With --ground the default palette clashes with the grid (red,
# green) and the position vectors (magenta, cyan, yellow), so main() switches to GROUND_PALETTE:
# person white, car orange, truck blue, bus violet, bicycle peach, motorcycle steel blue.
PALETTE = sv.ColorPalette.DEFAULT
GROUND_PALETTE = sv.ColorPalette.from_hex(
    ["#FFFFFF", "#FF8C00", "#1464FF", "#9650DC", "#FFC896", "#78AAC8", "#FFA05A", "#B4B4B4"]
)
# GStreamer shipped with the package (runtime of the official 1.28.1 MSVC build), then a system install.
# Package GStreamer folder (Windows).
GST_PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "gstreamer" / "1.0" / "msvc_x86_64"
# Standard Windows GStreamer install folder (last resort).
GST_DEFAULT_BIN = Path(r"C:\Program Files\gstreamer\1.0\msvc_x86_64\bin")
# GStreamer muxer for each output file extension.
MUXERS = {".mp4": "mp4mux", ".mkv": "matroskamux", ".mov": "qtmux", ".avi": "avimux"}
# Available H.264 encoders: input pixel format, GStreamer element and bitrate.
ENCODERS = {
    # x264 on CPU, fast preset, 8000 kbit/s.
    "x264": ["video/x-raw,format=I420", "!", "x264enc", "speed-preset=veryfast", "bitrate=8000"],
    # NVIDIA hardware encoder (NVENC), 8000 kbit/s.
    "nvh264": ["video/x-raw,format=NV12", "!", "nvh264enc", "bitrate=8000"],
    # Cisco OpenH264 on CPU; bitrate here is in bit/s.
    "openh264": ["video/x-raw,format=I420", "!", "openh264enc", "bitrate=8000000"],
}


# --------------------------------------------------------------------------------------------- GStreamer helpers
def gst_tool(name: str) -> str:
    """Path of a GStreamer command-line tool.

    Order: the package's ``gstreamer/`` folder (Windows), $GSTREAMER_1_0_ROOT_MSVC_X86_64, PATH (Linux/Docker:
    ``apt install gstreamer1.0-tools gstreamer1.0-plugins-base-apps``, the latter for gst-discoverer-1.0) and the
    default Windows install.
    """
    # 1) Executable inside the package's GStreamer copy.
    package_exe = GST_PACKAGE_ROOT / "bin" / f"{name}.exe"
    # Windows only: that copy is the Windows build and does not work on Linux/Docker.
    if os.name == "nt" and package_exe.exists():  # the copy is the Windows build: never on Linux/Docker
        return str(package_exe)
    # 2) GStreamer roots set by the official installers through environment variables.
    roots = [os.environ.get("GSTREAMER_1_0_ROOT_MSVC_X86_64", ""), os.environ.get("GSTREAMER_1_0_ROOT_X86_64", "")]
    # Try the bin folder of each defined root (empty ones are skipped).
    for candidate in [Path(r) / "bin" for r in roots if r]:
        # Use the .exe if it exists in that folder.
        if (candidate / f"{name}.exe").exists():
            return str(candidate / f"{name}.exe")
    # 3) PATH lookup (the usual case on Linux).
    found = shutil.which(name)
    # Found on PATH: return that path.
    if found:
        return found
    # 4) Default Windows install under Program Files.
    if (GST_DEFAULT_BIN / f"{name}.exe").exists():
        return str(GST_DEFAULT_BIN / f"{name}.exe")
    # Not found anywhere: exit with a clear message.
    raise SystemExit(f"{name} not found. Install GStreamer or use --reader/--writer opencv.")


def gst_env() -> dict[str, str]:
    """Environment for the GStreamer subprocesses: the package copy gets its own plugin registry."""
    # Copy of the current environment so this process's own is left untouched.
    env = dict(os.environ)
    # With the package copy (Windows), its DLLs and plugins must be reachable.
    if os.name == "nt" and (GST_PACKAGE_ROOT / "bin").exists():
        # Put its bin folder first on PATH so its DLLs load instead of another install's.
        env["PATH"] = str(GST_PACKAGE_ROOT / "bin") + os.pathsep + env.get("PATH", "")
        # Own plugin registry (unless the user set one), so it does not mix with another install.
        env.setdefault("GST_REGISTRY_1_0", str(GST_PACKAGE_ROOT.parents[1] / "registry.x86_64-msvc.bin"))
    # Environment ready for subprocess.
    return env


def gst_location(path: Path) -> str:
    # gst-launch parses backslashes as escapes: always pass forward slashes.
    return path.resolve().as_posix()


def gst_source(source: str) -> list[str]:
    # URI (rtsp://, http://, file://): uridecodebin opens and decodes any protocol.
    if "://" in source:
        return ["uridecodebin", f"uri={source}"]
    # Local file: read with filesrc; decodebin picks the right decoder.
    return ["filesrc", f"location={gst_location(Path(source))}", "!", "decodebin"]


def gst_probe(source: str) -> tuple[int, int, float, float | None]:
    """Return width, height, fps and duration (s) of a video or URI with gst-discoverer-1.0."""
    # gst-discoverer needs a URI: local files become file:///...
    uri = source if "://" in source else Path(source).resolve().as_uri()
    # Run gst-discoverer (60 s max) and keep its text output.
    out = subprocess.run(
        [gst_tool("gst-discoverer-1.0"), uri], capture_output=True, text=True, timeout=60, check=False, env=gst_env()
    ).stdout
    # Video width from the report.
    width = re.search(r"Width:\s*(\d+)", out)
    # Video height from the report.
    height = re.search(r"Height:\s*(\d+)", out)
    # No width or height means no video track: fail with the end of the report for debugging.
    if not (width and height):
        raise SystemExit(f"GStreamer found no video in {source}:\n{out[-800:]}")
    # Frame rate as a fraction (e.g. 30000/1001).
    rate = re.search(r"Frame rate:\s*(\d+)/(\d+)", out)
    # FPS = numerator/denominator; 25 if missing or either is 0 (variable fps).
    fps = int(rate.group(1)) / int(rate.group(2)) if rate and int(rate.group(2)) and int(rate.group(1)) else 25.0
    # Duration as h:mm:ss.fraction.
    duration = re.search(r"Duration:\s*(\d+):(\d+):([\d.]+)", out)
    # Duration in seconds; None for live streams or when unknown.
    seconds = (
        int(duration.group(1)) * 3600 + int(duration.group(2)) * 60 + float(duration.group(3)) if duration else None
    )
    # Return width, height, fps and duration.
    return int(width.group(1)), int(height.group(1)), fps, seconds


def read_exact(stream, size: int) -> bytes | None:
    # Chunks read and bytes still to read.
    chunks, remaining = [], size
    # A pipe may return fewer bytes than requested: read until the frame is complete.
    while remaining:
        # Read at most what is missing.
        chunk = stream.read(remaining)
        # Empty bytes = end of stream (GStreamer finished): no complete frame.
        if not chunk:
            return None
        # Keep the chunk.
        chunks.append(chunk)
        # Subtract what has been read.
        remaining -= len(chunk)
    # Join the chunks into one block holding the whole frame.
    return b"".join(chunks)


def bgr_from_buffer(buffer: bytes, width: int, height: int) -> np.ndarray:
    # GStreamer pads every BGR row to a multiple of 4 bytes.
    # Real bytes per row: width*3 rounded up to a multiple of 4.
    stride = (width * 3 + 3) // 4 * 4
    # View the block as rows of 'stride' bytes (no copy).
    rows = np.frombuffer(buffer, np.uint8).reshape(height, stride)
    # Drop each row's padding and reshape to (height, width, 3 BGR channels).
    return rows[:, : width * 3].reshape(height, width, 3)


# ------------------------------------------------------------------------------------------------------ readers
# A frame read from the input.
@dataclass
class Frame:
    # Frame position (starts at 0).
    index: int
    # Text shown in the panel: "frame N" or the image file name.
    name: str
    # BGR image, 8 bits.
    image: np.ndarray  # BGR uint8


# Input data needed for the panel and the output video.
@dataclass
class SourceInfo:
    # "video" (file or URI) or "folder" (image folder).
    kind: str  # "video" or "folder"
    # Width in pixels.
    width: int
    # Height in pixels.
    height: int
    # Frames per second (for a folder, the --fps value or 10).
    fps: float
    # Total frame count, or None if unknown (live streams).
    total: int | None
    # Reader used: "gstreamer" or "opencv".
    reader: str


def list_images(folder: Path) -> list[Path]:
    # Folder images (by extension, case-insensitive) sorted by name.
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def container_rate(source: str, fps: float, total: int | None, duration: float) -> tuple[float, int | None]:
    """Check the stream's declared frame rate against the container's frame count and duration.

    Some files declare one rate in the codec header and hold another: an MPEG-4 Part 2 file that says 25 fps but has
    a frame every 68.6 ms (14.58 fps). gst-discoverer reports the header, so the output would play 1.7x too fast.
    The container's frame count over the duration is the real average rate.
    """
    # Open the video with OpenCV only to ask the container for its frame count.
    capture = cv2.VideoCapture(source)
    # Container frame count (0 if OpenCV cannot open it).
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) if capture.isOpened() else 0
    # Release the file right away: GStreamer does the actual reading.
    capture.release()
    # No reliable count: keep the gst-discoverer values.
    if count <= 0:
        return fps, total
    # Real average FPS: frames over duration.
    real = count / duration
    # More than 2 % off the declared rate: warn and use the real one so the video does not play too fast.
    if abs(real - fps) / fps > 0.02:
        print(f"Warning: video declares {fps:.2f} fps but has {count} frames in {duration:.1f} s: using {real:.2f} fps")
        return real, count
    # They match: keep the declared FPS and use the exact frame count.
    return fps, count


def open_source(source: str, reader: str, folder_fps: float) -> tuple[SourceInfo, Iterator[Frame]]:
    # Input path (unused for a URI).
    path = Path(source)
    # Case 1: image folder.
    if "://" not in source and path.is_dir():
        # Sorted image list.
        images = list_images(path)
        # Folder without images: error.
        if not images:
            raise SystemExit(f"No images in {path}")
        # The first image's size sets the size of the whole output video.
        width, height = Image.open(images[0]).size
        # Input info: folder, size, chosen output FPS and image count.
        info = SourceInfo("folder", width, height, folder_fps, len(images), reader)
        # Decode function for the chosen reader.
        decode = decode_image_gst if reader == "gstreamer" else decode_image_cv
        # Lazy generator: each image is decoded on demand and fitted to the first one's size.
        return info, (Frame(i, p.name, fit(decode(p), width, height)) for i, p in enumerate(images))
    # Local file that does not exist: error.
    if "://" not in source and not path.exists():
        raise SystemExit(f"{source} does not exist")
    # Case 2: video read with GStreamer.
    if reader == "gstreamer":
        # Size, FPS and duration from gst-discoverer.
        width, height, fps, duration = gst_probe(source)
        # Estimated total frames = duration x FPS (None without a duration).
        total = round(duration * fps) if duration else None
        # For local files, check the declared FPS against the container's real frame count.
        if duration and "://" not in source:
            fps, total = container_rate(source, fps, total, duration)
        # Info and GStreamer frame generator.
        return SourceInfo("video", width, height, fps, total, reader), read_video_gst(source, width, height)
    # Case 3: video read with OpenCV.
    capture = cv2.VideoCapture(source)
    # OpenCV cannot open it: error.
    if not capture.isOpened():
        raise SystemExit(f"OpenCV cannot open {source}")
    # Width and height reported by OpenCV.
    width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # Reported FPS (25 if OpenCV returns 0).
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    # Frame count (None if 0, e.g. live streams).
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or None
    # Info and OpenCV frame generator.
    return SourceInfo("video", width, height, fps, total, reader), read_video_cv(capture)


def read_video_gst(source: str, width: int, height: int) -> Iterator[Frame]:
    # Pipeline: source -> decoder -> colour conversion...
    cmd = [gst_tool("gst-launch-1.0"), "-q", *gst_source(source), "!", "videoconvert", "!"]
    # ...to BGR at the original size -> stdout (fd=1), not synced to the clock (as fast as possible).
    cmd += [f"video/x-raw,format=BGR,width={width},height={height}", "!", "fdsink", "fd=1", "sync=false"]
    # Launch GStreamer, reading its stdout unbuffered and discarding its error messages.
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0, env=gst_env())
    # Bytes per frame: rows padded to a multiple of 4, times the height.
    size = (width * 3 + 3) // 4 * 4 * height
    # Frame counter.
    index = 0
    # try/finally: GStreamer is closed even if the consumer stops reading early.
    try:
        # Read frame by frame until GStreamer closes the pipe.
        while (buffer := read_exact(process.stdout, size)) is not None:
            # Yield the frame as a BGR image.
            yield Frame(index, f"frame {index}", bgr_from_buffer(buffer, width, height))
            # Next index.
            index += 1
    finally:
        # If GStreamer is still alive (e.g. due to --max-frames), kill it.
        if process.poll() is None:
            process.kill()
        # Wait for it to exit so no zombie processes are left.
        process.wait()


def read_video_cv(capture: cv2.VideoCapture) -> Iterator[Frame]:
    # Frame counter.
    index = 0
    # try/finally: the video is released no matter what.
    try:
        # Read loop.
        while True:
            # Read the next frame (already BGR).
            ok, image = capture.read()
            # End of video or read error: end the generator.
            if not ok:
                return
            # Yield the frame.
            yield Frame(index, f"frame {index}", image)
            # Next index.
            index += 1
    finally:
        # Close the file or stream.
        capture.release()


def decode_image_gst(path: Path) -> np.ndarray:
    # Image size (reads only the header).
    width, height = Image.open(path).size
    # Pipeline: read file -> decode (JPEG/PNG...)...
    cmd = [gst_tool("gst-launch-1.0"), "-q", "filesrc", f"location={gst_location(path)}", "!", "decodebin", "!"]
    # ...-> convert to BGR -> stdout.
    cmd += ["videoconvert", "!", "video/x-raw,format=BGR", "!", "fdsink", "fd=1"]
    # Run it and collect the decoded image bytes (error if GStreamer fails).
    buffer = subprocess.run(cmd, capture_output=True, check=True, env=gst_env()).stdout
    # Trim to a single frame (with row padding) and convert to a BGR array.
    return bgr_from_buffer(buffer[: (width * 3 + 3) // 4 * 4 * height], width, height)


def decode_image_cv(path: Path) -> np.ndarray:
    # Read with OpenCV (returns BGR, or None on failure).
    image = cv2.imread(str(path))
    # Unreadable or corrupt image: error.
    if image is None:
        raise RuntimeError(f"OpenCV cannot read {path}")
    # BGR image.
    return image


def fit(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Letterbox an image to the size of the first one, so the output video keeps one size."""
    # Current image size.
    h, w = image.shape[:2]
    # Already the video size: leave it as is.
    if (w, h) == (width, height):
        return image
    # Largest scale that fits the canvas without distortion.
    scale = min(width / w, height / h)
    # Image resized with that scale.
    resized = cv2.resize(image, (round(w * scale), round(h * scale)))
    # Black canvas of the video size.
    canvas = np.zeros((height, width, 3), np.uint8)
    # Offset that centres the image on the canvas.
    y, x = (height - resized.shape[0]) // 2, (width - resized.shape[1]) // 2
    # Paste the centred image.
    canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    # Image with black bars at the exact video size.
    return canvas


def prefetch(frames: Iterator[Frame], size: int = 8) -> Iterator[Frame]:
    """Decode in a background thread so reading overlaps with inference."""
    # Bounded queue: at most 'size' decoded frames waiting (limits memory).
    buffer: queue.Queue = queue.Queue(maxsize=size)
    # Unique sentinel that marks the end of the sequence.
    done = object()

    # Reader thread function.
    def worker() -> None:
        # Catch errors to pass them to the main thread.
        try:
            # Decode frames and put them in the queue (blocks when full).
            for frame in frames:
                buffer.put(frame)
        except Exception as error:  # noqa: BLE001 - re-raised in the consumer thread
            # The error travels through the queue and is re-raised in the consumer.
            buffer.put(error)
        # End marker, whether it finished cleanly or with an error.
        buffer.put(done)

    # Daemon thread: does not keep the program alive.
    threading.Thread(target=worker, daemon=True).start()
    # Take items from the queue until the end marker.
    while (item := buffer.get()) is not done:
        # If the reader failed, re-raise its error here.
        if isinstance(item, Exception):
            raise item
        # Hand the frame to the main loop.
        yield item


# ------------------------------------------------------------------------------------------------------ writers
# GStreamer video writer: BGR frames are written to gst-launch's stdin.
class GstWriter:
    def __init__(self, path: Path, width: int, height: int, fps: float, encoder: str) -> None:
        # Muxer for the output extension.
        muxer = MUXERS.get(path.suffix.lower())
        # Unknown extension: error listing the valid ones.
        if muxer is None:
            raise SystemExit(f"Unsupported output extension: {path.suffix} (use {', '.join(MUXERS)})")
        # FPS as an integer fraction: non-integer FPS in thousandths (14.58 -> 14580/1000).
        num, den = (round(fps * 1000), 1000) if fps != int(fps) else (int(fps), 1)
        # Pipeline: -e sends end-of-stream on close (the MP4 is finalised properly); read from stdin (fd=0)...
        cmd = [gst_tool("gst-launch-1.0"), "-q", "-e", "fdsrc", "fd=0", "!"]
        # ...parse the bytes as raw BGR video of the given size and FPS...
        cmd += ["rawvideoparse", f"width={width}", f"height={height}", "format=bgr", f"framerate={num}/{den}", "!"]
        # ...convert to the encoder's format -> H.264 -> parser -> muxer...
        cmd += ["videoconvert", "!", *ENCODERS[encoder], "!", "h264parse", "!", muxer, "!"]
        # ...and write to the file.
        cmd += ["filesink", f"location={gst_location(path)}"]
        # Launch GStreamer with stdin to write frames and stderr to read errors.
        self.process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, env=gst_env())

    def write(self, image: np.ndarray) -> None:
        # Try to write the frame.
        try:
            # Frame bytes in contiguous memory, sent to GStreamer.
            self.process.stdin.write(np.ascontiguousarray(image).tobytes())
        except (BrokenPipeError, OSError) as error:
            # Broken pipe = GStreamer died: show its error message.
            raise RuntimeError(f"GStreamer closed the encoder: {self.process.stderr.read().decode()}") from error

    def close(self) -> None:
        # Closing stdin tells GStreamer there are no more frames (end of stream).
        self.process.stdin.close()
        # Wait for it to finish writing the file (120 s max); report a non-zero exit.
        if self.process.wait(timeout=120) != 0:
            raise RuntimeError(f"GStreamer exited with an error: {self.process.stderr.read().decode()[-800:]}")


# Alternative OpenCV video writer (MPEG-4 Part 2, no GStreamer).
class CvWriter:
    def __init__(self, path: Path, width: int, height: int, fps: float) -> None:
        # Create the writer with the 'mp4v' codec, the FPS and the canvas size.
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        # Cannot open (invalid path or codec): error.
        if not self.writer.isOpened():
            raise SystemExit(f"OpenCV cannot write {path}")

    def write(self, image: np.ndarray) -> None:
        # Append the BGR frame to the video.
        self.writer.write(image)

    def close(self) -> None:
        # Close the file.
        self.writer.release()


# -------------------------------------------------------------------------------------------------------- model
def is_yolox_onnx(path: Path) -> bool:
    """An ONNX written by export_yolox_poly.py: it carries ``poly_meta`` in its metadata or a ``.json`` beside it."""
    # Imported here: onnx is only needed for .onnx models.
    import onnx

    # Load only headers and metadata, not the weights.
    model = onnx.load(str(path), load_external_data=False)
    # Does it have the poly_meta key in its metadata?
    if any(prop.key == "poly_meta" for prop in model.metadata_props):
        return True
    # Otherwise, check the .json that may accompany it.
    sidecar = path.with_suffix(".json")
    # The YOLOX .json has "model": "yolox_poly..." (rfdetr's TensorRT one does not).
    return sidecar.exists() and "yolox" in str(json.loads(sidecar.read_text(encoding="utf-8")).get("model", ""))


class YOLOXOnnxPredictor:
    """ONNX Runtime YOLOX-Poly behind the ``predict(image, threshold)`` call that PolyModel uses.

    Takes the BGR frame as it is and returns ``sv.Detections`` with ``data["polygon"]`` before poly_post (PolyModel
    applies the merge and the class-agnostic NMS itself), using ``deploy/yolox_poly_onnx.py``.
    """

    def __init__(self, path: Path, device: str) -> None:
        # Imported here: onnxruntime is only needed for .onnx models.
        import onnxruntime as ort

        # deploy/ (repository root) is a self-contained folder; the YOLOX ONNX runner lives there.
        # YOLOX-Poly preprocessing and decoding in numpy.
        from deploy.yolox_poly_onnx import decode, preprocess, read_meta

        # Keep the functions for predict().
        self._decode, self._preprocess = decode, preprocess
        # Providers: CUDA if allowed and installed, always with CPU as fallback.
        wants_cuda = device != "cpu" and "CUDAExecutionProvider" in ort.get_available_providers()
        providers = (["CUDAExecutionProvider"] if wants_cuda else []) + ["CPUExecutionProvider"]
        # ONNX Runtime session.
        self.session = ort.InferenceSession(str(path), providers=providers)
        # Did CUDA end up as the main provider?
        self.uses_cuda = self.session.get_providers()[0] == "CUDAExecutionProvider"
        # Classes and input size from the model metadata.
        meta = read_meta(path, self.session)
        # Class names.
        self.class_names = list(meta["class_names"])
        # Input size (height, width).
        self.input_hw = tuple(meta["input_hw"])
        # Network precision (export_yolox_poly.py metadata; older ONNX files lack it and are FP32).
        self.precision = str(meta.get("precision", "fp32")).upper()
        # Same dict RFDETRInference provides, for the panel.
        self.runtime_info = {"default_shape": self.input_hw, "device": self.session.get_providers()[0]}

    def predict(self, image: np.ndarray, threshold: float = 0.4, **_) -> sv.Detections:
        # Letterbox to the network input; r = applied scale.
        x, r = self._preprocess(image, self.input_hw)
        # Run the network.
        out = self.session.run(None, {"images": x})[0]
        # Threshold, YOLOX per-class NMS and coordinates mapped back to the original image.
        d = self._decode(out, len(self.class_names), r, threshold)
        # Detections with their polygon, in the format the rest of the script expects.
        return sv.Detections(
            xyxy=d["xyxy"],
            confidence=d["confidence"],
            class_id=d["class_id"],
            data={"polygon": d["polygon"], "polygon_confidence": d["polygon_confidence"]},
        )


class PolyModel:
    """Same predict() for a PyTorch checkpoint, an ONNX file or a TensorRT engine."""

    def __init__(
        self, path: Path, device: str, precision: str | None, compile_native: bool, cpu_resize: bool = True
    ) -> None:
        # Loads a rfdetr .pth checkpoint (imported here so --help stays fast).
        from rfdetr import from_checkpoint
        # Shared inference for exported files (ONNX and TensorRT).
        from rfdetr.inference import RFDETRInference

        # Model path (shown in the panel).
        self.path = path
        # Lower-case extension: selects the runtime.
        suffix = path.suffix.lower()
        # True if the predictor wants BGR input (YOLOX ONNX); the rfdetr ones want RGB.
        self.bgr_input = False
        # --- YOLOX-Poly checkpoint (train_yolox_poly.py): carries "poly_meta" inside ---
        if suffix in {".pth", ".pt"} and is_yolox_checkpoint(path):
            # Imported here: the yolox package is only needed for YOLOX models.
            from stamp.yolox_poly.predict import YOLOXPolyPredictor

            # FP32 by default; INT8 does not exist in PyTorch.
            precision = precision or "fp32"
            # FP32 or FP16 only.
            if precision not in {"fp32", "fp16"}:
                raise SystemExit("A YOLOX checkpoint only runs in fp32 or fp16.")
            # Device: 'auto' picks CUDA if available, else CPU.
            torch_device = ("cuda:0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
            # FP16 needs a GPU.
            if precision == "fp16" and not torch_device.startswith("cuda"):
                raise SystemExit("FP16 in PyTorch requires CUDA.")
            # Predictor with the same interface as RFDETRInference (returns sv.KeyPoints, takes RGB).
            self.predictor = YOLOXPolyPredictor(path, device=torch_device, fp16=precision == "fp16")
            # Panel texts.
            self.runtime, self.precision = "PyTorch YOLOX", precision.upper()
            # Readable device name.
            self.device = self._torch_device_label(torch_device)
        # --- YOLOX-Poly ONNX (export_yolox_poly.py): carries "poly_meta" in its metadata ---
        elif suffix == ".onnx" and is_yolox_onnx(path):
            # ONNX Runtime adapter with an rfdetr-style predict().
            self.predictor = YOLOXOnnxPredictor(path, device)
            # Takes the BGR image exactly as OpenCV/GStreamer delivers it.
            self.bgr_input = True
            # Panel texts.
            self.runtime, self.precision = "ONNX Runtime YOLOX", self.predictor.precision
            # GPU 0 if ONNX Runtime chose CUDA, else CPU.
            self.device = self._torch_device_label("cuda:0") if self.predictor.uses_cuda else "CPU"
        # --- rfdetr PyTorch checkpoint (RFDETRPoly or a box-only detector) ---
        elif suffix in {".pth", ".pt"}:
            # FP32 by default.
            precision = precision or "fp32"
            # PyTorch here only supports FP32 or FP16.
            if precision not in {"fp32", "fp16"}:
                raise SystemExit(
                    "A PyTorch checkpoint only runs in fp32 or fp16; for INT8 export to TensorRT or ONNX."
                )
            # Device: 'auto' uses CUDA if available, else CPU; otherwise the one given.
            torch_device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
            # FP16 on CPU is not supported: error.
            if precision == "fp16" and not torch_device.startswith("cuda"):
                raise SystemExit("FP16 in PyTorch requires CUDA.")
            # Load the model from the checkpoint on the chosen device.
            native = from_checkpoint(str(path), device=torch_device)
            # Network dtype for the precision.
            dtype = torch.float16 if precision == "fp16" else torch.float32
            # Inference object (optionally traced with TorchScript for speed).
            self.predictor = native.inference(compile=compile_native, dtype=dtype)
            # Panel texts: runtime and precision.
            self.runtime, self.precision = "PyTorch", precision.upper()
            # Readable device name (e.g. "CUDA:0 (RTX 3090)" or "CPU").
            self.device = self._torch_device_label(torch_device)
        # --- ONNX Runtime ---
        elif suffix == ".onnx":
            # Create the ONNX Runtime session (CUDA if available and allowed by device).
            self.predictor = RFDETRInference(str(path), device=device)
            # Execution provider chosen by ONNX Runtime.
            provider = str(self.predictor.runtime_info.get("device", ""))
            # Runtime text.
            self.runtime = "ONNX Runtime"
            # Precision comes from the file name (model_int8.onnx -> INT8, model_fp16.onnx -> FP16).
            stem = path.stem.lower()
            # First precision found in the name; FP32 if none.
            self.precision = next((name.upper() for name in ("int8", "fp16") if name in stem), "FP32")
            # Device: GPU 0 if the provider is CUDA, else CPU.
            self.device = self._torch_device_label("cuda:0") if "CUDA" in provider else "CPU"
        # --- TensorRT ---
        elif suffix in {".trt", ".engine"}:
            # Load the TensorRT engine (always GPU; 'auto' uses cuda:0).
            self.predictor = RFDETRInference(str(path), device="cuda:0" if device == "auto" else device)
            # Runtime and precision (read from the engine's .json sidecar or its name).
            self.runtime, self.precision = "TensorRT", self._trt_precision(path)
            # Readable name of the GPU used.
            self.device = self._torch_device_label(str(self.predictor.runtime_info.get("device", "cuda:0")))
        # Any other extension: error.
        else:
            raise SystemExit(f"Unsupported model: {path} (.pth, .onnx or .trt)")
        # Exported files fix the precision: if --precision asks for another, warn that it is ignored.
        if precision and suffix != ".pth" and precision.upper() != self.precision:
            print(f"Warning: --precision {precision} does not apply; {path.name} is {self.precision}.")
        # Running on GPU?
        self.uses_cuda = self.device.startswith("CUDA")
        # GPU index taken from the "CUDA:N (name)" text; 0 on CPU.
        index = int(self.device.split(":")[1].split()[0]) if self.uses_cuda else 0
        # Equivalent PyTorch device, for uploading images and synchronising.
        self.torch_device = torch.device("cuda", index) if self.uses_cuda else torch.device("cpu")
        # ONNX Runtime takes host arrays: a CUDA tensor would be copied back to the CPU (slower than numpy input).
        # Only PyTorch and rfdetr TensorRT upload the image to the GPU (YOLOX letterboxes on the CPU itself).
        self.gpu_upload = self.uses_cuda and self.runtime in {"PyTorch", "TensorRT"}
        # Model class names.
        self.class_names = list(self.predictor.class_names)
        # Class name -> position in class_names (to remap the ids of COCO detectors).
        self.class_ids = {name: i for i, name in enumerate(self.class_names)}
        # Duplicates: RF-DETR's postprocess takes the top query x class pairs, so a car can come out as ``car`` and
        # as ``van`` with the same box; and on unfamiliar scenes several queries can fire on one object.
        # Class-agnostic NMS IoU (None = no NMS); main() sets it from --nms.
        self.nms_iou: float | None = DEFAULT_NMS_IOU
        # Class merge by name (e.g. {"van": "car"}); set with set_merge().
        self.merge: dict[str, str] = {}
        # source_id -> target_id table to apply the merge fast (None = no merge).
        self.merge_lookup: np.ndarray | None = None
        # Network input size (height, width), for the panel.
        self.input_size = tuple(self.predictor.runtime_info.get("default_shape") or ())
        # rfdetr ONNX: rfdetr prepares the image on the CPU by converting the FULL frame to float (to_tensor, /255,
        # resize, normalize). At 2688x1512 that costs more than the network. Downscaling first, in uint8 with OpenCV
        # (same bilinear, no antialias), leaves the float work for a network-sized image. Boxes, corners and
        # covariances are then mapped back to original-frame pixels (_rescale_to_source). --no-cpu-resize
        # restores the previous path.
        self.cpu_resize = (
            cpu_resize and self.runtime == "ONNX Runtime" and not self.bgr_input and len(self.input_size) == 2
        )

    @staticmethod
    def _rescale_to_source(result: sv.KeyPoints | sv.Detections, sx: float, sy: float, shape: tuple[int, int]):
        """Map a prediction made on the network-sized image back to original-frame pixels."""
        # Per-axis factors for boxes (x1, y1, x2, y2).
        box_scale = np.array([sx, sy, sx, sy], dtype=np.float32)
        # Output with corners (RFDETRPoly): corners in xy, boxes in data["xyxy"].
        if isinstance(result, sv.KeyPoints):
            # Corners (N, 4, 2): x by sx, y by sy.
            result.xy = result.xy * np.array([sx, sy], dtype=np.float32)
            # Boxes.
            if "xyxy" in result.data:
                result.data["xyxy"] = result.data["xyxy"] * box_scale
        # Box-only detector.
        else:
            result.xyxy = result.xyxy * box_scale
        # Image size (height, width) of each detection: that of the original frame.
        source_shape = np.tile(np.asarray(shape, dtype=np.float32), (len(result), 1))
        if "source_shape" in result.data:
            result.data["source_shape"] = source_shape.astype(np.asarray(result.data["source_shape"]).dtype)
        # The Cholesky precision is in normalised coordinates (unchanged); the pixel covariance is recomputed
        # with the original size, as rfdetr does.
        precision = result.data.get("keypoint_precision_cholesky")
        if precision is not None and "covariance" in result.data and len(result):
            result.data["covariance"] = precision_cholesky_to_pixel_covariance(
                precision_cholesky=np.asarray(precision, dtype=np.float32), source_shape=source_shape
            )
        return result

    @staticmethod
    def _torch_device_label(device: str) -> str:
        # GPU with CUDA available: show its index and name.
        if device.startswith("cuda") and torch.cuda.is_available():
            # GPU index ("cuda" without a number = 0).
            index = torch.device(device).index or 0
            # GPU name without "NVIDIA " or "GeForce " so it fits in the panel.
            name = torch.cuda.get_device_name(index).replace("NVIDIA ", "").replace("GeForce ", "")
            # Final text, e.g. "CUDA:0 (RTX 3090)".
            return f"CUDA:{index} ({name})"
        # Anything else: CPU.
        return "CPU"

    @staticmethod
    def _trt_precision(path: Path) -> str:
        # .json with the engine build metadata (same name as the .trt).
        sidecar = path.with_suffix(".json")  # written by export(trt_metadata=True)
        # If present, read the precision used to build the engine.
        if sidecar.exists():
            # build.precision from the JSON (may be missing).
            precision = json.loads(sidecar.read_text(encoding="utf-8")).get("build", {}).get("precision")
            # If present, return it upper-case.
            if precision:
                return str(precision).upper()
        # Without a JSON, infer it from the file name.
        stem = path.stem.lower()
        # First precision found in the name (int8, fp16 or fp32); "?" if none.
        return next((name.upper() for name in ("int8", "fp16", "fp32") if name in stem), "?")

    def predict(self, bgr: np.ndarray, threshold: float) -> tuple[sv.Detections, float]:
        """Detections and the time of upload + preprocess + model + postprocess (seconds)."""
        # On GPU, wait for previous work to finish so only this frame is timed.
        if self.uses_cuda:
            torch.cuda.synchronize()
        # Start the timer.
        start = time.perf_counter()
        # GPU path (PyTorch/TensorRT): upload the image and prepare it on the GPU.
        if self.gpu_upload:
            # Upload once and resize/normalise on the GPU: ~4 ms less per 1080p frame than the CPU path.
            # Copy the image to the GPU (asynchronous).
            image = torch.from_numpy(bgr).to(self.torch_device, non_blocking=True)
            # BGR -> RGB, HWC -> CHW and float values in 0..1.
            image = image.flip(-1).permute(2, 0, 1).float().div_(255)
        # YOLOX ONNX: the BGR image as is.
        elif self.bgr_input:
            image = bgr
        # rfdetr ONNX: downscale to the network size in uint8 (OpenCV, bilinear) and convert to RGB.
        elif self.cpu_resize:
            net_h, net_w = self.input_size
            image = cv2.cvtColor(cv2.resize(bgr, (net_w, net_h), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        # CPU path (and rfdetr ONNX Runtime with --no-cpu-resize): contiguous RGB numpy array.
        else:
            image = np.ascontiguousarray(bgr[:, :, ::-1])
        # Inference: preprocess + network + postprocess, keeping what passes the threshold.
        result = self.predictor.predict(image, threshold=threshold, include_source_image=False)
        # If the image was downscaled, map everything back to original-frame pixels (inside the timed span).
        if self.cpu_resize:
            result = self._rescale_to_source(
                result, bgr.shape[1] / net_w, bgr.shape[0] / net_h, (bgr.shape[0], bgr.shape[1])
            )
        # On GPU, wait for completion so the measured time is real.
        if self.uses_cuda:
            torch.cuda.synchronize()
        # Elapsed time in seconds.
        elapsed = time.perf_counter() - start
        # Polygon models (RFDETRPoly, YOLOX PyTorch): 4-corner keypoints -> polygon detections.
        if isinstance(result, sv.KeyPoints):
            detections = keypoints_to_polygon_detections(result)
        # Box-only detectors (and the YOLOX ONNX adapter, which already has data["polygon"]): already sv.Detections.
        else:
            detections = result
        # rfdetr COCO detectors return the COCO category id (car = 3, with gaps up to 90), but class_names is the
        # compact list of 80: the id is recomputed from the name so panel, colours, merge and NMS use the
        # position in class_names (Poly models are unaffected).
        if len(detections) and "class_name" in detections.data:
            # Name -> position; an unknown name gets len(class_names) and poly_post drops it as background.
            detections.class_id = np.array(
                [self.class_ids.get(str(name), len(self.class_names)) for name in detections.data["class_name"]]
            )
        # Shared postprocess: class merge and class-agnostic NMS to remove duplicates.
        detections = postprocess(detections, self.merge_lookup, self.class_names, self.nms_iou)
        # Final detections and inference time (the poly_post postprocess is not timed).
        return detections, elapsed

    def set_merge(self, text: str | None) -> None:
        # Text "van=car,..." -> dict {"van": "car", ...} (empty for "none" or None).
        self.merge = parse_merge(text)
        # Id table to apply the merge; None if there is nothing to merge.
        self.merge_lookup = merge_ids(self.class_names, self.merge) if self.merge else None


# -------------------------------------------------------------------------------------------------------- panel
# Accumulated timings for the panel and the final summary.
@dataclass
class Stats:
    # Inference times (ms) of the last 30 frames, for the moving average.
    infer_ms: deque = field(default_factory=lambda: deque(maxlen=30))
    # Duration of each full loop iteration (s) over the last 30 frames, for the total FPS.
    loop_s: deque = field(default_factory=lambda: deque(maxlen=30))
    # All inference times (ms), for the summary's mean, median and p95.
    all_infer_ms: list = field(default_factory=list)


def panel_lines(
    model: PolyModel, source: SourceInfo, frame: Frame, detections: sv.Detections, stats: Stats, threshold: float
) -> list[tuple[str, str, tuple[int, int, int] | None]]:
    # Detection count per class (None if there are none).
    counts = np.bincount(detections.class_id, minlength=len(model.class_names)) if len(detections) else None
    # One line per class (2-space indent marks it as a "class line") with that class's colour.
    per_class = [
        (f"  {name}", str(int(counts[i]) if counts is not None else 0), PALETTE.by_idx(i).as_bgr())
        for i, name in enumerate(model.class_names)
        # Classes merged into another (e.g. van) are hidden because they would always be 0.
        if name not in model.merge
        # With many classes (e.g. an 80-class COCO detector) only those in this frame, so they fit.
        and (len(model.class_names) <= MAX_PANEL_CLASSES or (counts is not None and counts[i] > 0))
    ]
    # Mean inference over the last 30 frames (ms).
    infer = np.mean(stats.infer_ms) if stats.infer_ms else 0.0
    # Mean full loop iteration (s).
    loop = np.mean(stats.loop_s) if stats.loop_s else 0.0
    # Position "N/total", or just "N" if the total is unknown.
    position = f"{frame.index + 1}/{source.total}" if source.total else f"{frame.index + 1}"
    # First lines: model, runtime, device (green on GPU, orange on CPU) and frame or image.
    lines = [
        ("Model", model.path.name, None),
        ("Runtime", f"{model.runtime} {model.precision}", None),
        ("Device", model.device, (80, 220, 80) if model.uses_cuda else (60, 170, 255)),
        ("Image" if source.kind == "folder" else "Frame", frame.name if source.kind == "folder" else position, None),
    ]
    # For an image folder, also add the position (the previous line shows the file name).
    if source.kind == "folder":
        lines.append(("Index", position, None))
    # Remaining lines: resolution, per-class detections, timings, FPS, threshold and NMS.
    lines += [
        ("Resolution", f"{source.width}x{source.height} -> {'x'.join(map(str, model.input_size))}", None),
        ("Detections", str(len(detections)), None),
        *per_class,
        ("Inference", f"{stats.infer_ms[-1]:.1f} ms" if stats.infer_ms else "-", None),
        ("Mean 30 fr.", f"{infer:.1f} ms" if infer else "-", None),
        ("Model FPS", f"{1000 / infer:.1f}" if infer else "-", None),
        ("Total FPS", f"{1 / loop:.1f}" if loop else "-", None),
        ("Threshold", f"{threshold:.2f}", None),
        ("NMS", f"IoU {model.nms_iou:.2f}" if model.nms_iou else "off", None),
    ]
    # List of (label, value, colour or None).
    return lines


# OpenCV font used in the panel.
FONT = cv2.FONT_HERSHEY_SIMPLEX
# BGR colours: grey for labels and white for values.
GREY, WHITE = (170, 170, 170), (255, 255, 255)


def shorten(text: str, room: int, scale: float, thickness: int) -> str:
    # While the text does not fit in 'room' pixels, trim it and end it with "...".
    while text and cv2.getTextSize(text, FONT, scale, thickness)[0][0] > room and len(text) > 4:
        text = text[:-4] + "..."
    # Text that now fits.
    return text


def render_panel(lines, width: int, height: int | None, scale: float, columns: int) -> np.ndarray:
    """Draw ``label: value`` lines on a black panel laid out in ``columns``; height=None fits the content."""
    # Stroke thickness proportional to the text scale.
    thickness = max(1, round(scale * 1.6))
    # Line height.
    line_height = round(34 * scale)
    # Margin around the panel.
    margin = round(14 * scale)
    # Three columns = three sections (general info, per-class counts, timing), so a long class list never spills
    # into the next section; any other column count just fills the grid in order.
    # Index of the first class line (those starting with two spaces).
    first_class = next((i for i, (label, _, _) in enumerate(lines) if label.startswith("  ")), None)
    # 3 columns with class lines: fixed sections (general | classes | timings).
    if columns == 3 and first_class is not None:
        # Index right after the last class line.
        after = first_class + sum(1 for label, _, _ in lines if label.startswith("  "))
        # The three sections.
        sections = [lines[:first_class], lines[first_class:after], lines[after:]]
    # Otherwise, split the lines into columns in order.
    else:
        # Lines per column (rounded-up division).
        per_column = -(-len(lines) // columns)
        # Consecutive chunks of 'per_column' lines.
        sections = [lines[i : i + per_column] for i in range(0, len(lines), per_column)]
    # Rows needed = the longest section.
    rows = max(len(section) for section in sections)
    # Panel height: the requested one or just enough for the content.
    height = height or rows * line_height + 2 * margin
    # Black panel.
    panel = np.zeros((height, width, 3), np.uint8)
    # Width of each column.
    column_width = (width - 2 * margin) // max(columns, len(sections))
    # Width of the longest label: keeps all values aligned.
    label_width = max(cv2.getTextSize(f"{label}:", FONT, scale, thickness)[0][0] for label, _, _ in lines) + 8
    # List of (column, row, line) with each line's position in the grid.
    placed = [(column, row, line) for column, section in enumerate(sections) for row, line in enumerate(section)]
    # Draw each line.
    for column, row, (label, value, colour) in placed:
        # Column x coordinate.
        x = margin + column * column_width
        # Text baseline y coordinate.
        y = margin + row * line_height + round(24 * scale)
        # Label (grey, or the line's own colour if it has one).
        cv2.putText(panel, f"{label}:", (x, y), FONT, scale, colour or GREY, thickness, cv2.LINE_AA)
        # Value trimmed to the space left in the column.
        value = shorten(value, column_width - label_width - 8, scale, thickness)
        # Value (white or the line's colour), aligned after the labels.
        cv2.putText(panel, value, (x + label_width, y), FONT, scale, colour or WHITE, thickness, cv2.LINE_AA)
    # Panel image.
    return panel


def render_side_panel(lines, width: int, height: int, scale: float) -> np.ndarray:
    """Narrow panel: each label on its own line with the value below it (per-class counts on one line)."""
    # Stroke thickness proportional to the scale.
    thickness = max(1, round(scale * 1.6))
    # Smaller scale for the labels.
    small = scale * 0.75
    # Margin.
    margin = round(16 * scale)
    # Black panel as tall as the image.
    panel = np.zeros((height, width, 3), np.uint8)
    # Current vertical position.
    y = margin
    # Draw each line top to bottom.
    for label, value, colour in lines:
        # Class line: "class: N" on a single line, indented and in the class colour.
        if label.startswith("  "):  # per-class count: "person   17" in the class colour
            # Move down one line.
            y += round(30 * scale)
            # Draw the count.
            cv2.putText(
                panel, f"{label.strip()}: {value}", (margin * 2, y), FONT, scale, colour, thickness, cv2.LINE_AA
            )
            # Next line.
            continue
        # Move down one line for the label.
        y += round(30 * scale)
        # Small grey label.
        cv2.putText(panel, label, (margin, y), FONT, small, GREY, max(1, thickness - 1), cv2.LINE_AA)
        # Move down another line for the value.
        y += round(32 * scale)
        # Value trimmed to the panel width.
        value = shorten(value, width - 2 * margin, scale, thickness)
        # Value in white (or its colour).
        cv2.putText(panel, value, (margin, y), FONT, scale, colour or WHITE, thickness, cv2.LINE_AA)
        # Small gap between blocks.
        y += round(6 * scale)
    # Side panel image.
    return panel


def compose(annotated: np.ndarray, lines, mode: str, panel_size: int | None, scale: float) -> np.ndarray:
    # Annotated image size.
    h, w = annotated.shape[:2]
    # Panel on the left.
    if mode == "left":
        # Side panel: requested width or 20 % of the image (340 px minimum).
        panel = render_side_panel(lines, panel_size or max(340, round(w * 0.2)), h, scale)
        # Panel and image side by side.
        canvas = np.hstack([panel, annotated])
    # Panel above the image (in 3 columns).
    elif mode == "top":
        canvas = np.vstack([render_panel(lines, w, panel_size, scale, columns=3), annotated])
    # Panel overlaid on the top of the image.
    else:  # overlay
        # Panel as wide as the image.
        panel = render_panel(lines, w, panel_size, scale, columns=3)
        # Copy so the original image is left untouched.
        canvas = annotated.copy()
        # Height of the overlaid area (no more than the image).
        ph = min(panel.shape[0], h)
        # Semi-transparent blend: 35 % image and 65 % dark panel.
        canvas[:ph] = cv2.addWeighted(annotated[:ph], 0.35, panel[:ph], 0.65, 0)
        # Mask of the panel's (bright) text pixels.
        mask = panel[:ph].any(axis=2) & (panel[:ph].max(axis=2) > 100)
        # Text is painted opaque so it stays readable.
        canvas[:ph][mask] = panel[:ph][mask]
    # Final frame with panel.
    return canvas


def even_canvas(image: np.ndarray) -> np.ndarray:
    """Pad to width multiple of 4 and even height (I420/NV12 encoders and raw BGR row alignment)."""
    # Current size.
    h, w = image.shape[:2]
    # Columns missing to a multiple of 4 and the row missing for an even height.
    pad_w, pad_h = (-w) % 4, h % 2
    # If needed, add a black border at the bottom and right.
    if pad_w or pad_h:
        image = cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    # Image with a size valid for the encoder.
    return image


def draw_detections(image: np.ndarray, detections: sv.Detections, bold: bool = False) -> np.ndarray:
    """Boxes and ground polygons; boxes only when the model gives no polygon (plain detectors).

    ``bold`` (used over the ground grid): thicker lines with a black outline and a stronger fill, so the detections
    stand out from the grid lines.
    """
    # Over the ground grid: black outline under boxes, polygons and front edges.
    thickness = 4 if bold else 2
    if bold and len(detections):
        image = image.copy()
        for index, box in enumerate(np.round(detections.xyxy).astype(int)):
            cv2.rectangle(image, (box[0], box[1]), (box[2], box[3]), (0, 0, 0), thickness // 2 + 3)
            if "polygon" in detections.data:
                polygon = np.round(detections.data["polygon"][index]).astype(np.int32)
                cv2.polylines(image, [polygon], True, (0, 0, 0), thickness + 4, cv2.LINE_AA)
                cv2.line(image, tuple(polygon[0]), tuple(polygon[1]), (0, 0, 0), thickness * 2 + 4, cv2.LINE_AA)
    # Polygon model: boxes + filled polygon + marked front side.
    if "polygon" in detections.data:
        return draw_ground_polygons(
            image, detections, thickness=thickness, fill_opacity=0.35 if bold else 0.25, palette=PALETTE
        )
    # Copy so the original frame is left untouched.
    annotated = image.copy()
    # Draw each box.
    for index, box in enumerate(np.round(detections.xyxy).astype(int)):
        # Detection class (0 if the model gives no class).
        class_id = int(detections.class_id[index]) if detections.class_id is not None else 0
        # Class colour, the same palette as the panel.
        colour = PALETTE.by_idx(class_id).as_bgr()
        # Box rectangle.
        cv2.rectangle(annotated, (box[0], box[1]), (box[2], box[3]), colour, thickness)
    # Annotated image.
    return annotated


def class_colours(detections: sv.Detections) -> list[tuple[int, int, int]]:
    """BGR colour of each detection, from the same palette as the boxes and polygons."""
    ids = detections.class_id if detections.class_id is not None else np.zeros(len(detections), int)
    return [PALETTE.by_idx(int(i)).as_bgr() for i in ids]


class Renderer:
    """Background thread: draw boxes and polygons, add the panel, encode (and show) each frame, in order."""

    def __init__(
        self, args: argparse.Namespace, fps: float, scale: float, ground: GroundPlane | None = None
    ) -> None:
        # Command-line options, output FPS and text scale.
        self.args, self.fps, self.scale = args, fps, scale
        # Optional ground plane (--ground): grid under the detections, vectors over them.
        self.ground = ground
        # The writer is created with the first frame, once the final size with panel is known.
        self.writer = None
        # First error raised in the thread (re-raised in the main thread).
        self.error: BaseException | None = None
        # True if the user presses 'q' in the --show window.
        self.quit = False
        # Bounded queue of frames to draw: if the encoder is slow, it throttles the main loop.
        self.queue: queue.Queue = queue.Queue(maxsize=4)  # bounded: the FPS total feels the encoder's pace
        # Daemon thread running _run.
        self.thread = threading.Thread(target=self._run, daemon=True)
        # Start the thread.
        self.thread.start()

    @property
    def stopped(self) -> bool:
        # If the thread failed, re-raise the error in the main thread.
        if self.error is not None:
            raise RuntimeError("Video drawing or encoding failed") from self.error
        # Otherwise, report whether the user asked to stop.
        return self.quit

    def submit(self, image: np.ndarray, detections: sv.Detections, lines) -> None:
        # Queue the frame, its detections and the panel lines (blocks when the queue is full).
        self.queue.put((image, detections, lines))

    def _run(self) -> None:
        # Shortcut to the options.
        args = self.args
        # Process items until None arrives (the close signal).
        while (item := self.queue.get()) is not None:
            # After an error or 'q', just drain the queue so submit() does not block.
            if self.error is not None or self.quit:
                continue  # drain until close()
            # Any failure is stored in self.error.
            try:
                # Unpack the work item.
                image, detections, lines = item
                # Ground boxes and polygons (or boxes only, if the model gives no polygon) drawn on the image.
                if self.ground is None:
                    annotated = draw_detections(image, detections)
                else:
                    # Order: floor (grid, horizon, axes, marks), then detections, then position vectors.
                    annotated = draw_detections(self.ground.draw_floor(image, self.scale), detections, bold=True)
                    annotated = self.ground.draw_vectors(annotated, detections, self.scale, class_colours(detections))
                # Add the panel and pad to the size the encoder needs.
                canvas = even_canvas(compose(annotated, lines, args.info, args.panel_size, self.scale))
                # First frame: create the writer with the final size.
                if self.writer is None:
                    # Canvas size with panel.
                    h, w = canvas.shape[:2]
                    # GStreamer or OpenCV depending on --writer.
                    self.writer = (
                        GstWriter(args.output, w, h, self.fps, args.encoder)
                        if args.writer == "gstreamer"
                        else CvWriter(args.output, w, h, self.fps)
                    )
                    # Report the file, size, panel position and writer.
                    print(f"Output {args.output} {w}x{h}, panel {args.info}, writer {args.writer}")
                # Write the frame to the video.
                self.writer.write(canvas)
                # With --show, also display it in a window.
                if args.show:
                    # Show the frame.
                    cv2.imshow("RFDETRPoly", canvas)
                    # Pressing 'q' requests a stop.
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        self.quit = True
            except BaseException as error:  # noqa: BLE001 - reported in the main thread via .stopped
                # Store the error for the main thread.
                self.error = error

    def close(self) -> None:
        # Close signal for the thread.
        self.queue.put(None)
        # Wait for it to draw and write everything pending.
        self.thread.join()
        # Close the video (GStreamer finalises the file).
        if self.writer is not None:
            self.writer.close()
        # Close the --show windows.
        if self.args.show:
            cv2.destroyAllWindows()
        # If the thread raised an error, re-raise it now.
        if self.error is not None:
            raise RuntimeError("Video drawing or encoding failed") from self.error


# --------------------------------------------------------------------------------------------------------- main
def main() -> None:
    # Argument parser; the description is the first line of the module docstring.
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # Model: .pth, .onnx or .trt.
    parser.add_argument("model", type=Path, help=".pth, .onnx or .trt (RF-DETR Poly, YOLOX-Poly or a box detector)")
    # Input: video, URI or image folder.
    parser.add_argument("input", help="video file, URI or image folder")
    # Output video.
    parser.add_argument("output", type=Path, help="output video (.mp4, .mkv, .mov, .avi)")
    # Panel position: left, top or overlay.
    parser.add_argument("--info", choices=["left", "top", "overlay"], default="top", help="panel position")
    # Panel size in pixels (width when on the left, height when on top).
    parser.add_argument("--panel-size", type=int, help="panel width (left) or height (top/overlay) in pixels")
    # Panel text scale.
    parser.add_argument("--font-scale", type=float, help="text scale (default from image height)")
    # Precision (PyTorch only; exported files fix it).
    parser.add_argument("--precision", choices=["fp32", "fp16", "int8"], help="PyTorch only; exported files fix it")
    # Device: auto, cpu, cuda or cuda:N.
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:N")
    # Detection confidence threshold.
    parser.add_argument("--threshold", type=float, default=0.4)
    # Input reader.
    parser.add_argument("--reader", choices=["gstreamer", "opencv"], default="gstreamer")
    # Output writer.
    parser.add_argument("--writer", choices=["gstreamer", "opencv"], default="gstreamer")
    # GStreamer H.264 encoder.
    parser.add_argument("--encoder", choices=sorted(ENCODERS), default="x264", help="GStreamer H.264 encoder")
    # Output FPS (10 by default for folders, the input's for videos).
    parser.add_argument(
        "--fps", type=float, default=None, help="output FPS (image folders: 10 by default; videos: the input's)"
    )
    # Maximum number of frames to process.
    parser.add_argument("--max-frames", type=int)
    # Disable NMS (every detection above the threshold is kept).
    parser.add_argument(
        "--all-classes",
        action="store_true",
        help="no NMS: keep every detection above the threshold (same as --nms 1)",
    )
    # Class-agnostic NMS IoU (1 turns it off).
    parser.add_argument(
        "--nms",
        type=float,
        default=DEFAULT_NMS_IOU,
        help=f"class-agnostic NMS IoU that removes duplicate detections (default {DEFAULT_NMS_IOU}; 1 = off)",
    )
    # Class merge by name ('none' turns it off).
    parser.add_argument(
        "--merge",
        default=None,
        help=f"merge classes by name, e.g. van=car,motorcycle=bicycle (default {DEFAULT_VIDEO_MERGE} when the model "
        "has those classes; 'none' = off)",
    )
    # Do not trace the PyTorch model with TorchScript.
    parser.add_argument("--no-compile", action="store_true", help="PyTorch: skip the torchscript trace")
    # Also show the frames in a window.
    parser.add_argument("--show", action="store_true", help="also show the frames in a window (q to stop)")
    # Ground-plane calibration: metric grid, axes and per-object position vectors.
    parser.add_argument(
        "--ground",
        type=Path,
        help="JSON with the ground homography (points, 3x3 matrix or camera K/height/angles): draws a metric grid, "
        "the axes and the position vectors of each object (see stamp/ground_plane.py)",
    )
    # rfdetr ONNX: do not downscale the frame with OpenCV before predict() (rfdetr's original, slower path).
    parser.add_argument(
        "--no-cpu-resize",
        action="store_true",
        help="RF-DETR ONNX: pass the full frame to rfdetr's float preprocessing instead of resizing it in uint8 first",
    )
    # Parse the arguments.
    args = parser.parse_args()

    # Open the input: info and frame generator (folder FPS: --fps or 10).
    source, frames = open_source(args.input, args.reader, args.fps or 10.0)
    # For videos, --fps replaces the input FPS in the output video.
    if args.fps and source.kind == "video":
        source.fps = args.fps
    # Load the model with the runtime matching its extension.
    model = PolyModel(
        args.model, args.device, args.precision, compile_native=not args.no_compile, cpu_resize=not args.no_cpu_resize
    )
    # NMS IoU: None (off) with --all-classes or --nms >= 1.
    model.nms_iou = None if args.all_classes or args.nms >= 1 else args.nms
    # Merge requested by the user (None = use the default).
    merge = args.merge
    # Without --merge the default merge is used.
    if merge is None:
        # Default: van=car (the model swaps them frame to frame), only if the model has both classes.
        # Default merge pairs.
        pairs = parse_merge(DEFAULT_VIDEO_MERGE).items()
        # Only the pairs whose two classes exist in the model.
        merge = ",".join(f"{a}={b}" for a, b in pairs if a in model.class_names and b in model.class_names)
    # Apply the merge to the model.
    model.set_merge(merge)
    # Configuration summary: runtime, device and input data.
    print(
        f"{model.runtime} {model.precision} on {model.device} | {source.kind} {source.width}x{source.height} "
        f"@ {source.fps:.2f} fps, {source.total or '?'} frames, reader {source.reader}"
    )
    # Text scale: the requested one, or proportional to the image height (between 0.5 and 1.2).
    scale = args.font_scale or max(0.5, min(1.2, source.height / 1080 * 0.85))

    # Create the output folder if it does not exist.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Empty statistics and written-frame counter.
    stats, written = Stats(), 0
    # Start the drawing/encoding thread.
    # Ground plane for the frame size, if --ground was given.
    ground = GroundPlane.from_json(args.ground, source.width, source.height) if args.ground else None
    if ground is not None:
        global PALETTE
        PALETTE = GROUND_PALETTE
    if ground is not None:
        horizon = ground.horizon_v()
        print(f"Ground plane: {ground.source}; horizon at v={horizon:.0f} px" if horizon is not None
              else f"Ground plane: {ground.source}")
    renderer = Renderer(args, source.fps, scale, ground)
    # Whether the model warm-up has been done.
    warmed_up = False
    # Overall start time.
    start_all = time.perf_counter()
    # Timestamps to measure each loop iteration.
    last = start_loop = start_all
    # try/finally: the video is closed properly even on errors or Ctrl+C.
    try:
        # Iterate over the frames, decoded in a separate thread.
        for frame in prefetch(frames):
            # Stop at --max-frames.
            if args.max_frames is not None and frame.index >= args.max_frames:
                break
            if renderer.stopped:  # window closed with q, or the encoder failed
                break
            if not warmed_up:  # first runs build kernels / caches and would skew the timings
                # Three throwaway inferences.
                for _ in range(3):
                    model.predict(frame.image, args.threshold)
                # Warm-up done.
                warmed_up = True
                # Loop timings start counting from here.
                last = start_loop = time.perf_counter()
            # Frame inference: detections and time in seconds.
            detections, seconds = model.predict(frame.image, args.threshold)
            # Time in ms for the moving average.
            stats.infer_ms.append(seconds * 1000)
            # Time in ms for the final summary.
            stats.all_infer_ms.append(seconds * 1000)
            # Drawing, panel and encoding run in the renderer thread, overlapped with the next inference.
            # Send the frame to the drawing thread with its detections and panel lines.
            renderer.submit(
                frame.image, detections, panel_lines(model, source, frame, detections, stats, args.threshold)
            )
            # One more frame.
            written += 1
            # Current time.
            now = time.perf_counter()
            # Duration of this iteration (read + inference + waiting for the encoder).
            stats.loop_s.append(now - last)
            # Keep it for the next iteration.
            last = now
            # Report progress every 50 frames.
            if written % 50 == 0:
                print(
                    f"  {written} frames | inference {np.mean(stats.infer_ms):.1f} ms | "
                    f"{1 / np.mean(stats.loop_s):.1f} fps total",
                    flush=True,
                )
    except KeyboardInterrupt:
        # On Ctrl+C, save the video with what has been processed so far.
        print("Interrupted: closing the video with the frames processed so far.")
    finally:
        # Finish drawing and encoding what is pending and close the video.
        renderer.close()
        # Loop time includes encoding the last frames.
        last = time.perf_counter() if written else last  # include the frames still being encoded

    # Loop duration from the warm-up to the video close.
    loop_wall = last - start_loop
    # Total duration, warm-up included.
    wall = time.perf_counter() - start_all
    # All inference times (a single 0 if no frame was processed, to avoid failing).
    times = np.array(stats.all_infer_ms) if stats.all_infer_ms else np.zeros(1)
    # Run summary.
    summary = {
        # Model, runtime, precision and device.
        "model": str(args.model),
        "runtime": model.runtime,
        "precision": model.precision,
        "device": model.device,
        # Input and number of processed frames.
        "input": args.input,
        "frames": written,
        # Postprocess parameters.
        "threshold": args.threshold,
        "nms_iou": model.nms_iou,
        "merge": model.merge,
        # Panel, reader and writer options.
        "info": args.info,
        "reader": args.reader,
        "writer": args.writer,
        "cpu_resize": model.cpu_resize,
        # Inference times: mean, median and 95th percentile (ms).
        "inference_ms_mean": round(float(times.mean()), 2),
        "inference_ms_median": round(float(np.median(times)), 2),
        "inference_ms_p95": round(float(np.percentile(times, 95)), 2),
        # FPS of the model alone.
        "model_fps": round(1000 / float(times.mean()), 1) if times.mean() else None,
        # Real FPS of the whole pipeline (read + inference + drawing + encoding).
        "total_fps": round(written / loop_wall, 1) if loop_wall else None,
        # Total time in seconds.
        "wall_s": round(wall, 1),
    }
    # Save the summary next to the video as OUTPUT.stats.json.
    args.output.with_name(args.output.name + ".stats.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    # And print it.
    print(json.dumps(summary, indent=1))


# Run main() only when the script is launched directly (not when imported).
if __name__ == "__main__":
    main()
