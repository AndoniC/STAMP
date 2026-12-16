"""Run RFDETRPoly live and show the annotated frames in a window (video_poly.py without the output video).

Usage:
    python online_poly.py MODEL INPUT [--ground calib.json] [--info top|left|overlay] [--fullscreen]
                          [--precision fp32|fp16] [--device auto|cpu|cuda:0] [--threshold 0.4]
                          [--reader gstreamer|opencv] [--fps 10] [--no-sync] [--camera-size 1280x720]
                          [--nms 0.7] [--merge van=car | none]

INPUT can be:
    video.mp4                 a video file (played at its own frame rate; --no-sync = as fast as possible)
    folder/                   a folder of images (shown at --fps, 10 by default)
    image.jpg                 a single image (stays on screen until ESC)
    0, 1, ...                 a local camera (index; --camera-size WxH asks the camera for that size)
    rtsp://user:pass@host/... an RTSP camera (also rtsps://, rtmp://, udp://, srt://, http://)

Cameras and RTSP streams are live: a reader thread keeps only the newest frame, so when inference is slower than
the camera old frames are dropped instead of piling up (no growing delay).

Keys (window focused):
    S          show / hide the ground plane (only with --ground)
    F1         full screen on / off
    Ctrl+P     move the panel: top -> left -> overlay -> top
    Space      pause / resume;  N = next frame while paused (files and folders)
    ESC        quit (closing the window also quits)

Model, runtimes, panel, postprocess (NMS, van=car) and ground drawing are the same as video_poly.py: this script
imports them from there. Inference runs in a background thread, overlapped with drawing and display (OpenCV
windows must stay in the main thread). The window keeps the image aspect ratio: the frame is letterboxed into it.
"""

# Allows modern type annotations (int | None, list[str]) on any Python 3 version.
from __future__ import annotations

# Command-line argument parsing.
import argparse
# Screen size on Windows (user32.GetSystemMetrics) and Ctrl state (GetKeyState).
import ctypes
# os.name: Windows-only paths (DirectShow cameras, user32).
import os
# Queue between the inference thread and the display loop.
import queue
# sys.path, to import video_poly.py from this folder.
import sys
# Background threads: newest frame of a live source, inference.
import threading
# High-resolution timer (perf_counter) for timings and playback pacing.
import time
# Iterator type to annotate the frame generators.
from collections.abc import Iterator
# Cross-platform file paths.
from pathlib import Path

# OpenCV: window, keys, local cameras.
import cv2
# Numeric arrays for images and statistics.
import numpy as np

# The embedded Python ignores the script folder: add it so video_poly imports.
sys.path.insert(0, str(Path(__file__).resolve().parent))
# Everything shared with video_poly.py: model, readers, panel, drawing.
import video_poly as vp  # noqa: E402
# Ground plane (grid, horizon, axes, position vectors).
from video_poly import GroundPlane  # noqa: E402

# Window name.
WINDOW = "STAMP online"
# Key help shown in the window title.
HELP = "S ground | F1 full screen | Ctrl+P panel | Space pause | N next | ESC quit"
# Panel positions cycled with Ctrl+P.
PANEL_MODES = ["top", "left", "overlay"]
# URI schemes treated as live streams (newest frame only).
LIVE_SCHEMES = ("rtsp://", "rtsps://", "rtmp://", "udp://", "srt://", "http://", "https://")
# Key codes returned by cv2.waitKeyEx.
KEY_ESC, KEY_SPACE, KEY_CTRL_P = 27, 32, 16
# F1: Win32 backend (VK_F1 << 16) and GTK/Qt (X11 keysym).
KEYS_F1 = {0x700000, 0xFFBE}


# ------------------------------------------------------------------------------------------------------ inputs
def screen_size() -> tuple[int, int]:
    """Primary screen size in pixels (1920x1080 when it cannot be asked)."""
    # Windows: ask user32 for the screen size.
    if os.name == "nt":
        try:
            # SM_CXSCREEN = 0, SM_CYSCREEN = 1.
            return ctypes.windll.user32.GetSystemMetrics(0), ctypes.windll.user32.GetSystemMetrics(1)
        except (AttributeError, OSError):
            pass
    # Other systems: a common size; the window can be resized by hand.
    return 1920, 1080


def ctrl_down() -> bool:
    """True while Ctrl is held (Windows only; elsewhere Ctrl+P arrives as code 16)."""
    # GetKeyState(VK_CONTROL): high bit set while pressed.
    if os.name == "nt":
        try:
            return bool(ctypes.windll.user32.GetKeyState(0x11) & 0x8000)
        except (AttributeError, OSError):
            return False
    return False


def read_camera(capture: cv2.VideoCapture, first: np.ndarray) -> Iterator[vp.Frame]:
    """Frames of a local camera (the first one was already read to learn the size)."""
    # Frame counter.
    index = 0
    # try/finally: the camera is released no matter how the generator ends.
    try:
        # Frame already read when opening.
        image = first
        while image is not None:
            # Yield the frame.
            yield vp.Frame(index, f"frame {index}", image)
            # Next index.
            index += 1
            # Next camera frame (None when the camera stops).
            ok, image = capture.read()
            image = image if ok else None
    finally:
        # Free the camera for other programs.
        capture.release()


def open_camera(index: int, size: str | None) -> tuple[vp.SourceInfo, Iterator[vp.Frame]]:
    """Open local camera ``index`` (DirectShow on Windows: opens much faster than Media Foundation)."""
    # Camera backend: DirectShow on Windows, the default elsewhere (V4L2 on Linux).
    capture = cv2.VideoCapture(index, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
    # Not found: error.
    if not capture.isOpened():
        raise SystemExit(f"Cannot open camera {index}")
    # --camera-size WxH: ask the camera for that size (MJPG allows high sizes over USB).
    if size:
        width, height = (int(v) for v in size.lower().split("x"))
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    # Read one frame: the size the camera really gives.
    ok, first = capture.read()
    if not ok:
        capture.release()
        raise SystemExit(f"Camera {index} gives no frames")
    # Frame rate reported by the camera (30 if it reports none).
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    # Camera info: no total (live) and reader "opencv".
    info = vp.SourceInfo("video", first.shape[1], first.shape[0], fps, None, "opencv")
    return info, read_camera(capture, first)


def open_input(spec: str, reader: str, folder_fps: float, camera_size: str | None):
    """Open INPUT. Returns (SourceInfo, frame iterator, live)."""
    # Local camera: a bare index (0, 1, ...).
    if spec.isdigit():
        info, frames = open_camera(int(spec), camera_size)
        return info, frames, True
    # Single image: a one-image "folder" (the panel shows its name).
    path = Path(spec)
    if "://" not in spec and path.is_file() and path.suffix.lower() in vp.IMAGE_SUFFIXES:
        decode = vp.decode_image_gst if reader == "gstreamer" else vp.decode_image_cv
        image = decode(path)
        info = vp.SourceInfo("folder", image.shape[1], image.shape[0], folder_fps, 1, reader)
        return info, iter([vp.Frame(0, path.name, image)]), False
    # Video file, image folder or stream URI: video_poly's reader (GStreamer or OpenCV).
    info, frames = vp.open_source(spec, reader, folder_fps)
    # Network streams are live; http(s) files with a known length are played like files.
    live = spec.lower().startswith(LIVE_SCHEMES) and not (spec.lower().startswith("http") and info.total)
    if live:
        info.total = None
    return info, frames, live


class Latest:
    """Read a live source in a thread and keep only the newest frame (older ones are dropped)."""

    def __init__(self, frames: Iterator[vp.Frame]) -> None:
        # Frame generator (camera or stream).
        self.frames = frames
        # Newest frame not taken yet, and whether the source ended.
        self.frame: vp.Frame | None = None
        self.ended = False
        # Error raised by the reader, re-raised in the consumer.
        self.error: BaseException | None = None
        # Frames dropped because a newer one arrived first.
        self.dropped = 0
        # Condition: the consumer waits on it for a new frame.
        self.cond = threading.Condition()
        # Stop request.
        self.stop = False
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        try:
            for frame in self.frames:
                with self.cond:
                    # A frame nobody took: dropped.
                    self.dropped += self.frame is not None
                    self.frame = frame
                    self.cond.notify()
                if self.stop:
                    break
        except Exception as error:  # noqa: BLE001 - re-raised in the consumer
            self.error = error
        finally:
            # Close the generator now (releases the camera / kills GStreamer).
            close = getattr(self.frames, "close", None)
            if close:
                close()
            with self.cond:
                self.ended = True
                self.cond.notify()

    def __iter__(self) -> Iterator[vp.Frame]:
        """Newest frames as they come; ends when the source ends."""
        while True:
            with self.cond:
                while self.frame is None and not self.ended and not self.stop:
                    self.cond.wait(0.1)
                if self.error is not None:
                    raise RuntimeError("Reading the live source failed") from self.error
                frame, self.frame = self.frame, None
                if frame is None:  # ended or stopped
                    return
            yield frame


class Detector:
    """Inference thread: takes frames, runs the model and hands (frame, detections, seconds) to the display loop.

    Files and folders: a small queue, so the reader waits while the display is paused (no frame is skipped).
    Live sources: only the newest result is kept, so the display never lags behind the camera.
    """

    # End-of-input marker.
    END = object()

    def __init__(self, model: vp.PolyModel, frames, live: bool, threshold: float) -> None:
        self.model, self.frames, self.live, self.threshold = model, frames, live, threshold
        # Results: (frame, detections, seconds), an exception or END.
        self.results: queue.Queue = queue.Queue(maxsize=1 if live else 2)
        # Stop request from the display loop.
        self.stop = False
        threading.Thread(target=self._run, daemon=True).start()

    def _put(self, item) -> None:
        if self.live:
            # Replace an unshown result with the newer one.
            try:
                self.results.get_nowait()
            except queue.Empty:
                pass
            self.results.put(item)
            return
        # Files: wait for room (paused display), but give up on stop.
        while not self.stop:
            try:
                self.results.put(item, timeout=0.1)
                return
            except queue.Full:
                pass

    def _run(self) -> None:
        try:
            warmed_up = False
            for frame in self.frames:
                if self.stop:
                    return
                if not warmed_up:  # first runs build kernels / caches and would skew the timings
                    for _ in range(3):
                        self.model.predict(frame.image, self.threshold)
                    warmed_up = True
                detections, seconds = self.model.predict(frame.image, self.threshold)
                self._put((frame, detections, seconds))
        except BaseException as error:  # noqa: BLE001 - re-raised in the display loop
            self._put(error)
            return
        # End-of-input marker.
        self._put(self.END)

    def get(self, timeout: float):
        """Next result, END, or None if nothing arrived within ``timeout`` s."""
        try:
            item = self.results.get(timeout=timeout)
        except queue.Empty:
            return None
        if isinstance(item, BaseException):
            raise RuntimeError("Inference failed") from item
        return item


# ------------------------------------------------------------------------------------------------------ drawing
def render(image, detections, lines, ground: GroundPlane | None, show_ground: bool, mode: str, panel_size, scale):
    """Annotated frame with panel, in the same order as video_poly.py: floor, detections, position vectors."""
    if ground is not None and show_ground:
        annotated = vp.draw_detections(ground.draw_floor(image, scale), detections, bold=True)
        annotated = ground.draw_vectors(annotated, detections, scale, vp.class_colours(detections))
    else:
        annotated = vp.draw_detections(image, detections)
    return vp.compose(annotated, lines, mode, panel_size, scale)


def letterbox(canvas: np.ndarray, width: int, height: int) -> np.ndarray:
    """Fit ``canvas`` into width x height keeping its aspect ratio (black bars)."""
    h, w = canvas.shape[:2]
    if width <= 0 or height <= 0 or (w, h) == (width, height):
        return canvas
    s = min(width / w, height / h)
    # INTER_LINEAR: 2.7 ms for a 2688-wide canvas against 9 ms with INTER_AREA.
    resized = cv2.resize(canvas, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_LINEAR)
    out = np.zeros((height, width, 3), np.uint8)
    y, x = (height - resized.shape[0]) // 2, (width - resized.shape[1]) // 2
    out[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return out


def label_corner(image: np.ndarray, text: str) -> None:
    """Orange text with a black outline in the bottom-right corner (in place)."""
    scale = max(0.6, image.shape[0] / 1080)
    thickness = max(2, round(scale * 2))
    (w, h), _ = cv2.getTextSize(text, vp.FONT, scale, thickness)
    org = (image.shape[1] - w - round(20 * scale), image.shape[0] - round(20 * scale))
    cv2.putText(image, text, org, vp.FONT, scale, (0, 0, 0), thickness + 4, cv2.LINE_AA)
    cv2.putText(image, text, org, vp.FONT, scale, (60, 170, 255), thickness, cv2.LINE_AA)


def fit_window(canvas: np.ndarray) -> None:
    """Size the (non full screen) window to the canvas, at most 90 % of the screen."""
    sw, sh = screen_size()
    h, w = canvas.shape[:2]
    s = min(1.0, sw * 0.9 / w, sh * 0.9 / h)
    cv2.resizeWindow(WINDOW, round(w * s), round(h * s))


def set_fullscreen(on: bool) -> None:
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN if on else cv2.WINDOW_NORMAL)


def window_closed() -> bool:
    # The user closed the window with its X button.
    try:
        return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


# --------------------------------------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", type=Path, help=".pth, .onnx or .trt (RF-DETR Poly, YOLOX-Poly or a box detector)")
    parser.add_argument("input", help="video file, image folder, image, camera index (0, 1...) or rtsp:// URI")
    parser.add_argument("--ground", type=Path, help="ground-plane JSON (see docs/ground_plane.md); S toggles it")
    parser.add_argument("--info", choices=PANEL_MODES, default="top", help="initial panel position (Ctrl+P cycles)")
    parser.add_argument("--panel-size", type=int, help="panel width (left) or height (top/overlay), initial position")
    parser.add_argument("--font-scale", type=float, help="text scale (default from image height)")
    parser.add_argument("--fullscreen", action="store_true", help="start in full screen (F1 toggles)")
    parser.add_argument("--precision", choices=["fp32", "fp16", "int8"], help="PyTorch only; exported files fix it")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:N")
    parser.add_argument("--threshold", type=float, default=0.4)
    parser.add_argument("--reader", choices=["gstreamer", "opencv"], default="gstreamer",
                        help="files, folders and URIs (local cameras always use OpenCV)")
    parser.add_argument("--fps", type=float, default=None, help="image folders: display rate (10 by default)")
    parser.add_argument("--no-sync", action="store_true", help="files and folders: as fast as possible, not at their fps")
    parser.add_argument("--camera-size", help="local camera: requested size, e.g. 1280x720")
    parser.add_argument("--all-classes", action="store_true", help="no NMS (same as --nms 1)")
    parser.add_argument("--nms", type=float, default=vp.DEFAULT_NMS_IOU,
                        help=f"class-agnostic NMS IoU (default {vp.DEFAULT_NMS_IOU}; 1 = off)")
    parser.add_argument("--merge", default=None,
                        help=f"merge classes, e.g. van=car (default {vp.DEFAULT_VIDEO_MERGE} when possible; 'none' = off)")
    parser.add_argument("--no-compile", action="store_true", help="PyTorch: skip the torchscript trace")
    parser.add_argument("--no-cpu-resize", action="store_true", help="RF-DETR ONNX: rfdetr's own float preprocessing")
    args = parser.parse_args()

    # Input: info, frames and whether it is live.
    source, frames, live = open_input(args.input, args.reader, args.fps or 10.0, args.camera_size)
    # Model (runtime from the extension) and postprocess, as in video_poly.py.
    model = vp.PolyModel(
        args.model, args.device, args.precision, compile_native=not args.no_compile, cpu_resize=not args.no_cpu_resize
    )
    model.nms_iou = None if args.all_classes or args.nms >= 1 else args.nms
    merge = args.merge
    if merge is None:
        pairs = vp.parse_merge(vp.DEFAULT_VIDEO_MERGE).items()
        merge = ",".join(f"{a}={b}" for a, b in pairs if a in model.class_names and b in model.class_names)
    model.set_merge(merge)
    kind = "live" if live else source.kind
    print(
        f"{model.runtime} {model.precision} on {model.device} | {kind} {source.width}x{source.height} "
        f"@ {source.fps:.2f} fps, {source.total or '?'} frames"
    )
    scale = args.font_scale or max(0.5, min(1.2, source.height / 1080 * 0.85))

    # Ground plane: with it, the detection colours avoid the grid's red/green and the vectors' colours.
    ground = GroundPlane.from_json(args.ground, source.width, source.height) if args.ground else None
    if ground is not None:
        vp.PALETTE = vp.GROUND_PALETTE
        horizon = ground.horizon_v()
        print(f"Ground plane: {ground.source}" + (f"; horizon at v={horizon:.0f} px" if horizon is not None else ""))

    # Frame source: newest-frame thread for live inputs, decode-ahead thread for files and folders.
    reader = Latest(frames) if live else None
    # Inference runs in its own thread, overlapped with drawing and display (which must stay in this thread).
    detector = Detector(model, reader if live else vp.prefetch(frames), live, args.threshold)

    # Window: resizable; the image is letterboxed into it.
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setWindowTitle(WINDOW, f"{WINDOW} - {args.model.name} - {HELP}")
    if args.fullscreen:
        set_fullscreen(True)
    # View state.
    show_ground, mode, paused, fullscreen = True, args.info, False, args.fullscreen
    # Last frame and detections (re-drawn when a key changes the view), and whether it must be re-drawn.
    last, dirty, ended = None, False, False
    # Canvas size of the last draw (the window is refitted when the panel position changes its shape).
    shape, view = None, None
    stats, shown = vp.Stats(), 0
    # Pacing of files and folders: time the next frame is due (live sources: as they come).
    period = 0.0 if args.no_sync or live else 1.0 / source.fps
    due = tick = None
    step = False  # N pressed while paused

    print(f"Keys: {HELP}")
    try:
        while True:
            # ---- next frame and its detections (unless paused, finished or not due yet)
            now = time.perf_counter()
            if not ended and (step or (not paused and (due is None or now >= due))):
                item = detector.get(timeout=0.005)
                if item is Detector.END:
                    ended = True
                    print("End of input: ESC to quit (S, F1 and Ctrl+P still work).")
                    cv2.setWindowTitle(WINDOW, f"{WINDOW} - end of input - {HELP}")
                elif item is not None:
                    frame, detections, seconds = item
                    stats.infer_ms.append(seconds * 1000)
                    stats.all_infer_ms.append(seconds * 1000)
                    now = time.perf_counter()
                    # Time between shown frames: the "Total FPS" of the panel.
                    if tick is not None:
                        stats.loop_s.append(now - tick)
                    tick = now
                    # Next frame due one period later; when slower than the source, do not try to catch up.
                    due = now if due is None else max(due + period, now - period)
                    last, dirty, step = (frame, detections), True, False
                    shown += 1

            # ---- draw (new frame, view change or window resized)
            if cv2.getWindowImageRect(WINDOW)[2:] != view:
                dirty = True
            if dirty and last is not None:
                frame, detections = last
                lines = vp.panel_lines(model, source, frame, detections, stats, args.threshold)
                if ground is not None:
                    lines.append(("Ground", "on (S)" if show_ground else "off (S)", None))
                size = args.panel_size if mode == args.info else None
                canvas = render(frame.image, detections, lines, ground, show_ground, mode, size, scale)
                if canvas.shape != shape and not fullscreen:
                    fit_window(canvas)
                shape = canvas.shape
                view = cv2.getWindowImageRect(WINDOW)[2:]
                shown_image = letterbox(canvas, *view)
                # Paused: a label in the bottom-right corner (not in the panel, so the window keeps its size).
                if paused:
                    label_corner(shown_image, "PAUSED (Space)")
                cv2.imshow(WINDOW, shown_image)
                dirty = False

            # ---- keys; files and folders wait until the next frame is due
            if paused or ended:
                wait = 30
            elif period and due is not None:
                wait = min(30, max(1, round((due - time.perf_counter()) * 1000)))
            else:
                wait = 1
            key = cv2.waitKeyEx(wait)
            if window_closed():
                break
            if key == -1:
                continue
            low = key & 0xFF if key < 0x10000 else key
            if low == KEY_ESC:
                break
            if low in (ord("s"), ord("S")):
                if ground is None:
                    print("No ground plane: start with --ground calib.json")
                else:
                    show_ground, dirty = not show_ground, True
            elif key in KEYS_F1:
                fullscreen = not fullscreen
                set_fullscreen(fullscreen)
                if not fullscreen and shape is not None:
                    fit_window(np.empty(shape, np.uint8))
                dirty = True
            elif low == KEY_CTRL_P or (low in (ord("p"), ord("P")) and ctrl_down()):
                mode, dirty = PANEL_MODES[(PANEL_MODES.index(mode) + 1) % len(PANEL_MODES)], True
            elif low == KEY_SPACE:
                paused, dirty = not paused, True
                # Resume: no catch-up, and the pause does not count in the FPS.
                due = tick = None
            elif low in (ord("n"), ord("N")) and paused and not live:
                step = True
    except KeyboardInterrupt:
        pass
    finally:
        detector.stop = True
        if reader is not None:
            reader.stop = True
        cv2.destroyAllWindows()

    times = np.array(stats.all_infer_ms) if stats.all_infer_ms else np.zeros(1)
    dropped = f", {reader.dropped} live frames dropped by the reader" if reader is not None else ""
    print(f"{shown} frames shown, inference mean {times.mean():.1f} ms (p95 {np.percentile(times, 95):.1f} ms){dropped}")


if __name__ == "__main__":
    main()
