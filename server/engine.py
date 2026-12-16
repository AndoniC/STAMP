"""Inference engine for the web API: online_poly.py without the OpenCV window.

Same model, readers, postprocess, panel and ground drawing as tools/online_poly.py and tools/video_poly.py (imported
from there). Instead of cv2.imshow, the annotated frame is kept as the latest JPEG for the MJPEG stream, and the
view keys become parameters that the API changes while running:

    live (no restart)      threshold, nms, merge, show_ground, show_axes, show_vectors, panel, paused, step, jpeg_quality, max_width
    run (restart)          model, input, ground, device, precision, reader, fps, no_sync, camera_size, loop, ...

Threads:
    reader     files/folders: decode-ahead (stoppable prefetch); live sources: online_poly.Latest (newest frame only)
    detector   model.predict on each frame (the model is shared: only one detector runs at a time)
    loop       pacing (files play at their fps), stats, drawing and JPEG encoding
"""

from __future__ import annotations

import gc
import os
import queue
import sys
import threading
import time
import traceback
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import online_poly as op  # noqa: E402
import video_poly as vp  # noqa: E402
from video_poly import GroundPlane  # noqa: E402

# Panel positions: the three of online_poly plus "none" (the web shows the figures beside the video).
PANEL_MODES = ["top", "left", "overlay", "none"]
# vp.PALETTE is a module global that online_poly switches when a ground plane is loaded: keep the original.
DEFAULT_PALETTE = vp.PALETTE
# Without a viewer for this long, frames are not drawn nor encoded (inference and stats go on).
VIEWER_IDLE_S = 5.0


@dataclass
class RunConfig:
    """What needs a restart: the model and the input (same names as online_poly.py's options)."""

    model: str = ""
    input: str = ""
    ground: str = ""
    device: str = "auto"
    precision: str = ""  # "" = the model's default (fp32 for .pth; exported files fix it)
    reader: str = "gstreamer"
    fps: float = 10.0  # image folders: display rate
    no_sync: bool = False  # files and folders: as fast as possible
    camera_size: str = ""  # local camera: WxH
    loop: bool = False  # files and folders: start again at the end
    no_compile: bool = False
    no_cpu_resize: bool = False

    @classmethod
    def from_dict(cls, data: dict) -> RunConfig:
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        config = cls(**known)
        config.fps = float(config.fps or 10.0)
        for name in ("model", "input", "ground", "device", "precision", "reader", "camera_size"):
            setattr(config, name, str(getattr(config, name) or "").strip())
        config.device = config.device or "auto"
        if config.reader not in ("gstreamer", "opencv"):
            raise ValueError(f"reader must be gstreamer or opencv, not {config.reader!r}")
        if config.precision not in ("", "fp32", "fp16", "int8"):
            raise ValueError(f"precision must be fp32, fp16 or int8, not {config.precision!r}")
        return config

    def model_key(self) -> tuple:
        """The model is kept loaded while these do not change (changing only the input is fast). The file's mtime is
        included so that a model uploaded again with the same name (/upload_model?overwrite=1) is reloaded."""
        try:
            mtime = os.path.getmtime(self.model)
        except OSError:
            mtime = None
        return (self.model, mtime, self.device, self.precision, self.no_compile, self.no_cpu_resize)


@dataclass
class LiveParams:
    """What changes while running (online_poly's keys and options that do not need a restart)."""

    threshold: float = 0.4
    nms: float = vp.DEFAULT_NMS_IOU  # class-agnostic NMS IoU; >= 1 = off
    merge: str = "auto"  # "auto" = van=car when the model has both; "none" = off; or "a=b,c=d"
    show_ground: bool = True  # metric grid, horizon and distance marks (needs a ground JSON)
    show_axes: bool = True  # coordinate system: X/Y arrows and their labels (needs a ground JSON)
    show_vectors: bool = True  # per-object position vectors in cm (needs a ground JSON)
    panel: str = "top"
    panel_size: int = 0  # 0 = automatic
    font_scale: float = 0.0  # 0 = from the image height
    paused: bool = False
    jpeg_quality: int = 80
    max_width: int = 1920  # the stream is downscaled to this width (0 = original size)

    def update(self, data: dict) -> None:
        """Apply ``data``; nothing changes if any value is invalid."""
        new = LiveParams(**asdict(self))
        new._apply(data)
        for name in self.__dataclass_fields__:
            setattr(self, name, getattr(new, name))

    def _apply(self, data: dict) -> None:
        for name, value in data.items():
            if name not in self.__dataclass_fields__:
                raise ValueError(f"unknown parameter {name!r}")
            kind = type(getattr(self, name))
            if kind is bool:
                value = value if isinstance(value, bool) else str(value).lower() in ("1", "true", "yes", "on")
            else:
                value = kind(value)
            setattr(self, name, value)
        if self.panel not in PANEL_MODES:
            raise ValueError(f"panel must be one of {PANEL_MODES}")
        self.threshold = min(max(self.threshold, 0.0), 1.0)
        self.nms = min(max(self.nms, 0.0), 1.0)
        self.jpeg_quality = min(max(self.jpeg_quality, 10), 100)
        self.max_width = max(self.max_width, 0)


def stoppable_prefetch(frames, stop: threading.Event, size: int = 8):
    """vp.prefetch with a stop: the decode thread gives up and closes the reader (kills gst-launch) on stop.

    vp.prefetch's thread would wait forever on a full queue once nobody reads it, keeping GStreamer alive.
    """
    buffer: queue.Queue = queue.Queue(maxsize=size)
    done = object()

    def worker() -> None:
        try:
            for frame in frames:
                while not stop.is_set():
                    try:
                        buffer.put(frame, timeout=0.1)
                        break
                    except queue.Full:
                        pass
                if stop.is_set():
                    break
        except BaseException as error:  # noqa: BLE001 - re-raised in the consumer
            buffer.put(error)
        finally:
            close = getattr(frames, "close", None)
            if close:
                close()
        buffer.put(done)

    threading.Thread(target=worker, daemon=True, name="prefetch").start()
    while not stop.is_set():
        try:
            item = buffer.get(timeout=0.1)
        except queue.Empty:
            continue
        if item is done:
            return
        if isinstance(item, BaseException):
            raise item
        yield item


# Stages of the timing bar (web: TimingBar). Two threads run in parallel, so the frame rate is set by the slower one:
#   detector thread   wait (next frame from the reader), infer (PolyModel.predict's own timer: upload, preprocess,
#                     network and threshold), post (polygons, class merge and NMS, outside that timer)
#   loop thread       floor, detections, vectors, panel, resize, encode (only while somebody watches the stream)
TIMING_STAGES = ("wait", "infer", "post", "floor", "detections", "vectors", "panel", "resize", "encode")


class Timings:
    """Moving average (last 30 frames) of each stage, in ms. deque.append is thread-safe."""

    def __init__(self, size: int = 30) -> None:
        self.values = {key: deque(maxlen=size) for key in TIMING_STAGES}

    def add(self, key: str, seconds: float) -> None:
        self.values[key].append(seconds * 1000)

    def means(self) -> list[dict]:
        return [{"key": key, "ms": float(np.mean(v)) if v else 0.0} for key, v in self.values.items()]


class Detector:
    """online_poly.Detector with a joinable thread and a threshold read on every frame (changed live)."""

    END = object()

    def __init__(self, model, frames, live: bool, threshold, stop: threading.Event, on_ready=None,
                 timings: Timings | None = None) -> None:
        self.model, self.frames, self.live, self.threshold, self.stop = model, frames, live, threshold, stop
        self.timings = timings
        self.on_ready = on_ready  # called with (seconds to the first frame, seconds of warm-up) once warmed up
        self.created = time.perf_counter()
        self.results: queue.Queue = queue.Queue(maxsize=1 if live else 2)
        self.thread = threading.Thread(target=self._run, daemon=True, name="detector")
        self.thread.start()

    def _put(self, item) -> None:
        if self.live:
            try:
                self.results.get_nowait()
            except queue.Empty:
                pass
            self.results.put(item)
            return
        while not self.stop.is_set():
            try:
                self.results.put(item, timeout=0.1)
                return
            except queue.Full:
                pass

    def _run(self) -> None:
        try:
            warmed_up = False
            frames = iter(self.frames)
            while True:
                tic = time.perf_counter()
                try:
                    frame = next(frames)
                except StopIteration:
                    break
                waited = time.perf_counter() - tic
                if self.stop.is_set():
                    return
                if not warmed_up:  # first runs build kernels / caches and would skew the timings
                    first_frame = time.perf_counter() - self.created
                    tic = time.perf_counter()
                    for _ in range(3):
                        self.model.predict(frame.image, self.threshold())
                    warmed_up = True
                    if self.on_ready is not None:
                        self.on_ready(first_frame, time.perf_counter() - tic)
                else:  # the first wait includes opening the input
                    self._time("wait", waited)
                tic = time.perf_counter()
                detections, seconds = self.model.predict(frame.image, self.threshold())
                self._time("infer", seconds)
                self._time("post", max(0.0, time.perf_counter() - tic - seconds))
                self._put((frame, detections, seconds))
        except BaseException as error:  # noqa: BLE001 - re-raised in the loop
            self._put(error)
            return
        self._put(self.END)

    def _time(self, key: str, seconds: float) -> None:
        if self.timings is not None:
            self.timings.add(key, seconds)

    def get(self, timeout: float):
        try:
            item = self.results.get(timeout=timeout)
        except queue.Empty:
            return None
        if isinstance(item, BaseException):
            raise RuntimeError(f"Inference failed: {item}") from item
        return item


@dataclass
class Snapshot:
    """Figures of the last frame for the status endpoint."""

    frame_index: int = -1
    frame_name: str = ""
    detections: int = 0
    counts: dict = field(default_factory=dict)
    infer_ms: float = 0.0
    mean_infer_ms: float = 0.0
    model_fps: float = 0.0
    total_fps: float = 0.0
    shown: int = 0
    dropped: int = 0


class Engine:
    """One model, one input, one annotated stream shared by every viewer."""

    def __init__(self) -> None:
        self.config = RunConfig()
        self.params = LiveParams()
        self.state = "idle"  # idle, loading, running, ended, error
        self.message = "Stopped"
        self.control = threading.Lock()  # start/stop one at a time
        self.view_lock = threading.Lock()  # params / last frame between the API and the loop
        self.stop_event = threading.Event()
        self.loop_thread: threading.Thread | None = None
        self.detector: Detector | None = None
        self.reader: op.Latest | None = None
        self.model = None
        self.model_key: tuple | None = None
        self.source: vp.SourceInfo | None = None
        self.live = False
        self.ground: GroundPlane | None = None
        self.stats = vp.Stats()
        self.snapshot = Snapshot()
        self.step_request = False
        self._resume = False  # set by set_params(paused=False): the loop resets its pacing
        self.dirty = False
        self.last = None  # (frame, detections)
        # Latest JPEG and its sequence number; viewers wait on the condition for a newer one.
        self.jpeg: bytes | None = None
        self.jpeg_seq = 0
        self.jpeg_cond = threading.Condition()
        self.viewers = 0
        self.last_view = 0.0
        # Engine messages for the web (GET /logs?since=<id>). Ids grow from 1; "session" changes when the API restarts,
        # so the web knows its last id no longer applies.
        self.timings = Timings()
        self.logs: deque = deque(maxlen=2000)
        self.log_lock = threading.Lock()
        self.log_id = 0
        self.log_session = uuid.uuid4().hex[:12]
        self.started_at: float | None = None
        self.log("Engine ready")

    # ------------------------------------------------------------------------------------------------ helpers
    def log(self, text: str, level: str = "info") -> None:
        with self.log_lock:
            self.log_id += 1
            self.logs.append({"id": self.log_id, "t": time.time(), "level": level, "text": text})
        print(f"[engine] {level.upper()}: {text}", flush=True)

    def logs_since(self, since: int) -> list[dict]:
        with self.log_lock:
            return [e for e in self.logs if e["id"] > since]

    def clear_logs(self) -> None:
        """Empty the message list (ids keep growing, so clients polling with ``since`` are not confused)."""
        with self.log_lock:
            self.logs.clear()

    def _set_state(self, state: str, message: str, level: str = "info") -> None:
        self.state, self.message = state, message
        self.log(message, level)

    def _merge_text(self, merge: str | None = None) -> str:
        merge = (self.params.merge if merge is None else merge).strip()
        if merge.lower() == "auto":
            pairs = vp.parse_merge(vp.DEFAULT_VIDEO_MERGE).items()
            names = self.model.class_names
            return ",".join(f"{a}={b}" for a, b in pairs if a in names and b in names)
        return merge

    def _apply_model_params(self) -> None:
        """Live parameters that live inside the model (NMS and class merge)."""
        if self.model is None:
            return
        self.model.nms_iou = None if self.params.nms >= 1 else self.params.nms
        self.model.set_merge(self._merge_text())

    def _free_model(self) -> None:
        self.model, self.model_key = None, None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001 - only a cleanup
            pass

    # ---------------------------------------------------------------------------------------------- control
    def start(self, config: RunConfig) -> None:
        """Stop the current run and start a new one in the background (loading may take a while)."""
        if not config.model:
            raise ValueError("model is required")
        if not config.input:
            raise ValueError("input is required")
        with self.control:
            self._stop_locked()
            self.config = config
            self.stop_event = threading.Event()
            # Nothing of the previous run stays on screen or in the figures.
            self.stats, self.snapshot, self.last, self.source = vp.Stats(), Snapshot(), None, None
            self.timings = Timings()
            with self.jpeg_cond:
                self.jpeg = None
            self._set_state("loading", f"Loading {Path(config.model).name} / {config.input}")
            self.loop_thread = threading.Thread(target=self._run, args=(config, self.stop_event), daemon=True,
                                                name="engine")
            self.loop_thread.start()

    def stop(self) -> None:
        with self.control:
            self._stop_locked()
            self._set_state("idle", "Stopped")

    def unload(self) -> None:
        """Stop and free the model (GPU memory)."""
        with self.control:
            self._stop_locked()
            self._free_model()
            self._set_state("idle", "Stopped, model unloaded")

    def _stop_locked(self) -> None:
        self.stop_event.set()
        if self.reader is not None:
            self.reader.stop = True
        if self.loop_thread is not None and self.loop_thread is not threading.current_thread():
            self.loop_thread.join(timeout=10)
        # The detector may be in the middle of a frame: wait for it so two runs never share the model.
        if self.detector is not None:
            self.detector.thread.join(timeout=10)
        self.loop_thread, self.detector, self.reader = None, None, None

    def set_params(self, data: dict) -> None:
        with self.view_lock:
            old_panel = self.params.panel
            new = LiveParams(**asdict(self.params))
            new.update(data)
            # Check the merge against the model's classes before touching the model (set_merge is not atomic).
            if self.model is not None:
                mapping = vp.parse_merge(self._merge_text(new.merge))
                if mapping:
                    vp.merge_ids(self.model.class_names, mapping)
            self.params.update(data)
            self._apply_model_params()
            if "paused" in data and not self.params.paused:
                self._resume = True
            self.dirty = True
            if old_panel != self.params.panel:
                self.log(f"Panel: {self.params.panel}")

    def step(self) -> None:
        with self.view_lock:
            if self.live:
                raise ValueError("step only works with files and folders")
            self.params.paused = True
            self.step_request = True

    # --------------------------------------------------------------------------------------------- the run
    def _open(self, config: RunConfig):
        """Model (cached), input and ground plane. Returns the frame iterator for the detector."""
        if self.model is None or self.model_key != config.model_key():
            self._free_model()
            path = Path(config.model)
            if not path.exists():
                raise ValueError(f"model not found: {path}")
            self.log(f"Loading model {path} on {config.device} ({config.precision or 'default precision'})")
            tic = time.perf_counter()
            self.model = vp.PolyModel(path, config.device, config.precision or None,
                                      compile_native=not config.no_compile, cpu_resize=not config.no_cpu_resize)
            self.model_key = config.model_key()
            self.log(f"Model loaded in {time.perf_counter() - tic:.1f} s")
        else:
            self.log(f"Model already loaded: {Path(config.model).name}")
        with self.view_lock:
            try:
                self._apply_model_params()
            except ValueError as error:  # e.g. a custom merge with classes this model does not have
                self.log(f"Class merge '{self.params.merge}' does not fit this model ({error}): using auto", "warning")
                self.params.merge = "auto"
                self._apply_model_params()
        source, frames, live = op.open_input(config.input, config.reader, config.fps or 10.0,
                                             config.camera_size or None)
        self.source, self.live = source, live
        ground = None
        if config.ground:
            ground = GroundPlane.from_json(config.ground, source.width, source.height)
            horizon = ground.horizon_v()
            self.log(f"Ground plane: {ground.source}" + (f"; horizon at v={horizon:.0f} px" if horizon is not None
                                                         else ""))
        self.ground = ground
        vp.PALETTE = vp.GROUND_PALETTE if ground is not None else DEFAULT_PALETTE
        kind = "live" if live else source.kind
        self.log(f"{self.model.runtime} {self.model.precision} on {self.model.device} | {kind} "
                 f"{source.width}x{source.height} @ {source.fps:.2f} fps, {source.total or '?'} frames")
        return frames

    def _start_input(self, frames, stop: threading.Event) -> None:
        self.reader = op.Latest(frames) if self.live else None
        source_iter = self.reader if self.live else stoppable_prefetch(frames, stop)
        self.detector = Detector(self.model, source_iter, self.live, lambda: self.params.threshold, stop,
                                 on_ready=lambda first, warm: self._on_ready(first, warm, stop),
                                 timings=self.timings)

    def _on_ready(self, first_frame: float, warm_up: float, stop: threading.Event) -> None:
        """The detector has its first frame and has warmed the model up: from here on it is really running."""
        if stop.is_set() or self.state != "loading":
            return  # stopped meanwhile, or a loop restart of a run that was already running
        self.log(f"First frame after {first_frame:.1f} s; warm-up (3 inferences) {warm_up:.1f} s")
        self._set_state("running", "Running")

    def _run(self, config: RunConfig, stop: threading.Event) -> None:
        try:
            frames = self._open(config)
            if stop.is_set():
                return
            # "running" once the detector has warmed the model up (_on_ready): the first inferences of a model can
            # take long (CUDA/cuDNN initialisation and kernel selection), and the web shows this message meanwhile.
            self._set_state("loading", "Warming up the model (first inferences)…")
            self._start_input(frames, stop)
            self.started_at = time.time()
            self._loop(config, stop)
        except BaseException as error:  # noqa: BLE001 - SystemExit from the tools included
            if not stop.is_set():
                detail = str(error) or type(error).__name__
                self._set_state("error", f"Error: {detail}", "error")
                self.log(traceback.format_exc(limit=6), "debug")
        finally:
            if self.reader is not None:
                self.reader.stop = True

    def _loop(self, config: RunConfig, stop: threading.Event) -> None:
        source, live = self.source, self.live
        period = 0.0 if config.no_sync or live else 1.0 / source.fps
        due = tick = None
        self._resume = False
        ended = False
        while not stop.is_set():
            with self.view_lock:
                paused, step = self.params.paused, self.step_request
                if self._resume:  # resume: no catch-up, and the pause does not count in the FPS
                    due = tick = None
                    self._resume = False
            now = time.perf_counter()
            if not ended and (step or (not paused and (due is None or now >= due))):
                item = self.detector.get(timeout=0.005)
                if item is Detector.END:
                    if config.loop and not live:
                        self.log("End of input: starting again (loop)")
                        self.detector.thread.join(timeout=5)
                        _, frames, _ = op.open_input(config.input, config.reader, config.fps or 10.0, None)
                        self._start_input(frames, stop)
                        due = tick = None
                        continue
                    ended = True
                    self._set_state("ended", "End of input")
                elif item is not None:
                    frame, detections, seconds = item
                    self.stats.infer_ms.append(seconds * 1000)
                    self.stats.all_infer_ms.append(seconds * 1000)
                    if len(self.stats.all_infer_ms) > 10000:
                        del self.stats.all_infer_ms[:5000]
                    now = time.perf_counter()
                    if tick is not None:
                        self.stats.loop_s.append(now - tick)
                    tick = now
                    due = now if due is None else max(due + period, now - period)
                    with self.view_lock:
                        self.last, self.dirty = (frame, detections), True
                        self.step_request = False
                    self._update_snapshot(frame, detections)
            # Draw a new frame or a view change, only while somebody watches.
            if self.dirty and self.last is not None and time.time() - self.last_view < VIEWER_IDLE_S:
                self._draw()
            if paused or ended:
                time.sleep(0.03)
            elif period and due is not None:
                time.sleep(min(0.03, max(0.001, due - time.perf_counter())))

    def _update_snapshot(self, frame, detections) -> None:
        names = self.model.class_names
        counts = np.bincount(detections.class_id, minlength=len(names)) if len(detections) else None
        infer = float(np.mean(self.stats.infer_ms)) if self.stats.infer_ms else 0.0
        loop = float(np.mean(self.stats.loop_s)) if self.stats.loop_s else 0.0
        self.snapshot = Snapshot(
            frame_index=frame.index,
            frame_name=frame.name,
            detections=len(detections),
            counts={name: int(counts[i]) if counts is not None else 0 for i, name in enumerate(names)
                    if name not in self.model.merge},
            infer_ms=self.stats.infer_ms[-1] if self.stats.infer_ms else 0.0,
            mean_infer_ms=infer,
            model_fps=1000 / infer if infer else 0.0,
            total_fps=1 / loop if loop else 0.0,
            shown=self.snapshot.shown + 1,
            dropped=self.reader.dropped if self.reader is not None else 0,
        )

    def _draw(self) -> None:
        with self.view_lock:
            frame, detections = self.last
            params = LiveParams(**asdict(self.params))
            self.dirty = False
        source = self.source
        scale = params.font_scale or max(0.5, min(1.2, source.height / 1080 * 0.85))
        ground = self.ground
        show_ground = params.show_ground and ground is not None
        show_axes = params.show_axes and ground is not None
        show_vectors = params.show_vectors and ground is not None
        # Same order as video_poly: floor (grid, horizon, marks), coordinate system, detections, then position
        # vectors. Bold detections whenever something of the ground is drawn, so they stand out from it.
        timings = self.timings
        tic = time.perf_counter()

        def lap(key: str) -> None:  # time since the previous lap goes to this stage
            nonlocal tic
            now = time.perf_counter()
            timings.add(key, now - tic)
            tic = now

        image = ground.draw_floor(frame.image, scale, axes=False) if show_ground else frame.image
        if show_axes:
            if image is frame.image:
                image = image.copy()  # draw_axes draws in place
            ground.draw_axes(image, scale)
        lap("floor")
        annotated = vp.draw_detections(image, detections, bold=show_ground or show_axes or show_vectors)
        lap("detections")
        if show_vectors:
            annotated = ground.draw_vectors(annotated, detections, scale, vp.class_colours(detections))
        lap("vectors")
        if params.panel == "none":
            canvas = annotated
        else:
            lines = vp.panel_lines(self.model, source, frame, detections, self.stats, params.threshold)
            if ground is not None:
                lines.append(("Ground", "on" if params.show_ground else "off", None))
                lines.append(("Axes", "on" if params.show_axes else "off", None))
                lines.append(("Vectors", "on" if params.show_vectors else "off", None))
            canvas = vp.compose(annotated, lines, params.panel, params.panel_size or None, scale)
        lap("panel")
        if params.max_width and canvas.shape[1] > params.max_width:
            s = params.max_width / canvas.shape[1]
            canvas = cv2.resize(canvas, (params.max_width, max(1, round(canvas.shape[0] * s))),
                                interpolation=cv2.INTER_AREA)
        if params.paused or self.state == "ended":
            canvas = canvas.copy()  # label_corner draws in place
            op.label_corner(canvas, "END OF INPUT" if self.state == "ended" else "PAUSED")
        lap("resize")
        ok, buffer = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, params.jpeg_quality])
        lap("encode")
        if ok:
            with self.jpeg_cond:
                self.jpeg, self.jpeg_seq = buffer.tobytes(), self.jpeg_seq + 1
                self.jpeg_cond.notify_all()

    # ------------------------------------------------------------------------------------------------ stream
    def touch_viewer(self) -> None:
        """A viewer is watching: frames are drawn again (and the current one re-drawn) if they had stopped."""
        if time.time() - self.last_view >= VIEWER_IDLE_S:
            self.dirty = True
        self.last_view = time.time()

    def wait_jpeg(self, after: int, timeout: float = 1.0) -> tuple[bytes | None, int]:
        self.touch_viewer()
        with self.jpeg_cond:
            if self.jpeg_seq <= after:
                self.jpeg_cond.wait(timeout)
            return self.jpeg, self.jpeg_seq

    # ------------------------------------------------------------------------------------------------ status
    def status(self) -> dict:
        model = self.model
        source = self.source
        return {
            "state": self.state,
            "message": self.message,
            "config": asdict(self.config),
            "params": asdict(self.params),
            "live": self.live,
            "has_ground": self.ground is not None,
            "panel_modes": PANEL_MODES,
            "model": None if model is None else {
                "path": str(model.path),
                "name": model.path.name,
                "runtime": model.runtime,
                "precision": model.precision,
                "device": model.device,
                "classes": model.class_names,
                "merge": model.merge,
                "input_size": list(model.input_size),
            },
            "source": None if source is None else {
                "kind": "live" if self.live else source.kind,
                "width": source.width,
                "height": source.height,
                "fps": source.fps,
                "total": source.total,
                "reader": source.reader,
            },
            "stats": asdict(self.snapshot),
            # Per-stage moving averages (ms) for the web's timing bar; frame_ms = time between shown frames.
            "timings": {
                "stages": self.timings.means(),
                "frame_ms": float(np.mean(self.stats.loop_s)) * 1000 if self.stats.loop_s else 0.0,
                "drawing": time.time() - self.last_view < VIEWER_IDLE_S,
            },
            "viewers": self.viewers,
            "started_at": self.started_at,
            "jpeg_seq": self.jpeg_seq,
        }
