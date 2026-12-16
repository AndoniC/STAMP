"""Ground-plane homography: metric grid, axes and per-object position vectors drawn on the image.

The ground plane is the world plane ``Z = 0``, in **centimetres**. A JSON file gives the homography in one of
three ways (lengths in centimetres unless ``"units"`` says otherwise: ``"cm"``, ``"m"`` or ``"mm"``):

1. **Camera** — intrinsics, height and three rotations (the origin is the ground point below the camera)::

       {"K": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]], "d": [k1, k2, p1, p2, ...], "img_size": [w, h],
        "height": 508, "angles": {"tilt": -15.0, "roll": 0.0, "yaw": 0.0}}

   World axes with all angles at 0: X to the right of the camera, Y forward (horizontal), Z up.

   - ``tilt`` (or ``pitch``): rotation about X, degrees. **Negative looks down.**
   - ``yaw`` (or ``pan``): degrees. Positive turns the camera towards +X (to the right).
   - ``roll``: about the optical axis, degrees. Positive turns the camera clockwise as seen from behind it.

   ``"R"`` (3x3, world to camera) and ``"t"`` (3) can replace ``height`` and ``angles``. ``"ground_z"`` then
   places the ground at ``Z = ground_z`` instead of ``Z = 0``.
2. **Point correspondences** — 4 or more image points and their ground coordinates::

       {"points": {"image": [[u, v], ...], "ground": [[x, y], ...]}}

3. **Homography** — a 3x3 matrix from ground to image (``"direction": "image_to_ground"`` for the inverse)::

       {"homography": [[...], [...], [...]]}

Optional keys, valid in every mode:

- ``"img_size"`` (``[w, h]``): the image size of the calibration. A video of another size is scaled.
- ``"origin"`` or ``"displacement"`` (``[x, y]`` or ``{"x": .., "y": ..}``): the ground point used as (0, 0),
  in the coordinates of the calibration (for the camera form: ``{"x": 0, "y": 1000}`` puts the origin 10 m
  in front of the point below the camera, which is usually outside the image).
- ``"grid"``: ``{"step": 50, "major": 100, "max_distance": 5000, "ticks": 500}``, in the file's units. ``ticks``
  is the spacing of the distance labels along the axes (0 turns them off); it can also be given at the top level,
  as one value for both axes (``"ticks": 500``) or one per axis (``{"x": 500, "y": 1000}`` or ``[500, 1000]``).
- ``"axes"``: length of the drawn axes (default 100 cm).
- ``"labels"``: texts drawn on the image, ``{"vanishing_point": "vanishing point", "horizon": "horizon"}``.

Drawing: minor grid lines (every ``step``) are dashed and faint, major ones (every ``major``) solid; the lines
``x = 0`` (Y axis, green) and ``y = 0`` (X axis, red) are wider. The horizon is a white line and each vanishing
point of the grid that falls inside the image is marked and labelled.

Lens distortion (``"d"``) is applied only to the detections (their points are undistorted before being projected
to the ground). The grid and the vectors are drawn with the pinhole model.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# Centimetres per unit.
UNITS = {"cm": 1.0, "m": 100.0, "mm": 0.1}

# BGR colours.
X_AXIS = (0, 0, 255)
Y_AXIS = (0, 200, 0)
# Grid lines of constant y (parallel to the X axis) and of constant x (parallel to the Y axis).
GRID_X = (120, 120, 255)
GRID_Y = (120, 255, 120)
# Object vectors parallel to X (magenta) and Y (cyan): distinct from the red/green grid.
VEC_X = (255, 0, 255)
VEC_Y = (255, 255, 0)
# Origin -> object centre.
VEC_O = (0, 230, 255)
# Horizon and vanishing points.
HORIZON = (255, 255, 255)
# Default texts (overridden by "labels" in the JSON).
LABELS = {"vanishing_point": "vanishing point", "horizon": "horizon"}


def _dashed_line(images, p, q, colours, thickness: int, dash: float = 16.0, gap: float = 14.0) -> None:
    """Dashed line p-q drawn with the same pattern on several images (one colour each)."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    length = float(np.hypot(*(q - p)))
    if length < 1:
        return
    u = (q - p) / length
    s = 0.0
    while s < length:
        a = p + u * s
        b = p + u * min(s + dash, length)
        pa, pb = (int(round(a[0])), int(round(a[1]))), (int(round(b[0])), int(round(b[1])))
        for image, colour in zip(images, colours):
            cv2.line(image, pa, pb, colour, thickness, cv2.LINE_AA)
        s += dash + gap


def _outlined_text(image, text: str, org, colour, scale: float) -> None:
    """Text with a dark outline, ``org`` = bottom-left corner."""
    font, thickness = cv2.FONT_HERSHEY_SIMPLEX, max(1, round(scale * 2))
    cv2.putText(image, text, org, font, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(image, text, org, font, scale, colour, thickness, cv2.LINE_AA)


def _ticks(value, default: float) -> tuple[float, float]:
    """Mark spacing: one number for both axes, ``[x, y]`` or ``{"x": .., "y": ..}`` (a missing axis: default)."""

    def number(v) -> float:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(
                f"'ticks' must be a number, [x, y] or {{\"x\": .., \"y\": ..}} with numbers (0 = no marks); got {value!r}"
            )
        return float(v)

    if isinstance(value, dict):
        unknown = set(value) - {"x", "y"}
        if unknown:
            raise ValueError(f"'ticks' only takes the keys 'x' and 'y'; got {sorted(unknown)}")
        return number(value.get("x", default)), number(value.get("y", default))
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError(f"'ticks' as a list needs 2 values [x, y]; got {value!r}")
        return number(value[0]), number(value[1])
    v = number(value)
    return v, v


def _xy(value) -> tuple[float, float]:
    """``[x, y]`` or ``{"x": .., "y": ..}``."""
    if isinstance(value, dict):
        return float(value.get("x", 0.0)), float(value.get("y", 0.0))
    x, y = value
    return float(x), float(y)


def _angle(angles: dict, cfg: dict, *names: str) -> float:
    """First of ``names`` (synonyms) found in ``angles``, then at the top level of ``cfg``; 0 if none."""
    for source in (angles, cfg):
        for name in names:
            if source.get(name) is not None:
                return float(source[name])
    return 0.0


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)


def camera_homography(K: np.ndarray, height: float, tilt: float, yaw: float = 0.0, roll: float = 0.0) -> np.ndarray:
    """Ground (cm, Z=0) to image homography of a camera ``height`` cm above the origin; angles in degrees."""
    # Camera axes in world coordinates for a level camera looking along +Y: x = +X, y = -Z (down), z = +Y.
    level = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)  # columns: camera x, y, z in the world
    # Camera-to-world rotation: roll about the optical axis, tilt about X (negative = down), pan about Z.
    r_wc = _rot_z(-math.radians(yaw)) @ _rot_x(math.radians(tilt)) @ level @ _rot_z(math.radians(roll))
    # World-to-camera rotation and translation (camera centre at (0, 0, height)).
    r = r_wc.T
    t = -r @ np.array([0.0, 0.0, height])
    return K @ np.column_stack([r[:, 0], r[:, 1], t])


def extrinsic_homography(K: np.ndarray, R: np.ndarray, t: np.ndarray, ground_z: float = 0.0) -> np.ndarray:
    """Ground plane ``Z = ground_z`` to image homography from a world-to-camera ``R``, ``t``."""
    return K @ np.column_stack([R[:, 0], R[:, 1], R[:, 2] * ground_z + t])


def _matrix3(value) -> np.ndarray:
    m = np.asarray(value, float)
    return m.reshape(3, 3)


def _clip_segment(p: np.ndarray, q: np.ndarray, width: int, height: int):
    """Liang-Barsky clip of the segment p-q to the image; None if it is outside."""
    d = q - p
    t0, t1 = 0.0, 1.0
    for num, den in ((p[0], -d[0]), (width - 1 - p[0], d[0]), (p[1], -d[1]), (height - 1 - p[1], d[1])):
        if abs(den) < 1e-12:
            if num < 0:
                return None
            continue
        t = num / den
        if den < 0:
            t0 = max(t0, t)
        else:
            t1 = min(t1, t)
        if t0 > t1:
            return None
    return p + t0 * d, p + t1 * d


def draw_aligned_text(
    image: np.ndarray, text: str, p: np.ndarray, q: np.ndarray, colour, scale: float, force: bool = False
) -> None:
    """Write ``text`` centred on segment p-q, rotated to follow it and shifted slightly to one side."""
    font, thickness = cv2.FONT_HERSHEY_SIMPLEX, max(1, round(scale * 2))
    (tw, th), base = cv2.getTextSize(text, font, scale, thickness)
    if not force and math.hypot(*(q - p)) < tw * 0.6:  # too short to label legibly
        return
    pad = thickness + 2
    w, h = tw + 2 * pad, th + base + 2 * pad
    # Text with a dark outline on a small patch, then rotated.
    patch = np.zeros((h, w, 3), np.uint8)
    mask = np.zeros((h, w), np.uint8)
    org = (pad, pad + th)
    cv2.putText(mask, text, org, font, scale, 255, thickness + 3, cv2.LINE_AA)
    cv2.putText(patch, text, org, font, scale, colour, thickness, cv2.LINE_AA)
    angle = math.degrees(math.atan2(q[1] - p[1], q[0] - p[0]))
    if angle > 90:
        angle -= 180
    elif angle <= -90:
        angle += 180
    size = int(math.ceil(math.hypot(w, h)))
    m = cv2.getRotationMatrix2D((w / 2, h / 2), -angle, 1.0)
    m[:, 2] += (size - w) / 2, (size - h) / 2
    patch = cv2.warpAffine(patch, m, (size, size))
    mask = cv2.warpAffine(mask, m, (size, size))
    # Centre: segment midpoint, shifted perpendicular to it (above the line in the text frame).
    rad = math.radians(angle)
    normal = np.array([math.sin(rad), -math.cos(rad)])
    centre = (p + q) / 2 + normal * (th / 2 + base + thickness + 2)
    x0, y0 = int(round(centre[0] - size / 2)), int(round(centre[1] - size / 2))
    # Paste, clipped to the image.
    ih, iw = image.shape[:2]
    ax0, ay0, ax1, ay1 = max(x0, 0), max(y0, 0), min(x0 + size, iw), min(y0 + size, ih)
    if ax0 >= ax1 or ay0 >= ay1:
        return
    sub = (slice(ay0 - y0, ay1 - y0), slice(ax0 - x0, ax1 - x0))
    alpha = mask[sub].astype(np.float32)[..., None] / 255.0
    roi = image[ay0:ay1, ax0:ax1]
    roi[:] = (roi * (1 - alpha) + patch[sub] * alpha).astype(np.uint8)


@dataclass
class GroundPlane:
    """Ground (cm) <-> image (px) homography and the drawing of the grid, axes and object vectors."""

    H: np.ndarray  # ground (cm) -> image (px)
    width: int
    height: int
    K: np.ndarray | None = None
    dist: np.ndarray | None = None
    step: float = 50.0
    major: float = 100.0
    max_distance: float = 5000.0
    axes: float = 100.0
    ticks: float | tuple[float, float] = 500.0  # spacing of the distance marks on X and Y
    source: str = ""
    labels: dict | None = None

    def __post_init__(self) -> None:
        self.H = np.asarray(self.H, float)
        self.H_inv = np.linalg.inv(self.H)
        self.labels = {**LABELS, **(self.labels or {})}
        self._layer = None
        self._box = None
        self.ticks = _ticks(self.ticks, 500.0)

    # ------------------------------------------------------------------------------------------------ loading
    @classmethod
    def from_json(cls, path: str | Path, width: int, height: int) -> GroundPlane:
        cfg = json.loads(Path(path).read_text(encoding="utf-8"))
        unit = UNITS[cfg.get("units", "cm")]
        size = cfg.get("img_size") or cfg.get("image_size")
        K = _matrix3(cfg["K"]) if "K" in cfg else None
        dist = np.asarray(cfg["d"], float) if "d" in cfg and np.any(np.asarray(cfg["d"], float)) else None
        if "points" in cfg:
            image = np.asarray(cfg["points"]["image"], float)
            ground = np.asarray(cfg["points"]["ground"], float) * unit
            if len(image) < 4 or len(image) != len(ground):
                raise ValueError("'points' needs at least 4 image points and as many ground points")
            if dist is not None:
                image = cv2.undistortPoints(image.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)
            H, _ = cv2.findHomography(ground, image, 0)
            if H is None:
                raise ValueError("could not fit a homography to the points (are 3 of them collinear?)")
            # Sign: the ground points are in front of the camera, so their w must be positive.
            if np.mean(H[2] @ np.column_stack([ground, np.ones(len(ground))]).T) < 0:
                H = -H
            proj = cv2.perspectiveTransform(ground.reshape(-1, 1, 2), H).reshape(-1, 2)
            rms = float(np.sqrt(np.mean(np.sum((proj - image) ** 2, axis=1))))
            source = f"{len(image)} points, RMS {rms:.2f} px"
        elif "homography" in cfg:
            H = _matrix3(cfg["homography"])
            if cfg.get("direction", "ground_to_image") == "image_to_ground":
                H = np.linalg.inv(H)
            H = H @ np.diag([1 / unit, 1 / unit, 1])
            # Sign: the bottom centre of the image is on the ground, in front of the camera.
            w0, h0 = size or (width, height)
            if (np.linalg.inv(H) @ [w0 / 2, h0 - 1, 1])[2] < 0:
                H = -H
            source = "homography"
        elif K is not None and "R" in cfg:
            R, t = _matrix3(cfg["R"]), np.asarray(cfg["t"], float).reshape(3) * unit
            H = extrinsic_homography(K, R, t, float(cfg.get("ground_z", 0.0)) * unit)
            source = "K + R|t"
        elif K is not None and "height" in cfg:
            angles = cfg.get("angles") or {}
            tilt = _angle(angles, cfg, "tilt", "pitch")
            yaw = _angle(angles, cfg, "yaw", "pan")
            roll = _angle(angles, cfg, "roll")
            H = camera_homography(K, float(cfg["height"]) * unit, tilt, yaw, roll)
            source = f"camera h={float(cfg['height']) * unit:.0f} cm tilt={tilt:g} yaw={yaw:g} roll={roll:g}"
        else:
            raise ValueError("ground JSON needs 'points', 'homography', or 'K' with 'height'/'angles' or 'R'/'t'")
        # Move the origin ("origin" and "displacement" are synonyms).
        shift = cfg.get("origin", cfg.get("displacement"))
        if shift is not None:
            ox, oy = (c * unit for c in _xy(shift))
            H = H @ np.array([[1, 0, ox], [0, 1, oy], [0, 0, 1]], float)
            source += f", origin at ({ox:g}, {oy:g}) cm"
        # Scale to the video size if the calibration was made at another resolution.
        if size and (int(size[0]), int(size[1])) != (width, height):
            s = np.diag([width / size[0], height / size[1], 1.0])
            H = s @ H
            if K is not None:
                K = s @ K
            source += f", scaled from {size[0]}x{size[1]}"
        grid = cfg.get("grid", {})
        return cls(
            H=H,
            width=width,
            height=height,
            K=K,
            dist=dist,
            step=float(grid.get("step", 50.0 / unit)) * unit,
            major=float(grid.get("major", 100.0 / unit)) * unit,
            max_distance=float(grid.get("max_distance", 5000.0 / unit)) * unit,
            axes=float(cfg.get("axes", 100.0 / unit)) * unit,
            ticks=tuple(c * unit for c in _ticks(cfg.get("ticks", grid.get("ticks", 500.0 / unit)), 500.0 / unit)),
            source=source,
            labels=cfg.get("labels"),
        )

    # -------------------------------------------------------------------------------------------- projections
    def to_ground(self, points: np.ndarray, undistort: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Image px (N,2) -> ground cm (N,2) and a mask of the points below the horizon."""
        pts = np.asarray(points, float).reshape(-1, 2)
        if undistort and self.dist is not None and self.K is not None and len(pts):
            pts = cv2.undistortPoints(pts.reshape(-1, 1, 2), self.K, self.dist, P=self.K).reshape(-1, 2)
        g = self.H_inv @ np.column_stack([pts, np.ones(len(pts))]).T
        valid = g[2] > 1e-12
        with np.errstate(divide="ignore", invalid="ignore"):
            out = (g[:2] / g[2]).T
        return out, valid

    def to_image(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Ground cm (N,2) -> image px (N,2) and a mask of the points in front of the camera."""
        pts = np.asarray(points, float).reshape(-1, 2)
        p = self.H @ np.column_stack([pts, np.ones(len(pts))]).T
        valid = p[2] > 1e-12
        with np.errstate(divide="ignore", invalid="ignore"):
            out = (p[:2] / p[2]).T
        return out, valid

    def horizon_v(self) -> float | None:
        """Image row of the horizon at the image centre column, if it is a finite line."""
        # The horizon is the image line l with l ~ H^-T [0, 0, 1].
        line = self.H_inv.T @ np.array([0.0, 0.0, 1.0])
        if abs(line[1]) < 1e-12:
            return None
        return float(-(line[0] * self.width / 2 + line[2]) / line[1])

    def segment(self, a, b) -> tuple[np.ndarray, np.ndarray] | None:
        """Image segment of the ground segment a-b (cm), cut where it passes behind the camera and to the image."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        wa = self.H[2] @ [a[0], a[1], 1.0]
        wb = self.H[2] @ [b[0], b[1], 1.0]
        eps = 1e-6 * max(abs(wa), abs(wb), 1e-12)
        if wa <= eps and wb <= eps:
            return None
        if wa <= eps or wb <= eps:  # move the end behind the camera to just in front of it
            s = (eps - wa) / (wb - wa)
            cut = a + s * (b - a)
            a, b = (cut, b) if wa <= eps else (a, cut)
        (p, q), _ = self.to_image(np.array([a, b]))
        return _clip_segment(p, q, self.width, self.height)

    # ------------------------------------------------------------------------------------------------- grid
    def _visible_range(self) -> tuple[float, float, float, float] | None:
        """Ground bounding box (cm) of the image area below the horizon, up to ``max_distance``."""
        us, vs = np.meshgrid(np.linspace(0, self.width - 1, 97), np.linspace(0, self.height - 1, 55))
        g, valid = self.to_ground(np.column_stack([us.ravel(), vs.ravel()]), undistort=False)
        g = g[valid]
        g = g[np.hypot(g[:, 0], g[:, 1]) <= self.max_distance] if len(g) else g
        if len(g) == 0:
            return None
        return g[:, 0].min(), g[:, 0].max(), g[:, 1].min(), g[:, 1].max()

    def _ray(self, point, direction) -> tuple[np.ndarray, np.ndarray] | None:
        """Image of the infinite ground line point + t*direction: a ray that ends at its vanishing point."""
        a = self.H @ [point[0], point[1], 1.0]
        b = self.H @ [direction[0], direction[1], 0.0]
        if abs(b[2]) < 1e-12 * np.abs(b).max():  # line parallel to the image plane: no vanishing point
            if a[2] <= 0:
                return None
            p = a[:2] / a[2]
            d = b[:2] / (np.linalg.norm(b[:2]) or 1)
            reach = 2 * (self.width + self.height) + np.abs(p).max()
            return _clip_segment(p - d * reach, p + d * reach, self.width, self.height)
        if b[2] < 0:
            b = -b
        v = b[:2] / b[2]  # vanishing point
        t0 = -a[2] / b[2]  # where the line crosses the plane through the camera centre
        p1 = (a[:2] + (t0 + 1.0) * b[:2]) / b[2]  # a visible point (w = b_w > 0)
        d = p1 - v
        n = np.linalg.norm(d)
        if n < 1e-12:
            return None
        reach = np.hypot(self.width, self.height) + np.linalg.norm(v)
        return _clip_segment(v, v + d / n * reach * 2, self.width, self.height)

    def _build_layer(self) -> None:
        """Pre-draw the grid once: colours and per-pixel opacity (minor < major < axes, later levels on top)."""
        w, h = self.width, self.height
        # Level: (opacity, line width, dashed).
        levels = {"minor": (0.65, 2, True), "major": (0.85, 3, False), "axis": (1.0, 6, False)}
        canvas = {name: np.zeros((h, w, 3), np.uint8) for name in levels}
        masks = {name: np.zeros((h, w), np.uint8) for name in levels}
        box = self._box = self._visible_range()
        if box is not None:
            x0, x1, y0, y1 = box
            mid = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
            ratio = max(1, round(self.major / self.step))
            # Lines of constant x (parallel to Y) and of constant y (parallel to X).
            for axis, lo, hi, direction, colour, axis_colour in (
                (0, x0, x1, (0.0, 1.0), GRID_Y, Y_AXIS),
                (1, y0, y1, (1.0, 0.0), GRID_X, X_AXIS),
            ):
                k0, k1 = math.floor(lo / self.step), math.ceil(hi / self.step)
                for k in range(k0, k1 + 1)[:4000]:
                    value = k * self.step
                    level = "axis" if k == 0 else "major" if k % ratio == 0 else "minor"
                    point = mid.copy()
                    point[axis] = value
                    # Far away the lines get too close and merge into a solid band: skip minor lines closer
                    # than 14 px to the next one and major lines closer than 10 px to the next major one.
                    if level != "axis":
                        nxt = point.copy()
                        nxt[axis] += self.step if level == "minor" else self.step * ratio
                        (pa, pb), ok = self.to_image(np.array([point, nxt]))
                        if ok.all() and np.hypot(*(pa - pb)) < (14 if level == "minor" else 10):
                            continue
                    seg = self._ray(point, direction)
                    if seg is None:
                        continue
                    _, width_px, dashed = levels[level]
                    line_colour = axis_colour if level == "axis" else colour
                    if dashed:
                        _dashed_line([canvas[level], masks[level]], seg[0], seg[1], [line_colour, 255], width_px)
                    else:
                        p, q = (tuple(int(round(c)) for c in s) for s in seg)
                        cv2.line(canvas[level], p, q, line_colour, width_px, cv2.LINE_AA)
                        cv2.line(masks[level], p, q, 255, width_px, cv2.LINE_AA)
        # Compose the levels: each one over the previous ones.
        colour = np.zeros((h, w, 3), np.uint8)
        alpha = np.zeros((h, w), np.float32)
        for name, (opacity, _, _) in levels.items():
            a = masks[name].astype(np.float32) * (opacity / 255)
            on = masks[name] > 0
            colour[on] = canvas[name][on]
            alpha = np.where(on, np.maximum(a, alpha), alpha)
        # Colour layer and the two per-pixel weights for cv2.blendLinear (~8 ms per 4 MP frame).
        self._layer = (colour, 1.0 - alpha, alpha)

    def draw_grid(self, image: np.ndarray) -> np.ndarray:
        """Grid of ground lines every ``step`` cm (stronger every ``major`` cm), blended onto a copy of image."""
        if image.shape[1] != self.width or image.shape[0] != self.height:
            raise ValueError(f"image {image.shape[1]}x{image.shape[0]} != ground plane {self.width}x{self.height}")
        if self._layer is None:
            self._build_layer()
        colour, keep, alpha = self._layer
        return cv2.blendLinear(image, colour, keep, alpha)

    def draw_floor(self, image: np.ndarray, scale: float, axes: bool = True) -> np.ndarray:
        """Everything that belongs to the ground, on a copy of image: grid, horizon, vanishing points, distance
        marks and, with ``axes``, the coordinate system on top (:meth:`draw_axes`).

        Draw it first, then the detections, then :meth:`draw_vectors` on top.
        """
        out = self.draw_grid(image)
        self.draw_horizon(out, scale * 0.8)
        self.draw_ticks(out, scale)
        if axes:
            self.draw_axes(out, scale)
        return out

    # ------------------------------------------------------------------------------ horizon, vanishing points
    def vanishing_points(self) -> list[tuple[str, np.ndarray]]:
        """Image vanishing points of the X and Y ground directions that fall inside the image."""
        points = []
        for name, direction in (("X", (1.0, 0.0)), ("Y", (0.0, 1.0))):
            b = self.H @ [direction[0], direction[1], 0.0]
            if abs(b[2]) < 1e-9 * np.abs(b).max():
                continue
            v = b[:2] / b[2]
            if 0 <= v[0] < self.width and 0 <= v[1] < self.height:
                points.append((name, v))
        return points

    def draw_horizon(self, image: np.ndarray, scale: float) -> None:
        """Horizon line and the vanishing points inside the image, with their labels."""
        line = self.H_inv.T @ np.array([0.0, 0.0, 1.0])  # image line a*u + b*v + c = 0
        a, b, c = line
        if abs(b) > 1e-12 or abs(a) > 1e-12:
            if abs(b) >= abs(a):  # mostly horizontal: from the left to the right border
                p = np.array([0.0, -c / b])
                q = np.array([self.width - 1.0, -(a * (self.width - 1) + c) / b])
            else:
                p = np.array([-c / a, 0.0])
                q = np.array([-(b * (self.height - 1) + c) / a, self.height - 1.0])
            seg = _clip_segment(p, q, self.width, self.height)
            if seg is not None:
                p, q = seg
                pi, qi = tuple(int(round(x)) for x in p), tuple(int(round(x)) for x in q)
                cv2.line(image, pi, qi, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.line(image, pi, qi, HORIZON, 2, cv2.LINE_AA)
                # Label near the right end, just below the line.
                text = self.labels["horizon"]
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, round(scale * 2)))
                u = max(0.0, q[0] - tw - 10)
                v = -(a * u + c) / b if abs(b) > 1e-12 else q[1]
                _outlined_text(image, text, (int(u), int(v + th + 10)), HORIZON, scale)
        points = self.vanishing_points()
        for name, v in points:
            centre = (int(round(v[0])), int(round(v[1])))
            cv2.circle(image, centre, 9, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.circle(image, centre, 9, HORIZON, 2, cv2.LINE_AA)
            cv2.circle(image, centre, 3, HORIZON, -1, cv2.LINE_AA)
            text = self.labels["vanishing_point"] + (f" {name}" if len(points) > 1 else "")
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, round(scale * 2)))
            u = min(max(centre[0] + 16, 0), self.width - tw - 1)
            _outlined_text(image, text, (u, max(centre[1] - 14, th + 2)), HORIZON, scale)

    # -------------------------------------------------------------------------------------------- vectors
    def _vector(self, image, a, b, colour, thickness, scale, label=None, arrow=False, force=False) -> None:
        seg = self.segment(a, b)
        if seg is None:
            return
        p, q = seg
        pi, qi = tuple(int(round(c)) for c in p), tuple(int(round(c)) for c in q)
        # Arrow head only if the real end point is visible (not cut by the image border).
        (end,), ok = self.to_image(np.array([b]))
        # Dark outline under the line so it stands out from the grid.
        for col, extra in (((0, 0, 0), 3), (colour, 0)):
            if arrow and ok[0] and np.hypot(*(end - q)) < 1.5:
                length = max(np.hypot(*(q - p)), 1)
                cv2.arrowedLine(image, pi, qi, col, thickness + extra, cv2.LINE_AA, tipLength=min(0.3, 25 / length))
            else:
                cv2.line(image, pi, qi, col, thickness + extra, cv2.LINE_AA)
        if label:
            draw_aligned_text(image, label, p, q, colour, scale, force)

    def draw_axes(self, image: np.ndarray, scale: float) -> None:
        """Coordinate system, in place: X (red) and Y (green) arrows from the origin, ``axes`` cm long, and their
        "x 100 cm" / "y 100 cm" labels. The distance marks are part of :meth:`draw_floor`."""
        n = self.axes
        self._vector(image, (0, 0), (n, 0), X_AXIS, 4, scale, arrow=True)
        self._vector(image, (0, 0), (0, n), Y_AXIS, 4, scale, arrow=True)
        # Horizontal labels next to the arrow tips (the Y arrow is usually too short for aligned text).
        tips, ok = self.to_image(np.array([[n, 0.0], [0.0, n]]))
        for tip, vis, text, colour, (du, dv) in zip(
            tips, ok, (f"x {n:.0f} cm", f"y {n:.0f} cm"), (X_AXIS, Y_AXIS), ((12, 30), (14, 4))
        ):
            if vis and 0 <= tip[0] < self.width and 0 <= tip[1] < self.height:
                _outlined_text(image, text, (int(tip[0] + du), int(tip[1] + dv)), colour, scale)

    @staticmethod
    def _tick_text(value: float, step: float) -> str:
        return f"{value / 100:g} m" if step % 100 == 0 else f"{value:g} cm"

    def _tick_marks(self, scale: float):
        """Distance marks pre-drawn once per text scale: (rows, cols, colour patch, mask) or None."""
        key = (scale, self.ticks)
        if getattr(self, "_marks_key", None) == key:
            return self._marks
        if self._box is None:
            self._box = self._visible_range()
        marks = []
        if self._box is not None:
            x0, x1, y0, y1 = self._box
            font, thickness = cv2.FONT_HERSHEY_SIMPLEX, max(1, round(scale * 2))
            for axis, lo, hi, colour in ((0, x0, x1, X_AXIS), (1, y0, y1, Y_AXIS)):
                step = self.ticks[axis]
                if step <= 0:
                    continue
                ks = np.arange(math.ceil(lo / step), math.floor(hi / step) + 1)
                ks = ks[ks != 0]
                # Near to far, so the close labels win when they crowd towards the horizon; a tiny step keeps
                # only the 20000 marks closest to the origin.
                ks = ks[np.argsort(np.abs(ks), kind="stable")][:20000]
                points = np.zeros((len(ks), 2))
                points[:, axis] = ks * step
                image_pts, ok = self.to_image(points)
                inside = ok & (image_pts[:, 0] >= 0) & (image_pts[:, 0] < self.width)
                inside &= (image_pts[:, 1] >= 0) & (image_pts[:, 1] < self.height)
                last = None
                for k, c in zip(ks[inside], image_pts[inside]):
                    text = self._tick_text(k * step, step)
                    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
                    # Skip a label that would overlap the previous one.
                    if last is not None and (
                        abs(c[0] - last[0]) < tw + 12 if axis == 0 else abs(c[1] - last[1]) < th + 8
                    ):
                        continue
                    last = c
                    centre = (int(round(c[0])), int(round(c[1])))
                    if axis == 0:  # below the X axis, centred on the mark
                        org = (int(c[0] - tw / 2), int(c[1] + th + 12))
                    else:  # right of the Y axis
                        org = (int(c[0] + 12), int(c[1] + th / 2))
                    marks.append((centre, text, org, colour))
        # Draw them once on a layer cropped to their bounding box; each frame only copies it (cv2.copyTo).
        layer = None
        if marks:
            canvas = np.zeros((self.height, self.width, 3), np.uint8)
            mask = np.zeros((self.height, self.width), np.uint8)  # also covers the black outlines
            font, thickness = cv2.FONT_HERSHEY_SIMPLEX, max(1, round(scale * 2))
            for centre, text, org, colour in marks:
                cv2.circle(canvas, centre, 6, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(canvas, centre, 4, colour, -1, cv2.LINE_AA)
                _outlined_text(canvas, text, org, colour, scale)
                cv2.circle(mask, centre, 6, 1, -1)
                cv2.putText(mask, text, org, font, scale, 1, thickness + 3)
            rows, cols = np.nonzero(mask.any(axis=1))[0], np.nonzero(mask.any(axis=0))[0]
            if len(rows):
                r = slice(rows[0], rows[-1] + 1)
                c = slice(cols[0], cols[-1] + 1)
                layer = (r, c, canvas[r, c].copy(), mask[r, c].copy())
        self._marks_key, self._marks = key, layer
        return layer

    def draw_ticks(self, image: np.ndarray, scale: float) -> None:
        """Distance from the origin every ``ticks`` cm, written along the X axis (below it) and the Y axis."""
        layer = self._tick_marks(scale)
        if layer is not None:
            r, c, patch, mask = layer
            image[r, c] = cv2.copyTo(patch, mask, image[r, c])

    def object_points(self, detections) -> tuple[np.ndarray, np.ndarray]:
        """Ground position (cm) of each detection: centre of its footprint polygon, or of the box bottom edge."""
        if "polygon" in detections.data:
            corners = np.asarray(detections.data["polygon"], float)
        else:  # box-only detector: bottom centre of the box
            xyxy = np.asarray(detections.xyxy, float)
            corners = np.stack([(xyxy[:, 0] + xyxy[:, 2]) / 2, xyxy[:, 3]], axis=1)[:, None, :]
        if len(corners) == 0:
            return np.zeros((0, 2)), np.zeros(0, bool)
        g, valid = self.to_ground(corners.reshape(-1, 2))
        k = corners.shape[1]
        return g.reshape(-1, k, 2).mean(axis=1), valid.reshape(-1, k).all(axis=1)

    def draw_vectors(self, image: np.ndarray, detections, scale: float, colours=None) -> np.ndarray:
        """Three vectors per object: origin -> centre, (0, cy) -> centre and (cx, 0) -> centre (the floor is drawn
        by :meth:`draw_floor`)."""
        out = image.copy()
        centres, valid = self.object_points(detections)
        small = scale * 0.8
        for i, ((cx, cy), ok) in enumerate(zip(centres, valid)):
            if not ok or not np.isfinite([cx, cy]).all():
                continue
            colour = colours[i] if colours is not None else VEC_O
            self._vector(out, (0, cy), (cx, cy), VEC_X, 3, small, f"{abs(cx):.0f} cm")
            self._vector(out, (cx, 0), (cx, cy), VEC_Y, 3, small, f"{abs(cy):.0f} cm")
            self._vector(out, (0, 0), (cx, cy), VEC_O, 3, small, f"{math.hypot(cx, cy):.0f} cm", arrow=True)
            # Centre point, filled with the class colour and ringed in the vector colour.
            (c,), vis = self.to_image(np.array([[cx, cy]]))
            if vis[0] and 0 <= c[0] < self.width and 0 <= c[1] < self.height:
                centre = (int(round(c[0])), int(round(c[1])))
                cv2.circle(out, centre, 7, colour, -1, cv2.LINE_AA)
                cv2.circle(out, centre, 7, VEC_O, 2, cv2.LINE_AA)
        return out
