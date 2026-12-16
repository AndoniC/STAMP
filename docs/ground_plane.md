# Ground-plane calibration file (`--ground calib.json`)

`tools/video_poly.py --ground calib.json` reads a JSON file that maps the ground plane to the image. With it, the video gets:
- a metric grid;
- the horizon and the vanishing points;
- the axes and distance marks;
- the position of every object on the ground, in centimetres.

It draws the floor first, then the detections, then the position vectors. Over the grid, the detections are thicker, outlined and use a palette without the grid and vector colours (see INSTALL.md §6.2).

This page is the reference for that file. The code is in [`stamp/ground_plane.py`](../stamp/ground_plane.py), and [INSTALL.md §6.2](../INSTALL.md) describes what is drawn.

## Example

This is the calibration of the test video (`media/video.json`, camera form):

```json
{
    "K": [[2527.454717573587, 0, 1344], [0, 2527.454717573587, 756], [0, 0, 1]],
    "d": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "alpha": 0.5,
    "img_size": [2688, 1512],
    "angles": {"tilt": -15.0, "roll": 0.0, "yaw": 0.0},
    "height": 508,
    "displacement": {"x": 0, "y": 1000},
    "ticks": {"x": 500, "y": 500}
}
```

What each key does here:

| Key | Meaning |
|---|---|
| `K` | Intrinsics, in pixels |
| `d` | Distortion coefficients; all zero, so ignored |
| `alpha` | Not used by STAMP. Other tools can keep their own keys in the same file |
| `img_size` | The calibration was made at 2688x1512 |
| `angles`, `height` | Camera 508 cm above the ground, looking 15° down |
| `displacement` | Moves the origin 10 m forward. The point below the camera is about 8 m outside the bottom of the image |
| `ticks` | Distance marks every 5 m on both axes |

The console prints how the file was read:

```
Ground plane: camera h=508 cm tilt=-15 yaw=0 roll=0, origin at (0, 1000) cm; horizon at v=79 px
```

## Coordinate system

- The ground is the world plane `Z = 0`.
- Inside the program every length is in **centimetres**. The file can use another unit with `units` (see below).
- For the camera form:
  - X points to the right of the camera, Y forward (horizontal) and Z up.
  - The origin is the ground point straight below the camera, before any `displacement`.
- For the other forms, the axes and the origin are those of your ground coordinates.

## Homography: one of four forms

Only one form is used. If a file has keys for several forms, the first one in this table wins.

| Order | Form | Required keys | Origin (0, 0) |
|---|---|---|---|
| 1 | Point correspondences | `points: {"image": [[u, v], …], "ground": [[x, y], …]}`, at least 4 pairs, no 3 ground points collinear | the origin of your ground coordinates |
| 2 | Matrix | `homography`: 3x3, ground → image. Add `"direction": "image_to_ground"` if it is the inverse | the origin of the matrix |
| 3 | Camera with explicit extrinsics | `K`, `R` (3x3, world → camera), `t` (3), optional `ground_z` (default 0) | the world origin; the ground is `Z = ground_z` |
| 4 | Camera with height and angles | `K`, `height`, `angles: {"tilt", "roll", "yaw"}` in degrees | the ground point below the camera |

The four forms in detail:
- **Point correspondences:**
  - The console prints the reprojection RMS in pixels.
  - If `d` is given, the image points are undistorted first, which needs `K`.
- **Matrix:** the sign of the matrix is fixed automatically, so that the bottom of the image lies in front of the camera.
- **Camera with explicit extrinsics:** `R` and `t` are the usual OpenCV pose: `x_cam = R · X_world + t`.
- **Camera with height and angles:**
  - All three angles default to 0.
  - `tilt`, `roll` and `yaw` can also be top-level keys instead of being inside `angles`.
  - `pitch` is a synonym of `tilt`, and `pan` of `yaw` (useful for files saved by ParkEdge or other tools).

### Angle conventions (camera with height and angles)

With all angles at 0, the camera is level and looks along +Y.

| Angle | Rotation | Sign |
|---|---|---|
| `tilt` | about X | **negative looks down** |
| `yaw` | pan, about Z | positive turns the camera towards +X (to the right) |
| `roll` | about the optical axis | positive turns the camera clockwise, as seen from behind it |

The rotations are applied in this order: roll, then tilt, then yaw.

## Optional keys (all forms)

| Key | Type | Default | Effect |
|---|---|---|---|
| `units` | `"cm"`, `"m"` or `"mm"` | `"cm"` | Unit of every length in the file. It applies to `height`, `t`, `ground_z`, the ground points, the matrix's ground side, `displacement`, `grid`, `axes` and `ticks`. `K` and the image points are always in pixels |
| `img_size` (or `image_size`) | `[w, h]` | video size | Resolution of the calibration. If the video differs, `K` and the homography are scaled to it |
| `K` | 3x3 | none | Intrinsics. Required by the two camera forms. Also needed with `d` in the other forms |
| `d` | list of 4, 5, 8, 12 or 14 numbers | none | OpenCV distortion coefficients `k1 k2 p1 p2 [k3 [k4 k5 k6 [s1 s2 s3 s4 [τx τy]]]]`. Ignored if all are zero. Used only to undistort the detection points (and the image points of the point form). The grid and the vectors are drawn with the pinhole model |
| `displacement` (or `origin`) | `{"x": .., "y": ..}` or `[x, y]` | `[0, 0]` | Ground point, in the form's coordinates, that becomes the new (0, 0). Every drawn distance is measured from it |
| `grid.step` | number | 50 cm | Spacing of the dashed grid lines |
| `grid.major` | number | 100 cm | Spacing of the solid grid lines |
| `grid.max_distance` | number | 5000 cm | How far from the origin the grid is drawn |
| `ticks` (or `grid.ticks`) | number, `[x, y]` or `{"x": .., "y": ..}` | 500 cm | Spacing of the distance marks along the X and Y axes. In the object form, a missing axis keeps 500. `0` or a negative value turns that axis's marks off. The top-level key wins over `grid.ticks` |
| `axes` | number | 100 cm | Length of the two axis arrows |
| `labels` | `{"vanishing_point": .., "horizon": ..}` | `"vanishing point"`, `"horizon"` | Texts drawn on the image, e.g. `{"vanishing_point": "punto de fuga", "horizon": "horizonte"}` |

Unknown keys are ignored.

## Validation

Errors stop the program with a message:

| Problem | Message |
|---|---|
| No form recognised | `ground JSON needs 'points', 'homography', or 'K' with 'height'/'angles' or 'R'/'t'` |
| Fewer than 4 point pairs, or different counts | `'points' needs at least 4 image points and as many ground points` |
| Degenerate points | `could not fit a homography to the points (are 3 of them collinear?)` |
| `ticks` that is not a number, a pair or an `x`/`y` object (text, `true`, a list of 3, NaN…) | `'ticks' must be a number, [x, y] or {"x": .., "y": ..} with numbers (0 = no marks); got …` |

## Is the origin visible?

With the camera form, the default origin lies below the camera. It is outside the image unless the camera looks steeply down.

To check where the bottom edge of the image falls on the ground, take the angle below the horizon of the bottom image row:
- `β = -tilt + atan((h - 1 - cy) / fy)`
- the ground distance is `height / tan(β)`

The origin is visible when `displacement.y` is larger than that distance.

For the example above, that distance is about 825 cm. So `y = 800` still leaves the origin out of view, and `y = 1000` puts it about 220 px above the bottom edge.

## Other forms

Four points measured on the ground, in metres, with the origin below the camera. They are taken from the example camera, so the result is the same; with your own points, the console prints the reprojection RMS:

```json
{"units": "m",
 "points": {"image": [[883.4, 1290], [1804.6, 1290], [1589, 723], [1099, 723]],
            "ground": [[-2, 10], [2, 10], [2, 20], [-2, 20]]},
 "displacement": [0, 10],
 "ticks": 5}
```

A matrix from another tool, image → ground, in centimetres. This one is the example camera above written as a matrix, so it gives the same grid:

```json
{"homography": [[6.676611, 0, -8973.364881], [0, -1.728034, 17606.229186], [0, 0.012695, -1]],
 "direction": "image_to_ground",
 "displacement": [0, 1000]}
```
