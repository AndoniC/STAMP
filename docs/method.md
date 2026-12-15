# Method

## Why a footprint polygon

**The bottom of the box is a poor ground point.** Roadside and surveillance systems usually take the bottom-centre of a 2D box as the object's ground position and project it with an image-to-ground homography. That point is biased:
- for long or oblique vehicles the lowest pixel of the box is a front or side corner, not the centre;
- the error grows with distance and with the viewing angle.

**What the footprint gives instead.** The 4 corners of the base lie on the ground plane, so a homography maps them exactly. From them come:
- the centre of the object on the ground;
- its heading (from the ordered front edge);
- its length and width in metres;
- with RF-DETR's per-corner covariance, the uncertainty of each of these.

The network works in pixels; the geometry is per camera.

## Ground-plane homography

For a single camera and a flat ground plane, the ground-to-image map is a homography `H = K [r1 r2 t]`:
- `K` holds the intrinsics;
- `r1`, `r2` are the first two columns of the rotation;
- `t` is the translation.

Image points go to the ground with `G = H⁻¹`. There are two ways to get it:

1. **From 4 or more ground points** with known coordinates (lane marks, a measured rectangle). DLT: two equations per point; solve `A h = 0` by SVD, with least squares and RANSAC when there are more points. Neither intrinsics nor pose are needed.
2. **From the theoretical plane**, given the camera height `h` and its tilt `φ`, roll `ρ` and yaw `ψ`:
   - `R = R_ρ R_φ R_Z(−ψ)` and `t = −R (0, 0, h)`;
   - with zero roll, the distance along the ground for image row `v` (relative to the principal point) is `Y = h / tan(φ + atan(v / f))`;
   - yaw only rotates the map, so distances, speeds and sizes do not need it;
   - tilt and roll can be read from the horizon line, e.g. `tan φ = (c_y − v_h) / f`;
   - PTZ cameras can update `H` as they move.

**Corner uncertainty.** It propagates to the ground as `Σ_X = J Σ_x Jᵀ`, with `J` the Jacobian of `G` at the corner. The paper (`paper/`) derives these formulas and checks them numerically.

## RF-DETR with a footprint head (`RFDETRPoly`)

No new layer is added. `RFDETRPoly` is RF-DETR's keypoint model (GroupPose decoder) with:
- **4 keypoints per class:** instead of COCO's 17 person keypoints. The keypoint queries and position embeddings are resized, starting from the first rows of the 17.
- **Its own classes:** the classification head is resized to the dataset's classes, as in any fine-tuning.
- **Corners outside the image kept:** the data pipeline keeps corners that augmentation moves outside the image (patch 0001), instead of turning them into `v=0`.
- **Fixed flip and OKS settings:** `keypoint_flip_pairs = [0, 1, 2, 3]` swaps left and right on horizontal flips, and the OKS sigmas are fixed at 0.05 for the 4 corners.

Each corner token outputs 8 channels:

| Channel | Contents |
|---|---|
| 0–1 | `x, y` normalised to the image: `kp_xy = delta · box_wh + box_centre`, unbounded (corners can leave the box and the image) |
| 2 | *findable* logit (`v > 0`) |
| 3 | *visible* logit (`v = 2`) |
| 4–6 | Cholesky factor of the 2D precision matrix (`log l11`, `l21`, `log l22`) |
| 7 | Contribution to the class logit (the polygon's shape also informs the class) |

**Sizes.** Patch 0004 adds `RFDETRPoly{Nano, Small, Medium, Large}`, the same footprint head on the detection backbones of each size:
- they start from the COCO detection weights;
- the corner head starts from scratch;
- they use 100 queries, enough for the 62 objects per image at most in DAIR-V2X-I.

**Loss.** After Hungarian matching, on every decoder layer and on the encoder:

```text
L = 2·L_class + 5·L1_box + 2·L_GIoU + 1·L_kp_L1 + 1·L_kp_findable + 1·L_kp_visible + 1·L_kp_NLL
```

- **`L_kp_L1`:** the corner distance, divided by √(box area). Counts visible and estimated corners.
- **`L_kp_NLL`:** the 2D Gaussian negative log-likelihood, `0.5·dᵀΛd/area − log det(L)`. The model learns each corner's position and its uncertainty, so a hidden corner can be less precise if it declares more uncertainty.
- **`L_kp_findable`, `L_kp_visible`:** BCE terms on channels 2 and 3.
- **Matcher:** it uses the same corner terms, so a query whose box fits but whose polygon is rotated 180° costs more.

## YOLOX-Poly

The YOLOX head gets a corner branch: two 3×3 convolutions and a 1×1 output, giving 8 coordinates and 4 visibility logits per anchor.
- **Decoding:** corners are decoded like the box centre: `(raw + grid) · stride`.
- **Assignment:** SimOTA is unchanged (box-based).
- **Loss:** on positive anchors, L1 + OKS (σ = 0.05) + BCE on visibility, normalised by the box that encloses the object and its corners.
- **Augmentations:** mosaic, mixup, affine and flip move the corners too, and the flip reorders them.
- **YOLOX itself:** the installed YOLOX is not modified.

See [yolox_poly.md](yolox_poly.md).

## Post-processing

`stamp/postprocess.py` is shared by prediction, evaluation and video. RF-DETR is trained without NMS but can return the same object twice: with two classes on the same box, or from several queries. So the post-processing:
1. merges classes if requested (`--merge van=car`);
2. applies a class-agnostic NMS at IoU 0.7;
3. drops boxes that lie at least 90 % inside a better box of the same class.
