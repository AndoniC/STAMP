# Annotation convention

Every person and vehicle gets two things:
- a **box** around its visible part;
- a **footprint polygon**: the 4 corners of its base on the ground, in a fixed order.

The same convention is used by the training data, the models, the evaluation and the tools.

## Corner order

The corners are defined **in the object's own frame**: left and right are the object's, not the image's.

| Index | Name | Vehicle | Person |
|---|---|---|---|
| 0 | `front_left` | Front-left corner of the footprint | Front-left corner of the rectangle under the feet |
| 1 | `front_right` | Front-right | Front-right |
| 2 | `rear_right` | Rear-right | Rear-right |
| 3 | `rear_left` | Rear-left | Rear-left |

- **Vehicle:** the rectangle of its plan view on the ground, from front to rear bumper and side to side. The front is the nose, in the driving direction.
- **Person:** a small rectangle under the feet, as wide as the shoulders and as deep as a foot or a step, centred under the body. The front is where the torso faces.
- **Bicycles and motorcycles:** the footprint is the vehicle's; the rider is part of the same object.
- **Horizontal flip:** `flip_idx = [1, 0, 3, 2]`.
- **Heading:** the corner order gives the object's heading on the ground. A car driving away from the camera has `front_left` at the top left; one coming towards it has it at the bottom right.

## Visibility

| `v` | Meaning |
|---|---|
| `2` | The corner is visible |
| `1` | The corner is hidden or estimated. **Always annotate it**, at its estimated position |
| `0` | No data. Avoid it: only for impossible cases |

**Corners outside the image** (objects cut by the border) are also annotated:
- with out-of-range coordinates, negative or beyond the width or height;
- with `v=1`.

The training keeps them instead of dropping them.

What each value teaches the model:
- **Position:** `v=1` and `v=2` both supervise the corner's position (L1 and Gaussian NLL).
- **Flags:** the *findable* flag learns `v > 0` and the *visible* flag learns `v = 2`.
- **`v=0`:** only enters those two classification terms.

That is why estimated corners should be annotated rather than set to `v=0`.

## Occlusions

- **The box covers only the visible part; the polygon covers the whole base.** Hidden corners are estimated and marked `v=1`. The polygon may run over the object in front.
- **Car hidden by another car in front:**
  - first decide the heading from what is visible: headlights, windscreen, lane direction;
  - then estimate the hidden corners. From more to less reliable: dropping verticals from pillars, doors or roof; from the visible wheels along the vanishing lines; from the typical size (car ≈ 4.5 × 1.8 m).
  - its base cannot end up in front of the base of the occluding car.
- **Occluded person:** extend the body's vertical down to the ground, using people at the same distance as a height reference (≈ 7.5 heads).
- **Only the roof is visible** (parking lot seen from a pole, base hidden by neighbouring cars):
  - all 4 corners get `v=1`;
  - the heading comes from the windscreen, and the main reference is the parking-bay lines;
  - measure the roof-to-base drop on a neighbouring car at the same distance whose base is visible, following local verticals (lamp posts, columns);
  - the base is slightly larger than the roof and must not overlap the neighbours.
- **Almost fully occluded** (neither heading nor base position can be inferred): best guess with all corners at `v=1`, and flag the image for review.

## COCO keypoints format

One folder per split (`train/`, `valid/`, `test/`), each with its images and an `_annotations.coco.json`:

```json
{
  "images": [{"id": 1, "file_name": "000123.jpg", "width": 1920, "height": 1080}],
  "categories": [
    {"id": 1, "name": "person", "keypoints": ["front_left", "front_right", "rear_right", "rear_left"], "skeleton": [[1,2],[2,3],[3,4],[4,1]]},
    {"id": 2, "name": "car",    "keypoints": ["front_left", "front_right", "rear_right", "rear_left"], "skeleton": [[1,2],[2,3],[3,4],[4,1]]}
  ],
  "annotations": [
    {"id": 1, "image_id": 1, "category_id": 2, "iscrowd": 0,
     "bbox": [412.0, 230.0, 260.0, 150.0], "area": 39000.0, "num_keypoints": 4,
     "keypoints": [430.0, 372.0, 2,  618.0, 380.0, 2,  660.0, 330.0, 1,  470.0, 322.0, 1]}
  ]
}
```

| Field | Contents |
|---|---|
| `id` | Annotation id, **starting at 1**: the COCO evaluator uses 0 for "unmatched" |
| `bbox` | `[x, y, width, height]` in pixels of the **visible** part |
| `area` | Box area. The corner loss and the OKS are normalised by it |
| `keypoints` | 12 numbers: `x, y, v` of the 4 corners in the order above, in pixels. They may be negative or beyond the image |
| `num_keypoints` | Number of corners with `v > 0` |

## YOLO pose format (alternative)

The patched rf-detr can also read YOLO pose datasets. The STAMP tools are tested with COCO.

```yaml
# data.yaml
names: {0: person, 1: car}
kpt_shape: [4, 3]
flip_idx: [1, 0, 3, 2]
```

Each label line holds normalised coordinates:

```text
<class> <cx> <cy> <w> <h> <x0> <y0> <v0> <x1> <y1> <v1> <x2> <y2> <v2> <x3> <y3> <v3>
```

## Tools

Any tool that exports COCO keypoints or YOLO pose works:
- **CVAT:** a 4-point skeleton with the polygon edges. `occluded` maps to `v=1` and `outside` to `v=0`.
- **Roboflow:** a keypoint project.
- **Label Studio.**

To check a dataset by eye, run `tools/check_annotations.py`:
- the box is drawn in green and the polygon in magenta;
- corner 0 has the largest dot;
- visible corners are white and estimated ones black.
