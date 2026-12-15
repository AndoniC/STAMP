"""COCO-keypoints dataset and augmentations for YOLOX with a 4-corner ground polygon per object.

Label layouts:
- raw (what ``pull_item`` returns, pixels of the resized image): ``[x1, y1, x2, y2, cls, x0, y0, ..., x3, y3, v0..v3]``
  -> 17 columns. Corners keep their annotated order (front_left, front_right, rear_right, rear_left) and are NOT
  clipped to the image: a corner outside the image still supervises the position (as RF-DETR's patch 0001).
- training target (``PolyTrainTransform``): ``[cls, cx, cy, w, h, x0, y0, ..., x3, y3, v0..v3]``, padded to
  ``max_labels`` rows of zeros.

Visibility: 2 = visible, 1 = annotated but hidden/estimated, 0 = not annotated (no position loss). A visible corner
that an augmentation moves out of the image becomes 1.

The YOLOX classes (``MosaicDetection``, ``TrainTransform``, ``random_affine``) only move boxes; these versions move the
corners with the same transform and swap left/right corners on horizontal flips.
"""

from __future__ import annotations

import contextlib
import copy
import io
import random
from pathlib import Path

import cv2
import numpy as np
from pycocotools.coco import COCO
from yolox.data.data_augment import augment_hsv, get_affine_matrix, preproc
from yolox.data.datasets.coco import remove_useless_info
from yolox.data.datasets.datasets_wrapper import CacheDataset, cache_read_img
from yolox.data.datasets.mosaicdetection import MosaicDetection, get_mosaic_coordinate
from yolox.utils import adjust_box_anns

NUM_KP = 4
RAW_COLS = 5 + 3 * NUM_KP  # 17
KXY = slice(5, 5 + 2 * NUM_KP)  # raw corner xy columns
KV = slice(5 + 2 * NUM_KP, RAW_COLS)  # raw visibility columns
# Horizontal flip: front_left <-> front_right, rear_right <-> rear_left.
FLIP_ORDER = [1, 0, 3, 2]


def flip_corners(kxy: np.ndarray, kv: np.ndarray, width: float) -> tuple[np.ndarray, np.ndarray]:
    """Mirror corner x coordinates and swap the left/right corners. ``kxy`` (N, 8), ``kv`` (N, 4)."""
    xy = kxy.reshape(-1, NUM_KP, 2).copy()
    xy[..., 0] = width - xy[..., 0]
    return xy[:, FLIP_ORDER].reshape(-1, 2 * NUM_KP), kv[:, FLIP_ORDER].copy()


def hide_outside(kxy: np.ndarray, kv: np.ndarray, width: float, height: float) -> np.ndarray:
    """Visible corners outside ``[0, width) x [0, height)`` become hidden (v=2 -> 1)."""
    xy = kxy.reshape(-1, NUM_KP, 2)
    outside = (xy[..., 0] < 0) | (xy[..., 0] >= width) | (xy[..., 1] < 0) | (xy[..., 1] >= height)
    kv = kv.copy()
    kv[outside & (kv == 2)] = 1
    return kv


class PolyCOCODataset(CacheDataset):
    """A Roboflow-style COCO keypoints split: ``SPLIT_DIR/_annotations.coco.json`` plus the images in ``SPLIT_DIR``."""

    def __init__(self, split_dir, img_size=(576, 1024), preproc=None, cache=False, cache_type="ram"):
        self.split_dir = Path(split_dir)
        with contextlib.redirect_stdout(io.StringIO()):
            self.coco = COCO(str(self.split_dir / "_annotations.coco.json"))
        remove_useless_info(self.coco)
        self.ids = self.coco.getImgIds()
        self.num_imgs = len(self.ids)
        self.class_ids = sorted(self.coco.getCatIds())
        self.cats = self.coco.loadCats(self.class_ids)
        self._classes = tuple(c["name"] for c in self.cats)
        self.name = self.split_dir.name
        self.img_size = img_size
        self.preproc = preproc
        self.annotations = [self.load_anno_from_ids(i) for i in self.ids]
        super().__init__(
            input_dimension=img_size,
            num_imgs=self.num_imgs,
            data_dir=str(self.split_dir.parent),
            cache_dir_name=f"cache_yolox_{self.name}_{img_size[0]}x{img_size[1]}",
            path_filename=[a[3] for a in self.annotations],
            cache=cache,
            cache_type=cache_type,
        )

    def __len__(self):
        return self.num_imgs

    def load_anno_from_ids(self, id_):
        info = self.coco.loadImgs(id_)[0]
        width, height = info["width"], info["height"]
        objs = []
        for obj in self.coco.loadAnns(self.coco.getAnnIds(imgIds=[int(id_)], iscrowd=False)):
            x1, y1 = max(0.0, obj["bbox"][0]), max(0.0, obj["bbox"][1])
            x2 = min(width, x1 + max(0.0, obj["bbox"][2]))
            y2 = min(height, y1 + max(0.0, obj["bbox"][3]))
            if obj["area"] > 0 and x2 >= x1 and y2 >= y1:
                objs.append((obj, (x1, y1, x2, y2)))
        res = np.zeros((len(objs), RAW_COLS))
        for i, (obj, box) in enumerate(objs):
            res[i, :4] = box
            res[i, 4] = self.class_ids.index(obj["category_id"])
            kp = np.asarray(obj.get("keypoints") or [0] * 3 * NUM_KP, dtype=float).reshape(NUM_KP, 3)
            res[i, KXY] = kp[:, :2].reshape(-1)
            res[i, KV] = kp[:, 2]
        r = min(self.img_size[0] / height, self.img_size[1] / width)
        res[:, :4] *= r
        res[:, KXY] *= r
        return res, (height, width), (int(height * r), int(width * r)), info["file_name"]

    def load_anno(self, index):
        return self.annotations[index][0]

    def load_image(self, index):
        path = self.split_dir / self.annotations[index][3]
        img = cv2.imread(str(path))
        assert img is not None, f"cannot read {path}"
        return img

    def load_resized_img(self, index):
        img = self.load_image(index)
        r = min(self.img_size[0] / img.shape[0], self.img_size[1] / img.shape[1])
        size = (int(img.shape[1] * r), int(img.shape[0] * r))
        return cv2.resize(img, size, interpolation=cv2.INTER_LINEAR).astype(np.uint8)

    @cache_read_img(use_cache=True)
    def read_img(self, index):
        return self.load_resized_img(index)

    def pull_item(self, index):
        label, origin_size, _, _ = self.annotations[index]
        return self.read_img(index), copy.deepcopy(label), origin_size, np.array([self.ids[index]])

    @CacheDataset.mosaic_getitem
    def __getitem__(self, index):
        img, target, img_info, img_id = self.pull_item(index)
        if self.preproc is not None:
            img, target = self.preproc(img, target, self.input_dim)
        return img, target, img_info, img_id


def box_candidates(before: np.ndarray, after: np.ndarray, min_side=2.0, min_area_ratio=0.2, max_aspect=20.0) -> np.ndarray:
    """Objects worth keeping after a crop: clipped box ``after`` keeps >= 20 % of ``before`` (unclipped), is at least
    2 px on each side and not a sliver. YOLOX keeps every clipped box, so an object cut at the mosaic border becomes a
    1-3 px wide box whose corners lie far outside; it would teach the corner branch nonsense."""
    w0, h0 = before[:, 2] - before[:, 0], before[:, 3] - before[:, 1]
    w1, h1 = after[:, 2] - after[:, 0], after[:, 3] - after[:, 1]
    aspect = np.maximum(w1 / (h1 + 1e-9), h1 / (w1 + 1e-9))
    return (w1 > min_side) & (h1 > min_side) & (w1 * h1 / (w0 * h0 + 1e-9) > min_area_ratio) & (aspect < max_aspect)


def random_affine_poly(img, targets, target_size, degrees=10, translate=0.1, scales=0.1, shear=10):
    """``yolox.data.data_augment.random_affine`` that also warps the corners (raw layout)."""
    M, _ = get_affine_matrix(target_size, degrees, translate, scales, shear)
    img = cv2.warpAffine(img, M, dsize=target_size, borderValue=(114, 114, 114))
    n = len(targets)
    if n:
        twidth, theight = target_size
        corners = np.ones((4 * n, 3))
        corners[:, :2] = targets[:, [0, 1, 2, 3, 0, 3, 2, 1]].reshape(4 * n, 2)
        corners = (corners @ M.T).reshape(n, 8)
        xs, ys = corners[:, 0::2], corners[:, 1::2]
        unclipped = np.stack([xs.min(1), ys.min(1), xs.max(1), ys.max(1)], 1)
        boxes = unclipped.copy()
        boxes[:, 0::2] = boxes[:, 0::2].clip(0, twidth)
        boxes[:, 1::2] = boxes[:, 1::2].clip(0, theight)
        targets[:, :4] = boxes
        kp = np.ones((n * NUM_KP, 3))
        kp[:, :2] = targets[:, KXY].reshape(-1, 2)
        targets[:, KXY] = (kp @ M.T).reshape(n, 2 * NUM_KP)
        targets = targets[box_candidates(unclipped, boxes)]
    return img, targets


class PolyMosaicDetection(MosaicDetection):
    """YOLOX mosaic + mixup that carries the corners."""

    @MosaicDetection.mosaic_getitem
    def __getitem__(self, idx):
        if not (self.enable_mosaic and random.random() < self.mosaic_prob):
            self._dataset._input_dim = self.input_dim
            img, label, img_info, img_id = self._dataset.pull_item(idx)
            img, label = self.preproc(img, label, self.input_dim)
            return img, label, img_info, img_id

        input_h, input_w = self._dataset.input_dim
        yc = int(random.uniform(0.5 * input_h, 1.5 * input_h))
        xc = int(random.uniform(0.5 * input_w, 1.5 * input_w))
        indices = [idx] + [random.randint(0, len(self._dataset) - 1) for _ in range(3)]
        mosaic_labels = []
        for i_mosaic, index in enumerate(indices):
            img, _labels, _, img_id = self._dataset.pull_item(index)
            h0, w0 = img.shape[:2]
            scale = min(1.0 * input_h / h0, 1.0 * input_w / w0)
            img = cv2.resize(img, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_LINEAR)
            h, w, c = img.shape
            if i_mosaic == 0:
                mosaic_img = np.full((input_h * 2, input_w * 2, c), 114, dtype=np.uint8)
            (l_x1, l_y1, l_x2, l_y2), (s_x1, s_y1, s_x2, s_y2) = get_mosaic_coordinate(
                mosaic_img, i_mosaic, xc, yc, w, h, input_h, input_w
            )
            mosaic_img[l_y1:l_y2, l_x1:l_x2] = img[s_y1:s_y2, s_x1:s_x2]
            padw, padh = l_x1 - s_x1, l_y1 - s_y1
            labels = _labels.copy()
            if len(labels):
                labels[:, [0, 2]] = scale * _labels[:, [0, 2]] + padw
                labels[:, [1, 3]] = scale * _labels[:, [1, 3]] + padh
                labels[:, KXY] = scale * _labels[:, KXY] + np.tile([padw, padh], NUM_KP)
                # Only the visible part of each source image lands in the mosaic.
                labels[:, KV] = hide_outside(
                    labels[:, KXY] - np.tile([l_x1, l_y1], NUM_KP), labels[:, KV], l_x2 - l_x1, l_y2 - l_y1
                )
            mosaic_labels.append(labels)
        mosaic_labels = np.concatenate(mosaic_labels, 0)
        unclipped = mosaic_labels[:, :4].copy()
        mosaic_labels[:, [0, 2]] = mosaic_labels[:, [0, 2]].clip(0, 2 * input_w)
        mosaic_labels[:, [1, 3]] = mosaic_labels[:, [1, 3]].clip(0, 2 * input_h)
        mosaic_labels = mosaic_labels[box_candidates(unclipped, mosaic_labels[:, :4])]

        mosaic_img, mosaic_labels = random_affine_poly(
            mosaic_img,
            mosaic_labels,
            target_size=(input_w, input_h),
            degrees=self.degrees,
            translate=self.translate,
            scales=self.scale,
            shear=self.shear,
        )
        if self.enable_mixup and len(mosaic_labels) and random.random() < self.mixup_prob:
            mosaic_img, mosaic_labels = self.mixup(mosaic_img, mosaic_labels, self.input_dim)
        mix_img, padded_labels = self.preproc(mosaic_img, mosaic_labels, self.input_dim)
        return mix_img, padded_labels, (mix_img.shape[1], mix_img.shape[0]), img_id

    def mixup(self, origin_img, origin_labels, input_dim):
        jit_factor = random.uniform(*self.mixup_scale)
        flip = random.uniform(0, 1) > 0.5
        cp_labels = []
        while len(cp_labels) == 0:
            cp_index = random.randint(0, self.__len__() - 1)
            cp_labels = self._dataset.load_anno(cp_index)
        img, cp_labels, _, _ = self._dataset.pull_item(cp_index)

        cp_img = np.ones((input_dim[0], input_dim[1], 3), dtype=np.uint8) * 114
        ratio = min(input_dim[0] / img.shape[0], input_dim[1] / img.shape[1])
        resized = cv2.resize(img, (int(img.shape[1] * ratio), int(img.shape[0] * ratio)), interpolation=cv2.INTER_LINEAR)
        cp_img[: resized.shape[0], : resized.shape[1]] = resized
        cp_img = cv2.resize(cp_img, (int(cp_img.shape[1] * jit_factor), int(cp_img.shape[0] * jit_factor)))
        ratio *= jit_factor
        if flip:
            cp_img = cp_img[:, ::-1, :]

        origin_h, origin_w = cp_img.shape[:2]
        target_h, target_w = origin_img.shape[:2]
        padded = np.zeros((max(origin_h, target_h), max(origin_w, target_w), 3), dtype=np.uint8)
        padded[:origin_h, :origin_w] = cp_img
        x_offset = random.randint(0, padded.shape[1] - target_w - 1) if padded.shape[1] > target_w else 0
        y_offset = random.randint(0, padded.shape[0] - target_h - 1) if padded.shape[0] > target_h else 0
        cropped = padded[y_offset : y_offset + target_h, x_offset : x_offset + target_w]

        boxes = adjust_box_anns(cp_labels[:, :4].copy(), ratio, 0, 0, origin_w, origin_h)
        kxy = cp_labels[:, KXY] * ratio
        kv = cp_labels[:, KV].copy()
        if flip:
            boxes[:, 0::2] = origin_w - boxes[:, 0::2][:, ::-1]
            kxy, kv = flip_corners(kxy, kv, origin_w)
        unclipped = boxes - np.array([x_offset, y_offset, x_offset, y_offset])
        boxes = unclipped.copy()
        boxes[:, 0::2] = np.clip(boxes[:, 0::2], 0, target_w)
        boxes[:, 1::2] = np.clip(boxes[:, 1::2], 0, target_h)
        kxy = kxy - np.tile([x_offset, y_offset], NUM_KP)
        labels = np.hstack((boxes, cp_labels[:, 4:5], kxy, kv))[box_candidates(unclipped, boxes)]
        origin_labels = np.vstack((origin_labels, labels))
        mixed = 0.5 * origin_img.astype(np.float32) + 0.5 * cropped.astype(np.float32)
        return mixed.astype(np.uint8), origin_labels


class PolyTrainTransform:
    """``yolox.data.TrainTransform`` with corners: HSV, horizontal flip, letterbox, padded targets (17 columns)."""

    def __init__(self, max_labels=120, flip_prob=0.5, hsv_prob=1.0):
        self.max_labels = max_labels
        self.flip_prob = flip_prob
        self.hsv_prob = hsv_prob

    def _pack(self, cls, boxes_xyxy, kxy, kv):
        cx = (boxes_xyxy[:, 0] + boxes_xyxy[:, 2]) / 2
        cy = (boxes_xyxy[:, 1] + boxes_xyxy[:, 3]) / 2
        w = boxes_xyxy[:, 2] - boxes_xyxy[:, 0]
        h = boxes_xyxy[:, 3] - boxes_xyxy[:, 1]
        return np.column_stack([cls, cx, cy, w, h, kxy, kv])

    def __call__(self, image, targets, input_dim):
        padded = np.zeros((self.max_labels, RAW_COLS), dtype=np.float32)
        if len(targets) == 0:
            image, _ = preproc(image, input_dim)
            return image, padded

        image_o, targets_o = image.copy(), targets.copy()
        boxes = targets[:, :4].copy()
        cls = targets[:, 4].copy()
        kxy, kv = targets[:, KXY].copy(), targets[:, KV].copy()

        if random.random() < self.hsv_prob:
            augment_hsv(image)
        if random.random() < self.flip_prob:
            width = image.shape[1]
            image = image[:, ::-1]
            boxes[:, 0::2] = width - boxes[:, 2::-2]
            kxy, kv = flip_corners(kxy, kv, width)
        height, width = image.shape[:2]
        image_t, r = preproc(image, input_dim)
        kv = hide_outside(kxy, kv, width, height)
        boxes *= r
        kxy *= r
        keep = np.minimum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]) > 1
        if not keep.any():
            # Everything fell outside: fall back to the untouched image, as YOLOX does.
            image_t, r = preproc(image_o, input_dim)
            boxes, cls = targets_o[:, :4] * r, targets_o[:, 4]
            kxy = targets_o[:, KXY] * r
            kv = hide_outside(targets_o[:, KXY], targets_o[:, KV], image_o.shape[1], image_o.shape[0])
            keep = np.ones(len(boxes), dtype=bool)
        packed = self._pack(cls[keep], boxes[keep], kxy[keep], kv[keep])[: self.max_labels]
        padded[: len(packed)] = packed
        return image_t, padded
