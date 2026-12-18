# DAIR-V2X-I to footprint polygons

[DAIR-V2X-I](https://github.com/AIR-THU/DAIR-V2X) is the infrastructure part of DAIR-V2X (CVPR 2022, Tsinghua AIR + Baidu Apollo):
- roadside cameras at intersections in Beijing, at 1920×1080;
- 10,084 images annotated with 3D cuboids and per-image calibration;
- official split of 5,042 train, 2,016 val and 3,026 test. The test labels are not public.

STAMP projects the base of every cuboid into the image and writes the 4 corners in the [annotation convention](annotation.md).

The dataset is **not redistributed** here. Its terms of use are not stated in the official README; check them before using models trained on it outside research.

## 1. Download

The data is on the public Google Drive folder linked from the official README ("Public-V2X-Datasets"). Only two files are needed: the annotations (72 MB) and the images (1.9 GB).

```bash
# gdown in a separate folder, to keep it out of the main environment
python -m pip install --target third_party/gdown gdown
python tools/datasets/download_dair_v2x_i.py --gdown-dir third_party/gdown --out data/dair_v2x_i/raw
```

Google Drive often answers "Too many users have viewed or downloaded this file recently". The script retries every `--wait` minutes, 30 by default, for up to `--hours`, 36 by default.

To download by hand instead:
1. Open the folder in a browser.
2. Go to `DAIR-V2X (CVPR2022)/DAIR-V2X-I/Full Dataset (train&val)/`.
3. Download `single-infrastructure-side.zip` and `single-infrastructure-side-image.zip`.

The LiDAR file is not needed.

## 2. Extract

```bash
cd data/dair_v2x_i/raw
unzip -q single-infrastructure-side.zip
unzip -q single-infrastructure-side-image.zip
mv single-infrastructure-side-image single-infrastructure-side/image
```

The split file `single-infrastructure-split-data.json` is in the official DAIR-V2X repository, under `data/split_datas/`.

## 3. Convert

```bash
# 7 classes: person, car, van, truck, bus, bicycle, motorcycle
python tools/datasets/dair_v2x_i_to_coco.py data/dair_v2x_i/raw/single-infrastructure-side \
    data/dair_v2x_i/single-infrastructure-split-data.json data/dair_v2x_i_fine
# Small subset for tests (100 images per split)
python tools/datasets/dair_v2x_i_to_coco.py data/dair_v2x_i/raw/single-infrastructure-side \
    data/dair_v2x_i/single-infrastructure-split-data.json data/dair_v2x_i_fine_small --limit 100
# Check by eye
python tools/check_annotations.py data/dair_v2x_i_fine/train runs/check_dair --limit 20
```

| Option | Purpose |
|---|---|
| `--classes fine\|fine_merged\|person_vehicle` | 7 classes (default); `fine_merged`: 6, with Van -> `car` (the `van=car` merge done at training time); or 2 (person, vehicle) |
| `--limit N` | First N images of each split |
| `--copy` | Copy the images instead of hard-linking them |
| `--max-corner-ratio R` | Threshold of the `v=0` rule (default 3) |

## Conversion rules

| Aspect | Rule |
|---|---|
| Box | DAIR's `2d_box` (the visible part), as in the convention |
| Corners | The 4 base corners of the 3D cuboid, moved from the virtual-LiDAR frame to the camera with `virtuallidar_to_camera` and projected with `cam_K`. Front = local `+x` (the `rotation` direction); object's left = local `+y` |
| `v = 1` | Outside the image; every corner of occluded objects (`occluded_state > 0`); otherwise the corner farthest from the camera, hidden by the object itself |
| `v = 0` | Outside the image **and** farther than 3 × √(box area) from the box centre: slivers of vehicles cut by the border |
| `v = 2` | Everything else |
| Classes (`fine`) | Pedestrian → `person`; Car, Van, Truck, Bus → their own class; Cyclist → `bicycle`; Motorcyclist → `motorcycle` (the rider is part of the object). Barrowlist, Tricyclist and TrafficCone are dropped |
| Splits | train = official train (5,042). The official val (2,016) is split by id into two contiguous halves: `valid` (1,008) and `test` (1,008). Neighbouring, almost identical frames therefore stay on the same side |

The result has 118,147 objects in train, 18,736 in valid and 28,901 in test:
- 70 % of the corners are `v=2` and 30 % `v=1`;
- 7 % of the objects have a corner outside the image;
- 1.1 % have a corner with `v=0`.

The height, 3D position and calibration are not kept in the COCO files.
