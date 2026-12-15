"""Draw the boxes and ground polygons of a COCO keypoints split, to review annotations by eye.

Usage:
    python check_annotations.py SPLIT_DIR OUTPUT_DIR [--limit N] [--grid 2]

SPLIT_DIR holds ``_annotations.coco.json`` and its images (Roboflow layout). For each image, the box is drawn in green
and the polygon in magenta. Corner 0 (``front_left``) is the larger dot, visible corners (``v=2``) are white and
estimated ones (``v=1``) black; each corner is labelled with its index. Images are saved in grids of ``grid x grid``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw


def draw_image(split_dir: Path, image: dict, annotations: list[dict]) -> Image.Image:
    """Return ``image`` with its annotations drawn."""
    canvas = Image.open(split_dir / image["file_name"]).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    for annotation in annotations:
        x, y, w, h = annotation["bbox"]
        draw.rectangle([x, y, x + w, y + h], outline=(0, 255, 0))
        keypoints = annotation["keypoints"]
        points = [(keypoints[i * 3], keypoints[i * 3 + 1]) for i in range(len(keypoints) // 3)]
        draw.polygon(points, outline=(255, 0, 255))
        for i, (px, py) in enumerate(points):
            radius = 5 if i == 0 else 3
            colour = (255, 255, 255) if keypoints[i * 3 + 2] == 2 else (0, 0, 0)
            draw.ellipse([px - radius, py - radius, px + radius, py + radius], fill=colour)
            draw.text((px + 4, py), str(i), fill=(255, 255, 0))
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("split_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--grid", type=int, default=2)
    args = parser.parse_args()

    data = json.loads((args.split_dir / "_annotations.coco.json").read_text(encoding="utf-8"))
    by_image: dict[int, list[dict]] = {}
    for annotation in data["annotations"]:
        by_image.setdefault(annotation["image_id"], []).append(annotation)
    images = data["images"][: args.limit]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    per_sheet = args.grid * args.grid
    for sheet_index, start in enumerate(range(0, len(images), per_sheet)):
        tiles = [draw_image(args.split_dir, image, by_image.get(image["id"], [])) for image in images[start : start + per_sheet]]
        width = max(tile.width for tile in tiles)
        height = max(tile.height for tile in tiles)
        sheet = Image.new("RGB", (width * args.grid, height * args.grid))
        for i, tile in enumerate(tiles):
            sheet.paste(tile, ((i % args.grid) * width, (i // args.grid) * height))
        sheet.save(args.output_dir / f"check_{sheet_index:03d}.jpg", quality=90)
    print(f"{len(images)} images -> {args.output_dir}")


if __name__ == "__main__":
    main()
