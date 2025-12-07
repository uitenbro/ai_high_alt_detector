# make_xview_tiles.py

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
from PIL import Image
from tqdm import tqdm

from src.tiling import generate_tiles
from src.geojson_utils import load_xview_geojson, build_annotation_index


def bbox_center(bbox: Tuple[float, float, float, float]) -> Tuple[float, float]:
    xmin, ymin, xmax, ymax = bbox
    return (0.5 * (xmin + xmax), 0.5 * (ymin + ymax))


def assign_boxes_to_tile(
    boxes: List[Dict[str, Any]],
    tile_rect: Tuple[int, int, int, int]
) -> List[Dict[str, Any]]:
    """
    Assign global bboxes to a tile if their center lies inside the tile.
    Convert bbox coords to tile-local coordinates.
    tile_rect: (tx, ty, tw, th) in global coords.
    """
    tx, ty, tw, th = tile_rect
    assigned = []

    for ann in boxes:
        class_id = ann["class_id"]
        xmin, ymin, xmax, ymax = ann["bbox"]
        cx, cy = bbox_center((xmin, ymin, xmax, ymax))

        if (tx <= cx < tx + tw) and (ty <= cy < ty + th):
            # convert to tile-local
            local_xmin = max(0.0, xmin - tx)
            local_ymin = max(0.0, ymin - ty)
            local_xmax = min(float(tw), xmax - tx)
            local_ymax = min(float(th), ymax - ty)

            if local_xmax <= local_xmin or local_ymax <= local_ymin:
                continue

            assigned.append({
                "class_id": class_id,
                "bbox": [local_xmin, local_ymin, local_xmax, local_ymax]
            })

    return assigned


def ensure_dirs(root: Path):
    for split in ["train", "val", "test"]:
        (root / split / "images").mkdir(parents=True, exist_ok=True)
        (root / split / "labels").mkdir(parents=True, exist_ok=True)


def choose_split(train_ratio: float, val_ratio: float) -> str:
    r = random.random()
    if r < train_ratio:
        return "train"
    elif r < train_ratio + val_ratio:
        return "val"
    else:
        return "test"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset_root",
        type=str,
        default="datasets/xview",
        help="Root folder containing train_images and xView_train.geojson"
    )
    parser.add_argument(
        "--tile_size",
        type=int,
        default=512
    )
    parser.add_argument(
        "--overlap",
        type=float,
        default=0.3
    )
    parser.add_argument(
        "--train_ratio",
        type=float,
        default=0.8
    )
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.1
    )
    parser.add_argument(
        "--min_objects",
        type=int,
        default=0, # set --min_objects 1. It does exactly what our filter_records.py script does, but cleaner
        help="Minimum number of objects per tile; 0 keeps all tiles"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )
    args = parser.parse_args()

    random.seed(args.seed)

    dataset_root = Path(args.dataset_root)
    images_dir = dataset_root / "train_images" / "train_images"
    geojson_path = dataset_root / "train_labels" / "xView_train.geojson"
    tiles_root = dataset_root / "processed" / "tiles"

    assert images_dir.exists(), f"Missing {images_dir}"
    assert geojson_path.exists(), f"Missing {geojson_path}"

    tiles_root.mkdir(parents=True, exist_ok=True)
    ensure_dirs(tiles_root)

    print(f"Loading GeoJSON: {geojson_path}")
    features = load_xview_geojson(str(geojson_path))
    ann_index = build_annotation_index(features)

    # List all image files
    image_paths = sorted(
        [p for p in images_dir.glob("*.tif")] +
        [p for p in images_dir.glob("*.tiff")] +
        [p for p in images_dir.glob("*.png")] +
        [p for p in images_dir.glob("*.jpg")]
    )

    tile_id = 0

    for img_path in tqdm(image_paths, desc="Tiling images"):
        image_id = img_path.name
        # Some xView releases use no extension in image_id; normalize if needed.
        anns = ann_index.get(image_id, [])
        if not anns:
            # Try without extension
            anns = ann_index.get(img_path.stem, [])

        # Load image via Pillow to handle TIFF
        pil_img = Image.open(img_path).convert("RGB")
        img = np.array(pil_img)  # HWC, uint8

        for tile_img, tile_rect in generate_tiles(
            img, tile_size=args.tile_size, overlap=args.overlap
        ):
            tile_boxes = assign_boxes_to_tile(anns, tile_rect)
            if len(tile_boxes) < args.min_objects:
                continue

            split = choose_split(args.train_ratio, args.val_ratio)

            tile_filename = f"{tile_id:08d}.png"
            label_filename = f"{tile_id:08d}.json"

            img_out_path = tiles_root / split / "images" / tile_filename
            lbl_out_path = tiles_root / split / "labels" / label_filename

            # Save image
            Image.fromarray(tile_img).save(img_out_path)

            # Save labels
            label_data = {
                "image_filename": tile_filename,
                "image_id": image_id,
                "tile_rect": {
                    "x": tile_rect[0],
                    "y": tile_rect[1],
                    "w": tile_rect[2],
                    "h": tile_rect[3],
                },
                "boxes": tile_boxes
            }

            with open(lbl_out_path, "w") as f:
                json.dump(label_data, f)

            tile_id += 1

    print(f"Done. Generated {tile_id} tiles.")


if __name__ == "__main__":
    main()
