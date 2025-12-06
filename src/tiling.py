# tiling.py

from typing import List, Tuple
import cv2
import numpy as np


def generate_tiles(image: np.ndarray,
                   tile_size: int = 640,
                   overlap: float = 0.2):
    """
    Yield (tile_image, (x, y, w, h)) in original image coordinates.

    overlap: fraction overlap between tiles (0.0–0.9)
    """
    assert 0.0 <= overlap < 1.0
    h, w = image.shape[:2]
    stride = int(tile_size * (1.0 - overlap))
    stride = max(1, stride)

    for y in range(0, max(h - tile_size + 1, 1), stride):
        for x in range(0, max(w - tile_size + 1, 1), stride):
            tile = image[y:y + tile_size, x:x + tile_size]
            th, tw = tile.shape[:2]

            # pad near borders
            if th < tile_size or tw < tile_size:
                pad_y = tile_size - th
                pad_x = tile_size - tw
                tile = cv2.copyMakeBorder(
                    tile,
                    0, pad_y,
                    0, pad_x,
                    borderType=cv2.BORDER_CONSTANT,
                    value=0
                )

            yield tile, (x, y, tile_size, tile_size)
