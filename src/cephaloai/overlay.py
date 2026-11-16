from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw


def draw_comparison(
    image: NDArray[np.uint8],
    truth_xy: NDArray[np.float64],
    predicted_xy: NDArray[np.float64],
    radius: int = 5,
) -> Image.Image:
    """Green circle = ground truth, red cross = prediction, yellow line = the error."""
    canvas = Image.fromarray(image).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    for (tx, ty), (px, py) in zip(truth_xy, predicted_xy, strict=True):
        draw.line((tx, ty, px, py), fill=(255, 220, 0), width=1)
        draw.ellipse((tx - radius, ty - radius, tx + radius, ty + radius), outline=(60, 255, 60))
        draw.line((px - radius, py - radius, px + radius, py + radius), fill=(255, 60, 60))
        draw.line((px - radius, py + radius, px + radius, py - radius), fill=(255, 60, 60))
    return canvas
