from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.floating[Any]]
BoolArray = NDArray[np.bool_]


def gaussian_heatmaps(
    points: FloatArray,
    size_hw: tuple[int, int],
    sigma: float,
    valid: BoolArray | None = None,
) -> NDArray[np.float32]:
    """One Gaussian per landmark: points (L, 2) as (x, y) -> heatmaps (L, H, W), peak 1.0.

    Landmarks with valid=False (for example contested ones) get an all-zero map. The training loss
    must also mask them, otherwise the network would be taught "there is nothing here".
    """
    height, width = size_hw
    ys = np.arange(height, dtype=np.float64)[None, :, None]
    xs = np.arange(width, dtype=np.float64)[None, None, :]
    px = np.asarray(points, dtype=np.float64)[:, 0][:, None, None]
    py = np.asarray(points, dtype=np.float64)[:, 1][:, None, None]
    maps = np.exp(-((xs - px) ** 2 + (ys - py) ** 2) / (2.0 * sigma**2))
    if valid is not None:
        maps[~valid] = 0.0
    return maps.astype(np.float32)


def _quarter_pixel(m: FloatArray, x: int, y: int) -> tuple[float, float]:
    """Cheap fallback: argmax shifted a quarter pixel towards the larger neighbour."""
    dx = 0.25 * float(np.sign(m[y, x + 1] - m[y, x - 1]))
    dy = 0.25 * float(np.sign(m[y + 1, x] - m[y - 1, x]))
    return x + dx, y + dy


def _refine(m: FloatArray, x: int, y: int) -> tuple[float, float]:
    """Sub-pixel peak: a Gaussian is exactly quadratic in log space, so fit a parabola there."""
    height, width = m.shape
    if not (0 < x < width - 1 and 0 < y < height - 1):
        return float(x), float(y)
    patch = np.log(np.maximum(m[y - 1 : y + 2, x - 1 : x + 2], 1e-10))
    gx = (patch[1, 2] - patch[1, 0]) / 2.0
    gy = (patch[2, 1] - patch[0, 1]) / 2.0
    hxx = patch[1, 2] - 2.0 * patch[1, 1] + patch[1, 0]
    hyy = patch[2, 1] - 2.0 * patch[1, 1] + patch[0, 1]
    hxy = (patch[2, 2] - patch[2, 0] - patch[0, 2] + patch[0, 0]) / 4.0
    det = hxx * hyy - hxy * hxy
    if hxx >= 0.0 or det <= 0.0:  # not a proper maximum: noisy prediction
        return _quarter_pixel(m, x, y)
    dx = -(hyy * gx - hxy * gy) / det
    dy = -(-hxy * gx + hxx * gy) / det
    if abs(dx) > 1.0 or abs(dy) > 1.0:
        return _quarter_pixel(m, x, y)
    return float(x + dx), float(y + dy)


def decode_heatmaps(heatmaps: FloatArray) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Heatmaps (..., L, H, W) -> points (..., L, 2) as (x, y) and peak confidence (..., L)."""
    lead = heatmaps.shape[:-2]
    height, width = heatmaps.shape[-2:]
    flat = np.asarray(heatmaps, dtype=np.float64).reshape(-1, height, width)
    points = np.zeros((flat.shape[0], 2), dtype=np.float64)
    confidence = np.zeros(flat.shape[0], dtype=np.float64)
    for i, m in enumerate(flat):
        y, x = np.unravel_index(int(np.argmax(m)), m.shape)
        confidence[i] = m[y, x]
        points[i] = _refine(m, int(x), int(y))
    return points.reshape(*lead, 2), confidence.reshape(lead)
