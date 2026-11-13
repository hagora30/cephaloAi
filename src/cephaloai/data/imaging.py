from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

FloatArray = NDArray[np.floating[Any]]


@dataclass(frozen=True)
class Affine:
    """A 2-D affine map in homogeneous form: destination = matrix @ [x, y, 1]."""

    matrix: NDArray[np.float64]

    def apply(self, points: FloatArray) -> NDArray[np.float64]:
        pts = np.asarray(points, dtype=np.float64)
        linear = self.matrix[:2, :2]
        return np.asarray(pts @ linear.T + self.matrix[:2, 2], dtype=np.float64)

    def inverse(self) -> Affine:
        return Affine(np.asarray(np.linalg.inv(self.matrix), dtype=np.float64))

    def then(self, other: Affine) -> Affine:
        """The map that applies self first, then other."""
        return Affine(np.asarray(other.matrix @ self.matrix, dtype=np.float64))


def resize_affine(src_hw: tuple[int, int], dst_hw: tuple[int, int]) -> Affine:
    """Point mapping that matches PIL's resize: x' = (x + 0.5) * scale - 0.5."""
    sy, sx = dst_hw[0] / src_hw[0], dst_hw[1] / src_hw[1]
    matrix = np.array(
        [[sx, 0.0, 0.5 * sx - 0.5], [0.0, sy, 0.5 * sy - 0.5], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    return Affine(matrix)


def to_gray_uint8(image: Image.Image) -> NDArray[np.uint8]:
    """Any PIL image to 8-bit grayscale. 16-bit and float modes are rescaled, not clipped."""
    if image.mode in ("I", "I;16", "F"):
        data = np.asarray(image, dtype=np.float64)
        top = float(np.max(data))
        scaled = data * (255.0 / top) if top > 0 else data
        return np.asarray(np.clip(np.rint(scaled), 0, 255), dtype=np.uint8)
    return np.asarray(image.convert("L"), dtype=np.uint8)


def resize_gray(image: Image.Image, size_hw: tuple[int, int]) -> NDArray[np.uint8]:
    """Grayscale and resize to (H, W). PIL's bilinear resize low-pass filters when shrinking."""
    gray = Image.fromarray(to_gray_uint8(image))
    resized = gray.resize((size_hw[1], size_hw[0]), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


def normalize_intensity(image: NDArray[np.uint8]) -> NDArray[np.float32]:
    """Stretch to [0, 1] between the 1st and 99th percentile: robust across X-ray devices."""
    low, high = np.percentile(image, (1, 99))
    if high <= low:
        return np.zeros(image.shape, dtype=np.float32)
    scaled = (image.astype(np.float32) - np.float32(low)) / np.float32(high - low)
    return np.asarray(np.clip(scaled, 0.0, 1.0), dtype=np.float32)


def warp_image(image: NDArray[np.float32], affine: Affine) -> NDArray[np.float32]:
    """Warp a float image (same output size) so that content at p moves to affine.apply(p)."""
    height, width = image.shape
    to_edge = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])  # PIL: edge coords
    edge_matrix = to_edge @ affine.matrix @ np.linalg.inv(to_edge)
    inv = np.linalg.inv(edge_matrix)  # PIL wants the output -> input mapping
    coeffs = (inv[0, 0], inv[0, 1], inv[0, 2], inv[1, 0], inv[1, 1], inv[1, 2])
    warped = Image.fromarray(image).transform(
        (width, height),
        Image.Transform.AFFINE,
        coeffs,
        resample=Image.Resampling.BILINEAR,
        fillcolor=0,
    )
    return np.asarray(warped, dtype=np.float32)


def random_affine(
    rng: np.random.Generator,
    size_hw: tuple[int, int],
    max_rotation_deg: float = 10.0,
    scale_range: tuple[float, float] = (0.9, 1.1),
    max_shift_frac: float = 0.05,
) -> Affine:
    """Small random rotation, scale and shift about the image centre.

    No horizontal flip: lateral cephalograms have a fixed orientation (face on one side), and a
    flipped image would be an anatomy the model never sees at test time.
    """
    height, width = size_hw
    angle = math.radians(rng.uniform(-max_rotation_deg, max_rotation_deg))
    scale = rng.uniform(*scale_range)
    shift_x = rng.uniform(-max_shift_frac, max_shift_frac) * width
    shift_y = rng.uniform(-max_shift_frac, max_shift_frac) * height
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    cos, sin = math.cos(angle) * scale, math.sin(angle) * scale
    matrix = np.array(
        [
            [cos, -sin, cx - cos * cx + sin * cy + shift_x],
            [sin, cos, cy - sin * cx - cos * cy + shift_y],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return Affine(matrix)


def jitter_intensity(
    image: NDArray[np.float32],
    rng: np.random.Generator,
    gamma_range: tuple[float, float] = (0.8, 1.25),
    max_brightness: float = 0.1,
    noise_std: float = 0.01,
) -> NDArray[np.float32]:
    """Random gamma, brightness shift and Gaussian noise on a [0, 1] image."""
    gamma = rng.uniform(*gamma_range)
    out = np.power(image, gamma) + rng.uniform(-max_brightness, max_brightness)
    out = out + rng.normal(0.0, noise_std, size=image.shape)
    return np.asarray(np.clip(out, 0.0, 1.0), dtype=np.float32)
