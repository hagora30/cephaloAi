from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.floating[Any]]
BoolArray = NDArray[np.bool_]

# Success-detection-rate thresholds (mm) used by the Aariz and ISBI benchmarks.
SDR_THRESHOLDS_MM = (2.0, 2.5, 3.0, 4.0)


def radial_errors_mm(pred: FloatArray, truth: FloatArray, pixel_size_mm: FloatArray) -> FloatArray:
    """Euclidean distance in mm between predicted and true landmarks.

    pred and truth have shape (N, L, 2): (x, y) in ORIGINAL image pixels. pixel_size_mm has shape
    (N,). Returns an (N, L) array. Errors must be measured in the original image space, never in
    the resized network space, or the millimetres would be wrong.
    """
    if pred.shape != truth.shape or pred.ndim != 3 or pred.shape[-1] != 2:
        raise ValueError(f"expected matching (N, L, 2) arrays, got {pred.shape} and {truth.shape}")
    pixel = np.asarray(pixel_size_mm, dtype=np.float64).reshape(-1, 1)
    if pixel.shape[0] != pred.shape[0]:
        raise ValueError(f"{pixel.shape[0]} pixel sizes for {pred.shape[0]} images")
    return np.asarray(np.linalg.norm(pred - truth, axis=-1) * pixel, dtype=np.float64)


def _selected(errors: FloatArray, mask: BoolArray | None) -> FloatArray:
    """Flatten the errors to a 1-D array, keeping only entries where mask is True."""
    if mask is None:
        return errors.reshape(-1)
    if mask.shape != errors.shape:
        raise ValueError(f"mask shape {mask.shape} does not match errors {errors.shape}")
    return errors[mask]


def mre(errors: FloatArray, mask: BoolArray | None = None) -> tuple[float, float]:
    """Mean radial error and its standard deviation (mm). mask=True entries are included."""
    values = _selected(errors, mask)
    if values.size == 0:
        return float("nan"), float("nan")
    return float(values.mean()), float(values.std())


def sdr(
    errors: FloatArray,
    thresholds: tuple[float, ...] = SDR_THRESHOLDS_MM,
    mask: BoolArray | None = None,
) -> dict[float, float]:
    """Successful detection rate: percentage of landmarks with error <= each threshold."""
    values = _selected(errors, mask)
    if values.size == 0:
        return {t: float("nan") for t in thresholds}
    return {t: float(100.0 * np.mean(values <= t)) for t in thresholds}


def per_landmark_mre(errors: FloatArray, mask: BoolArray | None = None) -> FloatArray:
    """Mean error per landmark, shape (L,). NaN where every sample of a landmark is masked."""
    keep = np.ones(errors.shape, dtype=bool) if mask is None else mask
    counts = keep.sum(axis=0)
    totals = np.where(keep, errors, 0.0).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.asarray(np.where(counts > 0, totals / counts, np.nan), dtype=np.float64)


def summarize(
    errors: FloatArray,
    mask: BoolArray | None = None,
    thresholds: tuple[float, ...] = SDR_THRESHOLDS_MM,
) -> dict[str, float]:
    """Flat dict suitable for logging: mre, std, n and sdr_<threshold>."""
    mean, std = mre(errors, mask)
    result = {"mre": mean, "std": std, "n": float(_selected(errors, mask).size)}
    for threshold, rate in sdr(errors, thresholds, mask).items():
        result[f"sdr_{threshold:g}"] = rate
    return result
