from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from cephaloai.data.imaging import Affine, resize_affine

FloatArray = NDArray[np.floating[Any]]


def stride_affine(stride: int) -> Affine:
    """Heatmap coordinates -> network-input coordinates."""
    shift = (stride - 1) / 2.0
    matrix = np.array(
        [[stride, 0.0, shift], [0.0, stride, shift], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    return Affine(matrix)


def original_to_heatmap(
    points: FloatArray,
    src_hw: tuple[int, int],
    input_hw: tuple[int, int],
    stride: int,
    augment: Affine | None = None,
) -> NDArray[np.float64]:
    """Ground-truth landmarks (original pixels) -> heatmap coordinates (resize, augment, stride)."""
    to_input = resize_affine(src_hw, input_hw)
    if augment is not None:
        to_input = to_input.then(augment)
    return to_input.then(stride_affine(stride).inverse()).apply(points)


def heatmap_to_original(
    points: FloatArray,
    src_hw: tuple[int, int],
    input_hw: tuple[int, int],
    stride: int,
) -> NDArray[np.float64]:
    """Predicted heatmap coordinates -> original image pixels (for metrics in millimetres)."""
    return stride_affine(stride).then(resize_affine(src_hw, input_hw).inverse()).apply(points)
