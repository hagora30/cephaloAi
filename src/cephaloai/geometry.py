from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.floating[Any]]


def angle_between(v1: FloatArray, v2: FloatArray) -> float:
    """Angle in degrees (0..180) between two vectors; NaN if either has zero length."""
    n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
    if n1 == 0.0 or n2 == 0.0:
        return float("nan")
    cosine = float(np.dot(v1, v2)) / (n1 * n2)
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def angle_at(vertex: FloatArray, a: FloatArray, b: FloatArray) -> float:
    """Angle at `vertex` between the rays towards a and b, in degrees."""
    return angle_between(a - vertex, b - vertex)


def signed_distance_to_line(
    point: FloatArray, a: FloatArray, b: FloatArray, forward: float
) -> float:
    """Perpendicular distance (pixels) from point to the line through a and b.

    Positive when the point lies on the anterior side of the line, where `forward` is +1 if the
    face looks towards +x and -1 if it looks towards -x. NaN if a and b coincide.
    """
    direction = b - a
    length = float(np.linalg.norm(direction))
    if length == 0.0:
        return float("nan")
    normal = np.array([direction[1], -direction[0]]) / length
    if normal[0] * forward < 0:
        normal = -normal
    return float(np.dot(point - a, normal))
