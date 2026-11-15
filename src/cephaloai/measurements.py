from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cephaloai.data.aariz import LANDMARK_SYMBOLS
from cephaloai.geometry import angle_at, angle_between, signed_distance_to_line


@dataclass(frozen=True)
class Measurement:
    name: str
    value: float | None  # None when undefined (degenerate geometry) or when mm are unknown
    unit: str
    definition: str


def _round(value: float, unit: str) -> float | None:
    if not np.isfinite(value):
        return None
    return round(float(value), 2 if unit == "mm" else 1)


def measure(points: NDArray[np.float64], pixel_size_mm: float | None) -> list[Measurement]:
    """points: (29, 2) landmark positions in image pixels, in LANDMARK_SYMBOLS order."""
    p = {symbol: points[i] for i, symbol in enumerate(LANDMARK_SYMBOLS)}
    forward = 1.0 if p["Pn"][0] >= p["S"][0] else -1.0  # which way the face looks

    def vec(a: str, b: str) -> NDArray[np.float64]:
        return np.asarray(p[b] - p[a], dtype=np.float64)

    def deg(name: str, value: float, definition: str) -> Measurement:
        return Measurement(name, _round(value, "deg"), "deg", definition)

    def mm(name: str, pixels: float, definition: str) -> Measurement:
        if pixel_size_mm is None:
            return Measurement(name, None, "mm", definition + " (pixel size unknown)")
        return Measurement(name, _round(pixels * pixel_size_mm, "mm"), "mm", definition)

    sna = angle_at(p["N"], p["S"], p["A"])
    snb = angle_at(p["N"], p["S"], p["B"])
    sn, pp, mp = vec("S", "N"), vec("PNS", "ANS"), vec("Go", "Me")
    upper, lower = vec("UIT", "UIA"), vec("LIT", "LIA")
    e_line = (p["Pn"], p["Pog`"])
    return [
        deg("SNA", sna, "angle S-N-A at nasion"),
        deg("SNB", snb, "angle S-N-B at nasion"),
        deg("ANB", sna - snb, "SNA minus SNB"),
        deg("SN-MP", angle_between(sn, mp), "SN line vs mandibular plane Go-Me"),
        deg("PP-MP", angle_between(pp, mp), "palatal plane PNS-ANS vs mandibular plane Go-Me"),
        deg("U1-SN", angle_between(sn, upper), "SN line vs upper incisor axis (tip to apex)"),
        deg("U1-PP", angle_between(pp, upper), "palatal plane vs upper incisor axis (tip to apex)"),
        deg("IMPA", angle_between(mp, lower), "mandibular plane vs lower incisor axis (tip-apex)"),
        deg("Interincisal", angle_between(upper, lower), "upper vs lower incisor axis"),
        deg(
            "Nasolabial (approx.)",
            angle_at(p["Sn"], p["Pn"], p["Ls"]),
            "angle Pn-Sn-Ls at subnasale; pronasale stands in for the unannotated columella point",
        ),
        mm(
            "Ls to E-line",
            signed_distance_to_line(p["Ls"], *e_line, forward),
            "upper lip to line Pn-Pog' (positive = in front of the line)",
        ),
        mm(
            "Li to E-line",
            signed_distance_to_line(p["Li"], *e_line, forward),
            "lower lip to line Pn-Pog' (positive = in front of the line)",
        ),
        mm("S-N length", float(np.linalg.norm(sn)), "distance sella to nasion"),
        mm("Go-Me length", float(np.linalg.norm(mp)), "distance gonion to menton"),
        mm("ANS-Me height", float(np.linalg.norm(vec("ANS", "Me"))), "distance ANS to menton"),
    ]


def measurement_dicts(measurements: list[Measurement]) -> list[dict[str, Any]]:
    return [asdict(m) for m in measurements]
