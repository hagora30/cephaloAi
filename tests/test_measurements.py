import math

import numpy as np
import pytest

from cephaloai.data.aariz import LANDMARK_SYMBOLS
from cephaloai.geometry import angle_at, angle_between, signed_distance_to_line
from cephaloai.measurements import Measurement, measure, measurement_dicts


def _points(**named: tuple[float, float]) -> np.ndarray:
    """All landmarks at the origin except the named ones (symbols with a backtick use `_st`)."""
    pts = np.zeros((29, 2))
    for key, value in named.items():
        pts[LANDMARK_SYMBOLS.index(key.replace("_st", "`"))] = value
    return pts


def _value(measurements: list[Measurement], name: str) -> float | None:
    return next(m.value for m in measurements if m.name == name)


def test_angle_helpers() -> None:
    assert angle_between(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(90.0)
    assert angle_between(np.array([1.0, 0.0]), np.array([-1.0, 0.0])) == pytest.approx(180.0)
    assert math.isnan(angle_between(np.zeros(2), np.array([1.0, 0.0])))
    vertex, a, b = np.array([1.0, 1.0]), np.array([2.0, 1.0]), np.array([1.0, 3.0])
    assert angle_at(vertex, a, b) == pytest.approx(90.0)


def test_signed_distance_is_positive_towards_the_front_of_the_face() -> None:
    a, b = np.array([100.0, 0.0]), np.array([100.0, 300.0])  # a vertical line
    front, behind = np.array([110.0, 100.0]), np.array([90.0, 100.0])
    assert signed_distance_to_line(front, a, b, forward=1.0) == pytest.approx(10.0)
    assert signed_distance_to_line(behind, a, b, forward=1.0) == pytest.approx(-10.0)
    assert signed_distance_to_line(front, a, b, forward=-1.0) == pytest.approx(-10.0)
    assert math.isnan(signed_distance_to_line(front, a, a, forward=1.0))


def test_sna_snb_anb_at_nasion() -> None:
    n = np.array([100.0, 0.0])
    a = n + 100 * np.array([-math.cos(math.radians(82)), math.sin(math.radians(82))])
    b = n + 200 * np.array([-math.cos(math.radians(78)), math.sin(math.radians(78))])
    result = measure(_points(S=(0, 0), N=tuple(n), A=tuple(a), B=tuple(b)), 0.1)
    assert _value(result, "SNA") == pytest.approx(82.0, abs=0.05)
    assert _value(result, "SNB") == pytest.approx(78.0, abs=0.05)
    assert _value(result, "ANB") == pytest.approx(4.0, abs=0.1)


def test_plane_and_incisor_angles() -> None:
    mp = (100 * math.cos(math.radians(32)), 100 * math.sin(math.radians(32)))
    upper_tip_to_apex = (50 * math.cos(math.radians(100)), 50 * math.sin(math.radians(100)))
    points = _points(
        S=(0, 0),
        N=(100, 0),
        Go=(0, 0),
        Me=mp,
        UIT=(0, 0),
        UIA=upper_tip_to_apex,
        LIT=(0, 0),
        LIA=(-upper_tip_to_apex[0], -upper_tip_to_apex[1]),
    )
    result = measure(points, 0.1)
    assert _value(result, "SN-MP") == pytest.approx(32.0, abs=0.05)
    assert _value(result, "U1-SN") == pytest.approx(100.0, abs=0.05)
    assert _value(result, "Interincisal") == pytest.approx(180.0, abs=0.05)


def test_lengths_scale_with_pixel_size_and_are_unknown_without_it() -> None:
    points = _points(Go=(0, 0), Me=(300, 400))
    assert _value(measure(points, 0.1), "Go-Me length") == pytest.approx(50.0)
    assert _value(measure(points, None), "Go-Me length") is None


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_lip_to_e_line_is_the_same_for_faces_looking_either_way(sign: float) -> None:
    points = _points(
        S=(0, 0),
        Pn=(sign * 100, 0),
        Pog_st=(sign * 100, 300),
        Ls=(sign * 90, 100),  # 10 px behind the line
        Li=(sign * 110, 200),  # 10 px in front of the line
    )
    result = measure(points, 0.1)
    assert _value(result, "Ls to E-line") == pytest.approx(-1.0)
    assert _value(result, "Li to E-line") == pytest.approx(1.0)


def test_degenerate_geometry_gives_none_not_an_exception() -> None:
    result = measure(np.zeros((29, 2)), 0.1)
    assert len(result) == 15
    assert all(m.value is None for m in result if m.unit == "deg")
    dicts = measurement_dicts(result)
    assert set(dicts[0]) == {"name", "value", "unit", "definition"}
