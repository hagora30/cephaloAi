import numpy as np

from cephaloai.data.aariz import LANDMARK_SYMBOLS
from cephaloai.measurements import Measurement
from cephaloai.tracing import render_tracing


def _spread_points() -> np.ndarray:
    """29 distinct points on a grid, away from the top-left measurement panel."""
    pts = np.zeros((29, 2))
    for i in range(29):
        pts[i] = (120 + (i % 6) * 60, 160 + (i // 6) * 50)
    return pts


def test_dots_are_coloured_by_tissue_type_and_image_size_is_preserved() -> None:
    background = np.full((400, 500), 128, dtype=np.uint8)
    points = _spread_points()
    canvas = np.asarray(render_tracing(background, points, []))
    assert canvas.shape == (400, 500, 3)
    pn = points[LANDMARK_SYMBOLS.index("Pn")].astype(int)
    s = points[LANDMARK_SYMBOLS.index("S")].astype(int)
    assert tuple(canvas[pn[1], pn[0]]) == (80, 255, 120)  # soft-tissue landmark: green
    assert tuple(canvas[s[1], s[0]]) == (255, 70, 70)  # hard-tissue landmark: red


def test_reference_lines_are_drawn_between_landmarks() -> None:
    background = np.zeros((400, 500), dtype=np.uint8)
    points = np.full((29, 2), (400.0, 350.0))  # park every landmark in one corner...
    points[LANDMARK_SYMBOLS.index("S")] = (100, 150)  # ...except the ends of the SN line
    points[LANDMARK_SYMBOLS.index("N")] = (300, 150)
    canvas = np.asarray(render_tracing(background, points, []))
    assert tuple(canvas[150, 200]) == (255, 160, 40)  # midpoint of the orange S-N line


def test_measurement_panel_darkens_the_corner_and_none_values_are_skipped() -> None:
    background = np.full((400, 500), 200, dtype=np.uint8)
    measurements = [Measurement("SNA", 82.0, "deg", "d"), Measurement("X", None, "mm", "d")]
    with_panel = np.asarray(render_tracing(background, _spread_points(), measurements))
    without = np.asarray(render_tracing(background, _spread_points(), []))
    assert with_panel[2, 2].sum() < without[2, 2].sum()  # dark panel behind the text
    assert (with_panel[395:, 490:] == without[395:, 490:]).all()  # far corner untouched


def test_notice_is_drawn_as_a_red_banner_above_the_caption() -> None:
    background = np.full((400, 500), 200, dtype=np.uint8)
    with_notice = render_tracing(background, _spread_points(), [], notice="Check the pixel size.")
    plain = render_tracing(background, _spread_points(), [])
    r, g, b = np.asarray(with_notice)[360, 3]
    assert r > 150
    assert g < 80
    assert b < 80
    assert tuple(np.asarray(plain)[360, 3]) == (200, 200, 200)
