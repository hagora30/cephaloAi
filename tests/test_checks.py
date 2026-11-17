from cephaloai.checks import plausibility_warnings
from cephaloai.measurements import Measurement


def _sn(value: float | None) -> list[Measurement]:
    return [Measurement("S-N length", value, "mm", "d")]


def test_missing_pixel_size_is_explained_not_guessed() -> None:
    warnings = plausibility_warnings(2000, 2400, None, [])
    assert len(warnings) == 1
    assert "pixel_size_mm was not provided" in warnings[0]


def test_plausible_input_has_no_warnings() -> None:
    assert plausibility_warnings(2000, 2400, 0.1, _sn(68.0)) == []


def test_wrong_pixel_size_is_flagged_through_the_field_of_view() -> None:
    # a 700 px wide image at 0.1 mm spans only 70 mm: the situation seen with the demo scans
    warnings = plausibility_warnings(700, 730, 0.1, _sn(23.0))
    assert len(warnings) == 2
    assert "spans 73 mm" in warnings[0]
    assert "S-N length is 23 mm" in warnings[1]


def test_undefined_sella_nasion_length_adds_no_warning() -> None:
    assert plausibility_warnings(2000, 2400, 0.1, _sn(None)) == []
