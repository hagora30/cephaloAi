import numpy as np
import pytest

from cephaloai.metrics import mre, per_landmark_mre, radial_errors_mm, sdr, summarize


def test_radial_error_is_scaled_by_pixel_size() -> None:
    pred = np.array([[[3.0, 4.0]]])
    truth = np.array([[[0.0, 0.0]]])
    errors = radial_errors_mm(pred, truth, np.array([0.1]))
    assert errors.shape == (1, 1)
    assert errors[0, 0] == pytest.approx(0.5)  # 5 px * 0.1 mm


def test_pixel_size_is_applied_per_image() -> None:
    pred = np.array([[[1.0, 0.0]], [[1.0, 0.0]]])
    truth = np.zeros((2, 1, 2))
    errors = radial_errors_mm(pred, truth, np.array([0.1, 0.2]))
    assert errors[:, 0] == pytest.approx([0.1, 0.2])


def test_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="matching"):
        radial_errors_mm(np.zeros((1, 2, 2)), np.zeros((1, 3, 2)), np.array([0.1]))
    with pytest.raises(ValueError, match="pixel sizes"):
        radial_errors_mm(np.zeros((2, 1, 2)), np.zeros((2, 1, 2)), np.array([0.1]))


ERRORS = np.array([[1.0, 2.0], [3.0, 5.0]])


def test_mre_and_sdr_known_values() -> None:
    mean, std = mre(ERRORS)
    assert mean == pytest.approx(2.75)
    assert std == pytest.approx(float(np.std([1.0, 2.0, 3.0, 5.0])))
    rates = sdr(ERRORS)
    assert rates[2.0] == pytest.approx(50.0)  # 1 and 2 are <= 2 mm
    assert rates[4.0] == pytest.approx(75.0)


def test_mask_excludes_entries() -> None:
    mask = np.array([[True, True], [True, False]])
    assert mre(ERRORS, mask)[0] == pytest.approx(2.0)  # mean of 1, 2, 3
    assert sdr(ERRORS, mask=mask)[2.0] == pytest.approx(100.0 * 2 / 3)


def test_empty_selection_gives_nan_not_a_crash() -> None:
    mask = np.zeros(ERRORS.shape, dtype=bool)
    assert np.isnan(mre(ERRORS, mask)[0])
    assert np.isnan(sdr(ERRORS, mask=mask)[2.0])


def test_per_landmark_mre_marks_fully_masked_landmarks_nan() -> None:
    mask = np.array([[True, False], [True, False]])
    result = per_landmark_mre(ERRORS, mask)
    assert result[0] == pytest.approx(2.0)
    assert np.isnan(result[1])


def test_summarize_has_flat_loggable_keys() -> None:
    summary = summarize(ERRORS)
    assert set(summary) == {"mre", "std", "n", "sdr_2", "sdr_2.5", "sdr_3", "sdr_4"}
    assert summary["n"] == 4.0
