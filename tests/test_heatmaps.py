import numpy as np
import pytest

from cephaloai.data.heatmaps import decode_heatmaps, gaussian_heatmaps


def test_peak_is_one_at_the_landmark_pixel() -> None:
    maps = gaussian_heatmaps(np.array([[10.0, 7.0]]), (32, 40), sigma=2.0)
    assert maps.shape == (1, 32, 40)
    assert maps.dtype == np.float32
    assert maps[0, 7, 10] == pytest.approx(1.0)
    assert np.max(maps) == pytest.approx(1.0)


def test_invalid_landmarks_get_empty_maps() -> None:
    points = np.array([[10.0, 7.0], [20.0, 9.0]])
    maps = gaussian_heatmaps(points, (32, 40), sigma=2.0, valid=np.array([True, False]))
    assert np.max(maps[0]) == pytest.approx(1.0)
    assert np.max(maps[1]) == 0.0


def test_decoding_recovers_subpixel_positions() -> None:
    rng = np.random.default_rng(0)
    points = rng.uniform([8.0, 8.0], [60.0, 50.0], size=(29, 2))
    maps = gaussian_heatmaps(points, (64, 72), sigma=2.5)
    decoded, confidence = decode_heatmaps(maps)
    assert decoded.shape == (29, 2)
    assert np.max(np.abs(decoded - points)) < 1e-2
    assert (confidence > 0.7).all()


def test_decoding_handles_batches() -> None:
    points = np.array([[10.3, 12.6], [30.1, 20.9]])
    maps = gaussian_heatmaps(points, (40, 48), sigma=2.0)
    decoded, confidence = decode_heatmaps(np.stack([maps, maps, maps]))
    assert decoded.shape == (3, 2, 2)
    assert confidence.shape == (3, 2)
    assert np.max(np.abs(decoded[2] - points)) < 1e-2


def test_border_and_noisy_maps_do_not_crash() -> None:
    maps = gaussian_heatmaps(np.array([[0.0, 5.0], [39.0, 31.0]]), (32, 40), sigma=2.0)
    decoded, _ = decode_heatmaps(maps)
    assert decoded[0, 0] == pytest.approx(0.0)  # border: argmax only, no refinement
    noise = np.random.default_rng(1).normal(size=(1, 32, 40))
    decode_heatmaps(noise)  # negative values must not raise
