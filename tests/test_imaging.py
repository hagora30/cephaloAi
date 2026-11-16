import numpy as np
import pytest
from numpy.typing import NDArray
from PIL import Image

from cephaloai.data.imaging import (
    Affine,
    jitter_intensity,
    normalize_intensity,
    random_affine,
    resize_affine,
    resize_gray,
    to_gray_uint8,
    warp_image,
)


def _blob(
    shape_hw: tuple[int, int], cx: float, cy: float, sigma: float = 2.5
) -> NDArray[np.float32]:
    ys, xs = np.mgrid[0 : shape_hw[0], 0 : shape_hw[1]]
    return np.asarray(
        np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma**2)),
        dtype=np.float32,
    )


def _centroid(image: NDArray[np.float32]) -> tuple[float, float]:
    ys, xs = np.mgrid[0 : image.shape[0], 0 : image.shape[1]]
    total = float(image.sum())
    return float((xs * image).sum() / total), float((ys * image).sum() / total)


def test_resize_keeps_image_and_landmark_aligned() -> None:
    src, dst = (120, 160), (60, 100)
    blob = _blob(src, 70.4, 45.7, sigma=4.0)
    image = Image.fromarray((blob * 255).astype(np.uint8))
    resized = resize_gray(image, dst).astype(np.float32)
    expected = resize_affine(src, dst).apply(np.array([[70.4, 45.7]]))[0]
    cx, cy = _centroid(resized)
    assert (cx, cy) == pytest.approx(tuple(expected), abs=0.15)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_warp_keeps_image_and_landmark_aligned(seed: int) -> None:
    shape = (96, 128)
    rng = np.random.default_rng(seed)
    affine = random_affine(rng, shape, max_rotation_deg=15.0, scale_range=(0.85, 1.15))
    blob = _blob(shape, 70.3, 50.7)
    expected = affine.apply(np.array([[70.3, 50.7]]))[0]
    cx, cy = _centroid(warp_image(blob, affine))
    assert (cx, cy) == pytest.approx(tuple(expected), abs=0.15)


def test_affine_inverse_and_composition() -> None:
    rng = np.random.default_rng(3)
    first = random_affine(rng, (80, 100))
    second = resize_affine((80, 100), (40, 50))
    points = np.array([[10.0, 20.0], [55.5, 31.2]])
    combined = first.then(second)
    assert combined.apply(points) == pytest.approx(second.apply(first.apply(points)))
    assert first.inverse().apply(first.apply(points)) == pytest.approx(points)
    assert Affine(np.eye(3)).apply(points) == pytest.approx(points)


def test_random_affine_is_reproducible_for_a_seed() -> None:
    a = random_affine(np.random.default_rng(7), (80, 100))
    b = random_affine(np.random.default_rng(7), (80, 100))
    assert (a.matrix == b.matrix).all()


def test_normalization_stretches_to_unit_range() -> None:
    image = np.linspace(20, 200, 10_000, dtype=np.float64).reshape(100, 100).astype(np.uint8)
    out = normalize_intensity(image)
    assert out.dtype == np.float32
    assert np.min(out) == 0.0
    assert np.max(out) == 1.0


def test_constant_image_normalizes_to_zeros() -> None:
    assert np.max(normalize_intensity(np.full((8, 8), 77, dtype=np.uint8))) == 0.0


def test_sixteen_bit_images_are_rescaled_not_clipped() -> None:
    data = np.linspace(0, 40000, 64, dtype=np.uint16).reshape(8, 8)
    gray = to_gray_uint8(Image.fromarray(data))
    assert gray.dtype == np.uint8
    assert np.max(gray) == 255
    assert np.min(gray) == 0


def test_jitter_stays_in_unit_range() -> None:
    image = np.random.default_rng(0).uniform(size=(32, 32)).astype(np.float32)
    out = jitter_intensity(image, np.random.default_rng(1))
    assert out.dtype == np.float32
    assert np.min(out) >= 0.0
    assert np.max(out) <= 1.0
