import numpy as np
import pytest

from cephaloai.data.heatmaps import decode_heatmaps
from cephaloai.data.imaging import random_affine, resize_affine
from cephaloai.data.records import Record
from cephaloai.data.sample import SampleConfig, make_sample
from cephaloai.data.targets import heatmap_to_original, original_to_heatmap, stride_affine


def _record(contested_first: bool = False) -> Record:
    rng = np.random.default_rng(0)
    contested = np.zeros(29, dtype=bool)
    contested[0] = contested_first
    return Record(
        index=0,
        ceph_id="x",
        split="train",
        image_path="x.png",
        width=200,
        height=160,
        machine="m",
        pixel_size_mm=0.1,
        landmarks=rng.uniform([40.0, 30.0], [160.0, 120.0], size=(29, 2)),
        contested=contested,
    )


def test_heatmap_pixel_centre_is_between_input_pixels() -> None:
    # heatmap pixel (0, 0) covers input pixels 0..3, whose centre is 1.5
    assert stride_affine(4).apply(np.array([[0.0, 0.0]]))[0] == pytest.approx([1.5, 1.5])


def test_original_to_heatmap_and_back_is_the_identity() -> None:
    points = np.array([[10.0, 20.0], [150.5, 99.25]])
    src, inp = (160, 200), (128, 128)
    back = heatmap_to_original(original_to_heatmap(points, src, inp, 4), src, inp, 4)
    assert back == pytest.approx(points)


def test_sample_shapes_and_dtypes() -> None:
    cached = np.random.default_rng(1).integers(0, 255, (128, 128), dtype=np.uint8)
    image, heatmaps, weights = make_sample(
        _record(), cached, SampleConfig(), np.random.default_rng(0)
    )
    assert image.shape == (128, 128)
    assert image.dtype == np.float32
    assert heatmaps.shape == (29, 32, 32)
    assert heatmaps.dtype == np.float32
    assert weights.shape == (29,)
    assert weights.dtype == np.float32
    assert (weights == 1.0).all()


def test_decoded_heatmaps_land_on_the_ground_truth() -> None:
    record = _record()
    cached = np.zeros((128, 128), dtype=np.uint8)
    _, heatmaps, _ = make_sample(record, cached, SampleConfig(), np.random.default_rng(0))
    decoded, _ = decode_heatmaps(heatmaps)
    recovered = heatmap_to_original(decoded, (160, 200), (128, 128), 4)
    errors_px = np.linalg.norm(recovered - record.landmarks, axis=1)
    assert (errors_px < 0.05).all()  # sub-pixel round trip through the whole pipeline


def test_contested_landmarks_have_empty_maps_and_zero_weight() -> None:
    cached = np.zeros((128, 128), dtype=np.uint8)
    _, heatmaps, weights = make_sample(
        _record(contested_first=True), cached, SampleConfig(), np.random.default_rng(0)
    )
    assert not heatmaps[0].any()
    assert weights[0] == 0.0
    assert (weights[1:] == 1.0).all()


def test_augmentation_moves_targets_with_the_image() -> None:
    record = _record()
    cached = np.zeros((128, 128), dtype=np.uint8)
    config = SampleConfig(augment=True)
    _, heatmaps, _ = make_sample(record, cached, config, np.random.default_rng(5))
    affine = random_affine(np.random.default_rng(5), (128, 128))  # same first draw
    expected_input = resize_affine((160, 200), (128, 128)).then(affine).apply(record.landmarks)
    decoded, _ = decode_heatmaps(heatmaps)
    in_input_space = stride_affine(4).apply(decoded)
    inside = (expected_input > 8).all(axis=1) & (expected_input < 120).all(axis=1)
    assert inside.any()
    assert (np.abs(in_input_space - expected_input)[inside] < 0.05).all()
