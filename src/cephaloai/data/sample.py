from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cephaloai.data.heatmaps import gaussian_heatmaps
from cephaloai.data.imaging import jitter_intensity, normalize_intensity, random_affine, warp_image
from cephaloai.data.records import Record
from cephaloai.data.targets import original_to_heatmap


@dataclass(frozen=True)
class SampleConfig:
    stride: int = 4  # network output stride; must match the model
    sigma: float = 2.5  # Gaussian width in heatmap pixels
    augment: bool = False


def make_sample(
    record: Record,
    cached: NDArray[np.uint8],
    config: SampleConfig,
    rng: np.random.Generator,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    """Return (image (H, W), heatmaps (L, H/stride, W/stride), weights (L,)).

    Contested landmarks get an empty heatmap and weight 0, so they teach the model nothing.
    """
    input_hw = (int(cached.shape[0]), int(cached.shape[1]))
    image = normalize_intensity(cached)
    affine = None
    if config.augment:
        affine = random_affine(rng, input_hw)  # always the first draw from rng (tests rely on it)
        image = jitter_intensity(warp_image(image, affine), rng)
    points = original_to_heatmap(
        record.landmarks, (record.height, record.width), input_hw, config.stride, affine
    )
    valid = ~record.contested
    heat_hw = (input_hw[0] // config.stride, input_hw[1] // config.stride)
    heatmaps = gaussian_heatmaps(points, heat_hw, config.sigma, valid)
    return image, heatmaps, valid.astype(np.float32)
