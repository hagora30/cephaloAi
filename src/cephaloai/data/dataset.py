from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image
from torch.utils.data import Dataset

from cephaloai.data.imaging import resize_gray
from cephaloai.data.records import Record
from cephaloai.data.sample import SampleConfig, make_sample


class AarizDataset(Dataset[dict[str, Any]]):
    """One item per record: image (1, H, W), heatmaps (L, h, w), weights (L,), index ().

    The cache is opened lazily so that DataLoader worker processes (Windows pickles the dataset
    for them) do not each copy the 0.6 GB array. If input_size is set, cached images are resized
    to input_size x input_size on the fly (landmark targets follow automatically).
    """

    def __init__(
        self,
        records: list[Record],
        cache_path: Path,
        config: SampleConfig,
        seed: int = 0,
        input_size: int | None = None,
    ) -> None:
        self.records = records
        self.cache_path = cache_path
        self.config = config
        self.seed = seed
        self.input_size = input_size
        self.epoch = 0
        self._cache: NDArray[np.uint8] | None = None

    def set_epoch(self, epoch: int) -> None:
        """Vary augmentation per epoch. Use non-persistent DataLoader workers so it propagates."""
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int) -> dict[str, Any]:
        if self._cache is None:
            self._cache = np.load(self.cache_path, mmap_mode="r")
        assert self._cache is not None
        record = self.records[i]
        rng = np.random.default_rng([self.seed, self.epoch, record.index])
        cached = np.asarray(self._cache[record.index])
        if self.input_size is not None and cached.shape[0] != self.input_size:
            size = (self.input_size, self.input_size)
            cached = resize_gray(Image.fromarray(cached), size)
        image, heatmaps, weights = make_sample(record, cached, self.config, rng)
        return {
            "image": torch.from_numpy(image)[None],
            "heatmaps": torch.from_numpy(heatmaps),
            "weights": torch.from_numpy(weights),
            "index": torch.tensor(record.index),
        }
