from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from torch.utils.data import DataLoader  # noqa: E402

from cephaloai.data.cache import build_cache  # noqa: E402
from cephaloai.data.dataset import AarizDataset  # noqa: E402
from cephaloai.data.manifest import build_manifest, write_manifest  # noqa: E402
from cephaloai.data.records import read_manifest  # noqa: E402
from cephaloai.data.sample import SampleConfig  # noqa: E402


def _dataset(mini_aariz: Path, tmp_path: Path, augment: bool = False) -> AarizDataset:
    manifest, cache = tmp_path / "m.csv", tmp_path / "c.npy"
    write_manifest(build_manifest(mini_aariz), manifest)
    records = read_manifest(manifest)
    build_cache(mini_aariz, records, (64, 64), cache)
    return AarizDataset(records, cache, SampleConfig(sigma=2.0, augment=augment))


def test_item_has_the_expected_tensors(mini_aariz: Path, tmp_path: Path) -> None:
    item = _dataset(mini_aariz, tmp_path)[1]
    assert tuple(item["image"].shape) == (1, 64, 64)
    assert tuple(item["heatmaps"].shape) == (29, 16, 16)
    assert tuple(item["weights"].shape) == (29,)
    assert int(item["index"]) == 1


def test_dataloader_batches_the_dict(mini_aariz: Path, tmp_path: Path) -> None:
    batch = next(iter(DataLoader(_dataset(mini_aariz, tmp_path), batch_size=3)))
    assert tuple(batch["image"].shape) == (3, 1, 64, 64)
    assert tuple(batch["heatmaps"].shape) == (3, 29, 16, 16)
    assert tuple(batch["index"].shape) == (3,)


def test_augmentation_is_reproducible_per_epoch_and_varies_between_epochs(
    mini_aariz: Path, tmp_path: Path
) -> None:
    dataset = _dataset(mini_aariz, tmp_path, augment=True)
    first = dataset[0]["heatmaps"]
    assert torch.equal(first, dataset[0]["heatmaps"])
    dataset.set_epoch(1)
    assert not torch.equal(first, dataset[0]["heatmaps"])


def test_input_size_resizes_images_and_targets_consistently(
    mini_aariz: Path, tmp_path: Path
) -> None:
    base = _dataset(mini_aariz, tmp_path)
    resized = AarizDataset(base.records, base.cache_path, base.config, input_size=32)
    item = resized[0]
    assert tuple(item["image"].shape) == (1, 32, 32)
    assert tuple(item["heatmaps"].shape) == (29, 8, 8)
