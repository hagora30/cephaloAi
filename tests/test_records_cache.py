from pathlib import Path

import numpy as np
import pytest

from cephaloai.data.cache import build_cache
from cephaloai.data.manifest import build_manifest, write_manifest
from cephaloai.data.records import Record, read_manifest, split_records


def _records(mini_aariz: Path, tmp_path: Path) -> list[Record]:
    path = tmp_path / "manifest.csv"
    write_manifest(build_manifest(mini_aariz), path)
    return read_manifest(path)


def test_records_round_trip_the_manifest(mini_aariz: Path, tmp_path: Path) -> None:
    records = _records(mini_aariz, tmp_path)
    assert [r.split for r in records] == ["train", "valid", "test"]
    assert [r.index for r in records] == [0, 1, 2]
    first = records[0]
    assert first.landmarks.shape == (29, 2)
    assert first.landmarks[0] == pytest.approx([10.5, 20.0])
    assert first.contested.shape == (29,)
    assert not first.contested.any()
    assert (first.width, first.height, first.pixel_size_mm) == (100, 80, 0.1)


def test_split_records_filters_by_split(mini_aariz: Path, tmp_path: Path) -> None:
    records = _records(mini_aariz, tmp_path)
    assert [r.ceph_id for r in split_records(records, "valid")] == ["id_valid"]


def test_cache_has_one_row_per_record(mini_aariz: Path, tmp_path: Path) -> None:
    records = _records(mini_aariz, tmp_path)
    output = tmp_path / "cache" / "images.npy"
    build_cache(mini_aariz, records, (32, 40), output)
    cache = np.load(output, mmap_mode="r")
    assert cache.shape == (3, 32, 40)
    assert cache.dtype == np.uint8
