from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from cephaloai.data.aariz import LANDMARK_SYMBOLS, symbol_key


@dataclass(frozen=True)
class Record:
    """One image. `index` is its row in the manifest and in the image cache."""

    index: int
    ceph_id: str
    split: str
    image_path: str
    width: int
    height: int
    machine: str
    pixel_size_mm: float
    landmarks: NDArray[np.float64]  # (29, 2) ground truth (x, y) in ORIGINAL image pixels
    contested: NDArray[np.bool_]  # (29,) True where junior and senior disagreed too much


def read_manifest(path: Path) -> list[Record]:
    records: list[Record] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for index, row in enumerate(csv.DictReader(handle)):
            keys = [symbol_key(symbol) for symbol in LANDMARK_SYMBOLS]
            landmarks = np.array([[float(row[f"{k}_x"]), float(row[f"{k}_y"])] for k in keys])
            contested = np.array([row[f"{k}_contested"] == "1" for k in keys], dtype=bool)
            records.append(
                Record(
                    index=index,
                    ceph_id=row["ceph_id"],
                    split=row["split"],
                    image_path=row["image_path"],
                    width=int(row["width"]),
                    height=int(row["height"]),
                    machine=row["machine"],
                    pixel_size_mm=float(row["pixel_size_mm"]),
                    landmarks=landmarks,
                    contested=contested,
                )
            )
    return records


def split_records(records: list[Record], split: str) -> list[Record]:
    return [record for record in records if record.split == split]
