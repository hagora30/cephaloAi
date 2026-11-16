import csv
import json
from pathlib import Path

import pytest
from PIL import Image

from cephaloai.data.aariz import ANNOTATORS, LANDMARK_SYMBOLS, MAPPING_FILE, SPLIT_MODES

WIDTH, HEIGHT = 100, 80


def _annotation(dx: int) -> dict[str, object]:
    return {
        "ceph_id": "synthetic",
        "landmarks": [
            {"title": symbol, "symbol": symbol, "value": {"x": 10 + i + dx, "y": 20 + i}}
            for i, symbol in enumerate(LANDMARK_SYMBOLS)
        ],
    }


@pytest.fixture
def mini_aariz(tmp_path: Path) -> Path:
    """A tiny, valid Aariz-shaped dataset: one image per split, 0.1 mm pixels.

    Senior annotations are shifted by exactly 1 px in x, so the junior/senior difference is 0.1 mm.
    """
    rows = []
    for split, mode in SPLIT_MODES.items():
        ceph_id = f"id_{split}"
        (tmp_path / split / "Cephalograms").mkdir(parents=True)
        Image.new("L", (WIDTH, HEIGHT)).save(tmp_path / split / "Cephalograms" / f"{ceph_id}.png")
        for dx, annotator in enumerate(ANNOTATORS):
            folder = tmp_path / split / "Annotations" / "Cephalometric Landmarks" / annotator
            folder.mkdir(parents=True)
            (folder / f"{ceph_id}.json").write_text(json.dumps(_annotation(dx)), encoding="utf-8")
        rows.append(
            {
                "cephalogram_id": ceph_id,
                "machine": "ART Plus",
                "pixel_size": "0.1",
                "image_format": "png",
                "mode": mode,
            }
        )
    with (tmp_path / MAPPING_FILE).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return tmp_path
