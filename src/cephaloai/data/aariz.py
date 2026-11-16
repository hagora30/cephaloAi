from __future__ import annotations

import csv
import json
from pathlib import Path

# Folder name -> value of the `mode` column in cephalogram_machine_mappings.csv.
SPLIT_MODES = {"train": "Train", "valid": "Valid", "test": "Test"}

# Official split sizes from the Aariz paper (700 / 150 / 150).
EXPECTED_COUNTS = {"train": 700, "valid": 150, "test": 150}

ANNOTATORS = ("Junior Orthodontists", "Senior Orthodontists")
IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".bmp"})
MAPPING_FILE = "cephalogram_machine_mappings.csv"

# The 29 landmark symbols in the order they appear in the annotation files
# (observed in the real dataset; validation confirms every file agrees).
# Soft-tissue symbols use a backtick, exactly as in the files.
LANDMARK_SYMBOLS: tuple[str, ...] = (
    "A",
    "ANS",
    "B",
    "Me",
    "N",
    "Or",
    "Pog",
    "PNS",
    "Pn",
    "R",
    "S",
    "Ar",
    "Co",
    "Gn",
    "Go",
    "Po",
    "LPM",
    "LIT",
    "LMT",
    "UPM",
    "UIA",
    "UIT",
    "UMT",
    "LIA",
    "Li",
    "Ls",
    "N`",
    "Pog`",
    "Sn",
)

# One landmark: (symbol, x_pixels, y_pixels) in original image coordinates.
Landmark = tuple[str, float, float]


def read_landmarks(path: Path) -> list[Landmark]:
    """Parse one annotation JSON into an ordered list of (symbol, x, y)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return [
        (str(item["symbol"]), float(item["value"]["x"]), float(item["value"]["y"]))
        for item in data["landmarks"]
    ]


def read_mapping(root: Path) -> dict[str, tuple[str, float, str]]:
    """Map ceph_id -> (machine, pixel_size_mm, mode) from the machine-mapping CSV."""
    with (root / MAPPING_FILE).open(newline="", encoding="utf-8-sig") as handle:
        return {
            row["cephalogram_id"]: (row["machine"], float(row["pixel_size"]), row["mode"])
            for row in csv.DictReader(handle)
        }


def list_images(root: Path, split: str) -> list[Path]:
    """All image files of a split, sorted (formats are mixed: png/jpg/jpeg/bmp)."""
    folder = root / split / "Cephalograms"
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def annotation_path(root: Path, split: str, annotator: str, ceph_id: str) -> Path:
    return root / split / "Annotations" / "Cephalometric Landmarks" / annotator / f"{ceph_id}.json"


def symbol_key(symbol: str) -> str:
    """Column-safe name for a landmark symbol (the backtick marks soft-tissue points)."""
    return symbol.replace("`", "_st")
