from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from PIL import Image

from cephaloai.data.aariz import (
    ANNOTATORS,
    LANDMARK_SYMBOLS,
    SPLIT_MODES,
    annotation_path,
    list_images,
    read_landmarks,
    read_mapping,
    symbol_key,
)
from cephaloai.data.validate import validate

DEFAULT_CONTESTED_MM = 10.0


def manifest_columns() -> list[str]:
    columns = [
        "ceph_id",
        "split",
        "image_path",
        "width",
        "height",
        "machine",
        "pixel_size_mm",
        "n_contested",
    ]
    for symbol in LANDMARK_SYMBOLS:
        key = symbol_key(symbol)
        columns += [f"{key}_x", f"{key}_y", f"{key}_contested"]
    return columns


def build_manifest(root: Path, contested_mm: float = DEFAULT_CONTESTED_MM) -> list[dict[str, str]]:
    """One row per image, ordered by split then file name. Assumes the dataset passed validation."""
    mapping = read_mapping(root)
    rows: list[dict[str, str]] = []
    for split in SPLIT_MODES:
        for image_path in list_images(root, split):
            ceph_id = image_path.stem
            machine, pixel_mm, _ = mapping[ceph_id]
            with Image.open(image_path) as image:
                width, height = image.size
            junior, senior = (
                {
                    symbol: (x, y)
                    for symbol, x, y in read_landmarks(
                        annotation_path(root, split, annotator, ceph_id)
                    )
                }
                for annotator in ANNOTATORS
            )
            row = {
                "ceph_id": ceph_id,
                "split": split,
                "image_path": image_path.relative_to(root).as_posix(),
                "width": str(int(width)),
                "height": str(int(height)),
                "machine": machine,
                "pixel_size_mm": str(pixel_mm),
            }
            n_contested = 0
            for symbol in LANDMARK_SYMBOLS:
                (jx, jy), (sx, sy) = junior[symbol], senior[symbol]
                contested = math.hypot(jx - sx, jy - sy) * pixel_mm > contested_mm
                n_contested += contested
                key = symbol_key(symbol)
                row[f"{key}_x"] = str((jx + sx) / 2)
                row[f"{key}_y"] = str((jy + sy) / 2)
                row[f"{key}_contested"] = str(int(contested))
            row["n_contested"] = str(n_contested)
            rows.append(row)
    return rows


def write_manifest(rows: list[dict[str, str]], path: Path) -> None:
    """Write with LF line endings so the output is byte-identical on every platform."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=manifest_columns(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Aariz root folder")
    parser.add_argument("output", type=Path, help="manifest CSV to write")
    parser.add_argument("--contested-mm", type=float, default=DEFAULT_CONTESTED_MM)
    args = parser.parse_args(argv)

    report = validate(args.root)
    if report.problems:
        print(f"Refusing to build a manifest: {len(report.problems)} validation problem(s).")
        for problem in report.problems:
            print(f"  - {problem}")
        return 1
    rows = build_manifest(args.root, args.contested_mm)
    write_manifest(rows, args.output)
    total = sum(int(row["n_contested"]) for row in rows)
    print(f"Wrote {len(rows)} rows to {args.output}; {total} contested landmark(s).")
    for split in SPLIT_MODES:
        in_split = sum(int(r["n_contested"]) for r in rows if r["split"] == split)
        print(f"  {split}: {in_split} contested")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
