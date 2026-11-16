from __future__ import annotations

import math
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from cephaloai.data.aariz import (
    ANNOTATORS,
    EXPECTED_COUNTS,
    LANDMARK_SYMBOLS,
    SPLIT_MODES,
    annotation_path,
    list_images,
    read_landmarks,
    read_mapping,
)

# Plausible detector pixel sizes in mm. A value outside this range is almost certainly a typo.
PIXEL_SIZE_RANGE_MM = (0.05, 0.25)


# Junior/senior disagreements above these distances (mm) are counted and the worst are listed.
DISAGREEMENT_THRESHOLDS_MM = (2.0, 5.0, 10.0)
WORST_LISTED = 10


@dataclass
class Report:
    problems: list[str] = field(default_factory=list)
    info: list[str] = field(default_factory=list)
    mean_annotator_diff_mm: float | None = None


def _image_size(path: Path) -> tuple[int, int] | None:
    """Return (width, height) if the file is a valid image, else None."""
    try:
        with Image.open(path) as image:
            width, height = image.size
            image.verify()
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        return None
    return int(width), int(height)


def validate(root: Path, expected_counts: Mapping[str, int] | None = None) -> Report:
    """Check layout, ids, annotations, coordinates and pixel spacing. Never raises on bad data."""
    expected = EXPECTED_COUNTS if expected_counts is None else expected_counts
    report = Report()
    mapping = read_mapping(root)
    seen_ids: set[str] = set()
    machine_counts: Counter[str] = Counter()
    machine_sizes: dict[str, set[float]] = defaultdict(set)
    pairs_mm: list[tuple[float, str, str]] = []
    for split, mode in SPLIT_MODES.items():
        images = list_images(root, split)
        report.info.append(f"{split}: {len(images)} images (expected {expected[split]})")
        if len(images) != expected[split]:
            report.problems.append(f"{split}: {len(images)} images, expected {expected[split]}")

        for path in images:
            ceph_id = path.stem
            if ceph_id in seen_ids:
                report.problems.append(f"{ceph_id}: appears more than once")
            seen_ids.add(ceph_id)

            size = _image_size(path)
            if size is None:
                report.problems.append(f"{path.name}: unreadable or corrupt image")

            pixel_mm: float | None = None
            row = mapping.get(ceph_id)
            if row is None:
                report.problems.append(f"{ceph_id}: missing from {split} machine-mapping CSV")
            else:
                machine, pixel_mm, csv_mode = row
                machine_counts[machine] += 1
                machine_sizes[machine].add(pixel_mm)
                if csv_mode != mode:
                    report.problems.append(
                        f"{ceph_id}: in folder '{split}' but CSV says '{csv_mode}'"
                    )

            found: dict[str, dict[str, tuple[float, float]]] = {}
            for annotator in ANNOTATORS:
                ann_file = annotation_path(root, split, annotator, ceph_id)
                if not ann_file.is_file():
                    report.problems.append(f"{ceph_id}: missing annotation from {annotator}")
                    continue
                try:
                    points = read_landmarks(ann_file)
                except (ValueError, KeyError, TypeError) as error:
                    report.problems.append(f"{ceph_id}: unparseable {annotator} file ({error!r})")
                    continue
                if tuple(symbol for symbol, _, _ in points) != LANDMARK_SYMBOLS:
                    report.problems.append(
                        f"{ceph_id}: {annotator} landmark symbols or order differ from the contract"
                    )
                    continue
                for symbol, x, y in points:
                    inside = size is None or (0 <= x <= size[0] and 0 <= y <= size[1])
                    if not (math.isfinite(x) and math.isfinite(y) and inside):
                        report.problems.append(
                            f"{ceph_id}: {annotator} landmark {symbol} at ({x}, {y}) "
                            f"is outside the image {size}"
                        )
                found[annotator] = {symbol: (x, y) for symbol, x, y in points}

            if pixel_mm is not None and len(found) == len(ANNOTATORS):
                junior, senior = (found[name] for name in ANNOTATORS)
                pairs_mm.extend(
                    (
                        math.hypot(junior[s][0] - senior[s][0], junior[s][1] - senior[s][1])
                        * pixel_mm,
                        ceph_id,
                        s,
                    )
                    for s in LANDMARK_SYMBOLS
                )

    for ceph_id in sorted(set(mapping) - seen_ids):
        report.problems.append(f"{ceph_id}: in the CSV but no image found")

    low, high = PIXEL_SIZE_RANGE_MM
    for machine in sorted(machine_sizes):
        sizes = sorted(machine_sizes[machine])
        report.info.append(f"{machine}: {machine_counts[machine]} images, pixel size(s) {sizes} mm")
        if len(sizes) > 1:
            report.problems.append(f"{machine}: inconsistent pixel sizes {sizes}")
        if any(not low <= value <= high for value in sizes):
            report.problems.append(f"{machine}: pixel size {sizes} outside {PIXEL_SIZE_RANGE_MM}")

    if pairs_mm:
        diffs_mm = [distance for distance, _, _ in pairs_mm]
        report.mean_annotator_diff_mm = statistics.fmean(diffs_mm)
        report.info.append(
            f"junior vs senior radial difference: mean {report.mean_annotator_diff_mm:.3f} mm, "
            f"median {statistics.median(diffs_mm):.3f} mm, max {max(diffs_mm):.2f} mm "
            "(paper reports about 0.49 mm mean)"
        )
        for threshold in DISAGREEMENT_THRESHOLDS_MM:
            count = sum(distance > threshold for distance in diffs_mm)
            report.info.append(f"pairs above {threshold} mm: {count} of {len(diffs_mm)}")
        report.info.append("largest junior/senior disagreements:")
        for distance, ceph_id, symbol in sorted(pairs_mm, reverse=True)[:WORST_LISTED]:
            report.info.append(f"  {distance:.1f} mm  {ceph_id}  {symbol}")
    return report


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m cephaloai.data.validate <aariz_root>")
        return 2
    report = validate(Path(args[0]))
    for line in report.info:
        print(line)
    if report.problems:
        print(f"\n{len(report.problems)} problem(s):")
        for problem in report.problems:
            print(f"  - {problem}")
        return 1
    print("\nAariz validation OK.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
