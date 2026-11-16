from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from cephaloai.data.aariz import (
    ANNOTATORS,
    LANDMARK_SYMBOLS,
    SPLIT_MODES,
    annotation_path,
    list_images,
    read_landmarks,
    read_mapping,
)

CONTESTED_MM = 10.0


def machine_noise(root: Path) -> dict[str, dict[str, float]]:
    """Junior-vs-senior radial difference in mm, summarised per X-ray machine (all splits)."""
    mapping = read_mapping(root)
    distances: dict[str, list[float]] = defaultdict(list)
    for split in SPLIT_MODES:
        for image in list_images(root, split):
            machine, pixel_mm, _ = mapping[image.stem]
            junior, senior = (
                {
                    symbol: (x, y)
                    for symbol, x, y in read_landmarks(
                        annotation_path(root, split, annotator, image.stem)
                    )
                }
                for annotator in ANNOTATORS
            )
            distances[machine].extend(
                math.hypot(junior[s][0] - senior[s][0], junior[s][1] - senior[s][1]) * pixel_mm
                for s in LANDMARK_SYMBOLS
            )
    result: dict[str, dict[str, float]] = {}
    for machine in sorted(distances):
        values = np.array(distances[machine])
        result[machine] = {
            "images": float(len(values) // len(LANDMARK_SYMBOLS)),
            "mean_mm": float(values.mean()),
            "mean_excl_contested_mm": float(values[values <= CONTESTED_MM].mean()),
            "median_mm": float(np.median(values)),
            "p95_mm": float(np.percentile(values, 95)),
            "pct_above_2mm": float(100.0 * np.mean(values > 2.0)),
        }
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Aariz root folder")
    parser.add_argument("--metrics", type=Path, help="metrics.json from cephaloai.evaluate")
    args = parser.parse_args(argv)

    noise = machine_noise(args.root)
    model_mre: dict[str, float | None] = {}
    if args.metrics is not None:
        report = json.loads(args.metrics.read_text(encoding="utf-8"))
        model_mre = {m: s["mre"] for m, s in report["per_machine"].items()}

    header = f"{'machine':22s} {'images':>6s} {'noise mean':>10s} {'excl>10mm':>9s} "
    header += f"{'median':>7s} {'p95':>6s} {'%>2mm':>6s}"
    if model_mre:
        header += f" {'model MRE':>10s}"
    print(header)
    for machine, s in noise.items():
        line = (
            f"{machine:22s} {int(s['images']):6d} {s['mean_mm']:10.2f} "
            f"{s['mean_excl_contested_mm']:9.2f} {s['median_mm']:7.2f} {s['p95_mm']:6.2f} "
            f"{s['pct_above_2mm']:6.1f}"
        )
        if model_mre:
            value = model_mre.get(machine)
            line += f" {value:10.2f}" if value is not None else f" {'n/a':>10s}"
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
