from __future__ import annotations

import argparse
import csv
import json
import math
import threading
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cephaloai.data.records import read_manifest

QUANTILE_POINTS = 101


def image_statistics(gray: NDArray[np.uint8]) -> dict[str, float]:
    """Cheap summary of an image's intensity distribution (0-255 scale)."""
    p1, p99 = np.percentile(gray, (1, 99))
    return {
        "intensity_mean": round(float(gray.mean()), 2),
        "intensity_std": round(float(gray.std()), 2),
        "intensity_p1": round(float(p1), 2),
        "intensity_p99": round(float(p99), 2),
    }


def confidence_statistics(confidence: NDArray[np.float64]) -> dict[str, float]:
    """Heatmap peak confidence over the landmarks of one image: a model-side drift signal."""
    return {
        "confidence_min": round(float(np.min(confidence)), 4),
        "confidence_mean": round(float(confidence.mean()), 4),
    }


def percentile(values: list[float], q: float) -> float | None:
    return round(float(np.percentile(values, q)), 1) if values else None


# ----------------------------------------------------------------------------- drift statistics


def _ks_p_value(d: float, n: int, m: int) -> float:
    """Asymptotic p-value of the two-sample KS statistic (Stephens' small-sample correction)."""
    n_eff = n * m / (n + m)
    lam = (math.sqrt(n_eff) + 0.12 + 0.11 / math.sqrt(n_eff)) * d
    if lam < 0.2:
        return 1.0
    total = math.fsum((-1.0) ** (k - 1) * math.exp(-2.0 * k * k * lam * lam) for k in range(1, 101))
    return max(0.0, min(1.0, 2.0 * total))


def _reference_cdf(
    value: float, quantiles: NDArray[np.float64], probabilities: NDArray[np.float64]
) -> tuple[float, float]:
    """(left limit, right limit) of the reference CDF at `value`.

    They differ exactly when the reference has an atom there (a repeated quantile, for example
    the many images with the same width). Comparing against only one of them would count the
    atom's mass as a discrepancy even when the sample matches it perfectly.
    """
    low = int(np.searchsorted(quantiles, value, side="left"))
    high = int(np.searchsorted(quantiles, value, side="right"))
    if low < high:  # value equals one or more quantiles
        return float(probabilities[low]), float(probabilities[high - 1])
    if high == 0:
        return 0.0, 0.0
    if high == len(quantiles):
        return 1.0, 1.0
    q0, q1 = quantiles[high - 1], quantiles[high]
    p0, p1 = probabilities[high - 1], probabilities[high]
    interpolated = float(p0 + (value - q0) / (q1 - q0) * (p1 - p0))
    return interpolated, interpolated


def ks_against_reference(
    sample: NDArray[np.float64], quantiles: NDArray[np.float64], n_ref: int
) -> tuple[float, float]:
    """KS distance between a sample and a reference given by its quantiles; returns (D, p).

    Both distributions are compared at every distinct value of either, using left and right
    limits, so repeated values (ties) in the sample or the reference cause no false alarms.
    """
    probabilities = np.linspace(0.0, 1.0, len(quantiles))
    ordered = np.sort(sample)
    m = len(ordered)
    d = 0.0
    for value in np.union1d(ordered, quantiles):
        ref_left, ref_right = _reference_cdf(float(value), quantiles, probabilities)
        sample_left = float(np.searchsorted(ordered, value, side="left")) / m
        sample_right = float(np.searchsorted(ordered, value, side="right")) / m
        d = max(d, abs(sample_right - ref_right), abs(sample_left - ref_left))
    return d, _ks_p_value(d, n_ref, m)


class RequestLogger:
    """Appends one JSON line per request to <directory>/requests-YYYY-MM-DD.jsonl (UTC days)."""

    def __init__(self, directory: Path | None) -> None:
        self.directory = directory
        self._lock = threading.Lock()
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)

    def log(self, record: dict[str, Any]) -> None:
        if self.directory is None:
            return
        now = datetime.now(timezone.utc)
        entry = {"ts": now.isoformat(timespec="seconds"), **record}
        line = json.dumps(entry, allow_nan=False)
        path = self.directory / f"requests-{now:%Y-%m-%d}.jsonl"
        with self._lock:
            self.directory.mkdir(parents=True, exist_ok=True)  # survives a deleted log folder
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")


def read_logs(directory: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(directory.glob("requests-*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
    return records


def build_reference(
    manifest: Path, cache_path: Path, predictions_csv: Path | None
) -> dict[str, Any]:
    """Quantiles of the monitored features over the training images (and validation confidence)."""
    records = [r for r in read_manifest(manifest) if r.split == "train"]
    cache = np.load(cache_path, mmap_mode="r")
    values: dict[str, list[float]] = defaultdict(list)
    for record in records:
        for name, value in image_statistics(np.asarray(cache[record.index])).items():
            values[name].append(value)
        values["width"].append(float(record.width))
        values["height"].append(float(record.height))
    if predictions_csv is not None:
        per_image: dict[str, list[float]] = defaultdict(list)
        with predictions_csv.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                per_image[row["ceph_id"]].append(float(row["confidence"]))
        for confidences in per_image.values():
            values["confidence_min"].append(min(confidences))
            values["confidence_mean"].append(sum(confidences) / len(confidences))
    grid = np.linspace(0.0, 1.0, QUANTILE_POINTS)
    return {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "features": {
            name: {"n": len(v), "quantiles": [round(float(x), 4) for x in np.quantile(v, grid)]}
            for name, v in sorted(values.items())
        },
    }


# ----------------------------------------------------------------------------------- the report


def drift_report(
    requests: list[dict[str, Any]],
    reference: dict[str, Any],
    min_samples: int = 30,
    alpha: float = 0.01,
) -> dict[str, Any]:
    """Operational summary plus a KS drift test per feature (needs >= min_samples images)."""
    ok = [r for r in requests if r["status"] == 200]
    images = [image for r in ok for image in r.get("images", [])]
    latencies = [float(r["latency_ms"]) for r in ok]
    statuses: dict[str, int] = defaultdict(int)
    for r in requests:
        statuses[str(r["status"])] += 1

    features: dict[str, Any] = {}
    for name, ref in reference["features"].items():
        sample = np.array([image[name] for image in images if name in image], dtype=np.float64)
        if len(sample) < min_samples:
            features[name] = {"n": len(sample), "status": "insufficient data"}
            continue
        quantiles = np.array(ref["quantiles"], dtype=np.float64)
        d, p = ks_against_reference(sample, quantiles, int(ref["n"]))
        features[name] = {
            "n": len(sample),
            "ks_d": round(d, 3),
            "p_value": float(f"{p:.3g}"),
            "drift": bool(p < alpha),
            "current_median": round(float(np.median(sample)), 3),
            "reference_median": ref["quantiles"][QUANTILE_POINTS // 2],
        }
    return {
        "requests": len(requests),
        "images": len(images),
        "status_counts": dict(sorted(statuses.items())),
        "latency_ms": {
            "p50": percentile(latencies, 50),
            "p95": percentile(latencies, 95),
            "max": round(max(latencies), 1) if latencies else None,
        },
        "share_without_pixel_size": (
            round(sum(not i["pixel_size_provided"] for i in images) / len(images), 3)
            if images
            else None
        ),
        "share_with_warnings": (
            round(sum(i["n_warnings"] > 0 for i in images) / len(images), 3) if images else None
        ),
        "features": features,
    }


def _print_report(report: dict[str, Any]) -> None:
    print(
        f"requests: {report['requests']}  images: {report['images']}  "
        f"status: {report['status_counts']}"
    )
    latency = report["latency_ms"]
    print(f"latency ms: p50 {latency['p50']}  p95 {latency['p95']}  max {latency['max']}")
    print(
        f"without pixel size: {report['share_without_pixel_size']}  "
        f"with warnings: {report['share_with_warnings']}"
    )
    columns = ("feature", "n", "KS D", "p-value", "current", "training")
    print(
        f"{columns[0]:18s} {columns[1]:>5s} {columns[2]:>6s} {columns[3]:>9s} "
        f"{columns[4]:>9s} {columns[5]:>9s}"
    )
    for name, f in report["features"].items():
        if "status" in f:
            print(f"{name:18s} {f['n']:5d}  {f['status']}")
            continue
        flag = "  DRIFT" if f["drift"] else ""
        print(
            f"{name:18s} {f['n']:5d} {f['ks_d']:6.3f} {f['p_value']:9.3g} "
            f"{f['current_median']:9.2f} {f['reference_median']:9.2f}{flag}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    reference = commands.add_parser("reference", help="build reference statistics")
    reference.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    reference.add_argument("--cache", type=Path, default=Path("data/images_768.npy"))
    reference.add_argument("--predictions", type=Path, help="predictions.csv of a validation run")
    reference.add_argument("--out", type=Path, default=Path("monitoring/reference.json"))

    report = commands.add_parser("report", help="operational summary and drift test")
    report.add_argument("--logs", type=Path, default=Path("logs"))
    report.add_argument("--reference", type=Path, default=Path("monitoring/reference.json"))
    report.add_argument("--since", help="only requests since this UTC time (e.g. 2026-11-17T09:30)")
    report.add_argument("--min-samples", type=int, default=30)
    report.add_argument("--alpha", type=float, default=0.01)
    report.add_argument("--out", type=Path, help="also write the report as JSON")
    args = parser.parse_args(argv)

    if args.command == "reference":
        result = build_reference(args.manifest, args.cache, args.predictions)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(f"Wrote {args.out} with features: {', '.join(result['features'])}")
        return 0

    reference_data = json.loads(args.reference.read_text(encoding="utf-8"))
    requests = read_logs(args.logs)
    if args.since:
        requests = [r for r in requests if r["ts"] >= args.since]  # ISO strings sort by time
    if not requests:
        since = f" since {args.since}" if args.since else ""
        print(f"No request logs found in {args.logs}{since}")
        return 1
    result = drift_report(requests, reference_data, args.min_samples, args.alpha)
    _print_report(result)
    if args.out is not None:
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
