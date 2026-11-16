from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cephaloai.data.aariz import LANDMARK_SYMBOLS
from cephaloai.data.records import Record
from cephaloai.evaluation import Evaluation
from cephaloai.metrics import summarize


def _finite(values: dict[str, float]) -> dict[str, float | None]:
    """JSON has no NaN: report 'no data' as null."""
    return {key: (None if math.isnan(value) else value) for key, value in values.items()}


def per_machine(
    evaluation: Evaluation, records: list[Record]
) -> dict[str, dict[str, float | None]]:
    """MRE and SDR@2mm (clean landmarks) per X-ray machine: does it transfer across devices?"""
    result: dict[str, dict[str, float | None]] = {}
    for machine in sorted({record.machine for record in records}):
        rows = np.array([i for i, record in enumerate(records) if record.machine == machine])
        stats = summarize(evaluation.errors[rows], evaluation.keep[rows])
        result[machine] = _finite(
            {"n_images": float(len(rows)), "mre": stats["mre"], "sdr_2": stats["sdr_2"]}
        )
    return result


def worst_images(
    evaluation: Evaluation, records: list[Record], top: int = 10
) -> list[dict[str, Any]]:
    """Images with the highest mean error over their non-contested landmarks."""
    counts = evaluation.keep.sum(axis=1)
    totals = np.where(evaluation.keep, evaluation.errors, 0.0).sum(axis=1)
    mean = np.where(counts > 0, totals / np.maximum(counts, 1), 0.0)
    masked = np.where(evaluation.keep, evaluation.errors, -1.0)
    result = []
    for i in np.argsort(-mean)[:top]:
        result.append(
            {
                "ceph_id": records[i].ceph_id,
                "machine": records[i].machine,
                "mean_error_mm": round(float(mean[i]), 3),
                "worst_landmark": LANDMARK_SYMBOLS[int(np.argmax(masked[i]))],
            }
        )
    return result


def build_metrics(evaluation: Evaluation, records: list[Record], split: str) -> dict[str, Any]:
    return {
        "split": split,
        "n_images": len(records),
        "official": _finite(summarize(evaluation.errors)),
        "clean": _finite(summarize(evaluation.errors, evaluation.keep)),
        "per_landmark_mre_mm": dict(zip(LANDMARK_SYMBOLS, evaluation.per_landmark(), strict=True)),
        "per_machine": per_machine(evaluation, records),
        "worst_images": worst_images(evaluation, records),
    }


def prediction_rows(
    points: NDArray[np.float64],
    confidence: NDArray[np.float64],
    records: list[Record],
    evaluation: Evaluation,
) -> list[dict[str, Any]]:
    """One row per (image, landmark): predicted and true position (original pixels), error in mm."""
    rows: list[dict[str, Any]] = []
    for i, record in enumerate(records):
        for j, symbol in enumerate(LANDMARK_SYMBOLS):
            rows.append(
                {
                    "ceph_id": record.ceph_id,
                    "split": record.split,
                    "landmark": symbol,
                    "pred_x": round(float(points[i, j, 0]), 2),
                    "pred_y": round(float(points[i, j, 1]), 2),
                    "true_x": float(record.landmarks[j, 0]),
                    "true_y": float(record.landmarks[j, 1]),
                    "error_mm": round(float(evaluation.errors[i, j]), 3),
                    "confidence": round(float(confidence[i, j]), 4),
                    "contested": int(not evaluation.keep[i, j]),
                }
            )
    return rows


def write_predictions_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
