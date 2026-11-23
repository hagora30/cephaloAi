import csv
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from cephaloai.data.cache import build_cache
from cephaloai.data.manifest import build_manifest, write_manifest
from cephaloai.data.records import read_manifest
from cephaloai.monitoring import (
    RequestLogger,
    build_reference,
    confidence_statistics,
    drift_report,
    image_statistics,
    ks_against_reference,
    read_logs,
)

GRID = np.linspace(0.0, 1.0, 101)


def _reference(values: np.ndarray) -> dict[str, object]:
    return {"n": len(values), "quantiles": [float(x) for x in np.quantile(values, GRID)]}


def test_image_and_confidence_statistics() -> None:
    gray = np.full((10, 10), 100, dtype=np.uint8)
    stats = image_statistics(gray)
    assert stats["intensity_mean"] == pytest.approx(100.0)
    assert stats["intensity_std"] == pytest.approx(0.0)
    confidence = confidence_statistics(np.array([0.2, 0.6, 1.0]))
    assert confidence == {"confidence_min": 0.2, "confidence_mean": 0.6}


def test_ks_accepts_the_same_distribution_and_rejects_a_shifted_one() -> None:
    rng = np.random.default_rng(0)
    reference = _reference(rng.normal(0.0, 1.0, 700))
    quantiles = np.array(reference["quantiles"])
    same_d, same_p = ks_against_reference(rng.normal(0.0, 1.0, 200), quantiles, 700)
    shifted_d, shifted_p = ks_against_reference(rng.normal(1.0, 1.0, 200), quantiles, 700)
    assert same_p > 0.05
    assert same_d < 0.15
    assert shifted_p < 1e-6
    assert shifted_d > 0.3


def test_ks_raises_no_false_alarms_on_discrete_features() -> None:
    rng = np.random.default_rng(4)
    sizes = np.array([1500.0, 1900.0, 2400.0])  # like image widths: a few values, many repeats
    quantiles = np.array(_reference(rng.choice(sizes, 700, p=[0.5, 0.3, 0.2]))["quantiles"])
    same = rng.choice(sizes, 150, p=[0.5, 0.3, 0.2])
    mixed_differently = rng.choice(sizes, 150, p=[0.2, 0.3, 0.5])
    _, same_p = ks_against_reference(same, quantiles, 700)
    _, other_p = ks_against_reference(mixed_differently, quantiles, 700)
    constant_d, _ = ks_against_reference(np.full(50, 1.0), np.ones(101), 700)
    assert same_p > 0.05
    assert other_p < 1e-6
    assert constant_d == 0.0  # an identical constant feature must not look like drift


def test_logger_writes_json_lines_and_is_a_no_op_without_a_directory(tmp_path: Path) -> None:
    RequestLogger(None).log({"status": 200})  # must not raise or create anything
    logger = RequestLogger(tmp_path / "logs")
    logger.log({"endpoint": "/predict", "status": 200, "latency_ms": 12.5, "images": []})
    logger.log({"endpoint": "/predict", "status": 400, "latency_ms": 1.0, "images": []})
    records = read_logs(tmp_path / "logs")
    assert [r["status"] for r in records] == [200, 400]
    assert "ts" in records[0]
    assert len(list((tmp_path / "logs").glob("requests-*.jsonl"))) == 1


def test_logger_recreates_a_deleted_log_directory(tmp_path: Path) -> None:
    logger = RequestLogger(tmp_path / "logs")
    shutil.rmtree(tmp_path / "logs")  # e.g. someone clears the folder while the service runs
    logger.log({"status": 200})
    assert [r["status"] for r in read_logs(tmp_path / "logs")] == [200]


def _requests(n: int, intensity: float, latency: float = 100.0) -> list[dict[str, object]]:
    rng = np.random.default_rng(1)
    image = {"pixel_size_provided": False, "n_warnings": 1}
    return [
        {
            "status": 200,
            "latency_ms": latency + i,
            "images": [{**image, "intensity_mean": float(rng.normal(intensity, 5.0))}],
        }
        for i in range(n)
    ]


def test_drift_report_flags_only_the_shifted_feature_and_summarises_operations() -> None:
    rng = np.random.default_rng(2)
    reference = {
        "features": {
            "intensity_mean": _reference(rng.normal(100.0, 5.0, 700)),
            "width": _reference(rng.normal(2000.0, 50.0, 700)),
        }
    }
    requests = _requests(60, intensity=125.0)
    requests.append({"status": 400, "latency_ms": 1.0, "images": []})
    report = drift_report(requests, reference)

    assert report["requests"] == 61
    assert report["images"] == 60
    assert report["status_counts"] == {"200": 60, "400": 1}
    assert report["latency_ms"]["p50"] == pytest.approx(129.5)
    assert report["share_without_pixel_size"] == 1.0
    assert report["share_with_warnings"] == 1.0
    assert report["features"]["intensity_mean"]["drift"] is True
    assert report["features"]["width"]["status"] == "insufficient data"


def test_no_drift_is_reported_for_traffic_like_the_training_data() -> None:
    rng = np.random.default_rng(3)
    reference = {"features": {"intensity_mean": _reference(rng.normal(100.0, 5.0, 700))}}
    report = drift_report(_requests(80, intensity=100.0), reference)
    assert report["features"]["intensity_mean"]["drift"] is False


def test_reference_is_built_from_training_images_and_validation_confidence(
    mini_aariz: Path, tmp_path: Path
) -> None:
    manifest, cache = tmp_path / "m.csv", tmp_path / "c.npy"
    write_manifest(build_manifest(mini_aariz), manifest)
    build_cache(mini_aariz, read_manifest(manifest), (64, 64), cache)
    predictions = tmp_path / "p.csv"
    with predictions.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["ceph_id", "landmark", "confidence"])
        writer.writerows([["id_valid", "A", 0.4], ["id_valid", "S", 0.8]])
    result = build_reference(manifest, cache, predictions)
    features = result["features"]
    expected = {"intensity_mean", "width", "height", "confidence_min", "confidence_mean"}
    assert expected <= set(features)
    assert features["width"]["n"] == 1  # one training image in the synthetic dataset
    assert len(features["width"]["quantiles"]) == 101
    assert features["confidence_min"]["quantiles"][0] == pytest.approx(0.4)
    assert features["confidence_mean"]["quantiles"][0] == pytest.approx(0.6)
    json.dumps(result)  # must be serialisable
