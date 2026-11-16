import csv
from pathlib import Path

import numpy as np
import pytest

from cephaloai.data.aariz import LANDMARK_SYMBOLS
from cephaloai.data.records import Record
from cephaloai.evaluation import build_evaluation
from cephaloai.overlay import draw_comparison
from cephaloai.report import (
    build_metrics,
    prediction_rows,
    worst_images,
    write_predictions_csv,
)


def _record(index: int, machine: str, pixel: float = 0.1) -> Record:
    return Record(
        index=index,
        ceph_id=f"id{index}",
        split="test",
        image_path="x.png",
        width=100,
        height=100,
        machine=machine,
        pixel_size_mm=pixel,
        landmarks=np.full((29, 2), 50.0),
        contested=np.zeros(29, dtype=bool),
    )


def _setup() -> tuple[list[Record], np.ndarray, np.ndarray]:
    records = [_record(0, "A"), _record(1, "A"), _record(2, "B")]
    points = np.full((3, 29, 2), 50.0)
    points[1, :, 0] += 10.0  # image 1: every landmark 10 px = 1 mm off
    points[2, 3, 1] += 30.0  # image 2: landmark 3 is 30 px = 3 mm off
    return records, points, np.full((3, 29), 0.9)


def test_metrics_report_has_overall_per_landmark_and_per_machine_sections() -> None:
    records, points, _ = _setup()
    report = build_metrics(build_evaluation(points, records), records, "test")
    assert report["split"] == "test"
    assert report["n_images"] == 3
    assert report["official"]["mre"] == pytest.approx((29 * 1.0 + 3.0) / 87)
    assert set(report["per_landmark_mre_mm"]) == set(LANDMARK_SYMBOLS)
    assert report["per_machine"]["A"]["n_images"] == 2.0
    assert report["per_machine"]["A"]["mre"] == pytest.approx(29 * 1.0 / 58)
    assert report["per_machine"]["B"]["sdr_2"] == pytest.approx(100.0 * 28 / 29)


def test_worst_images_are_ranked_by_mean_error() -> None:
    records, points, _ = _setup()
    worst = worst_images(build_evaluation(points, records), records, top=2)
    assert [w["ceph_id"] for w in worst] == ["id1", "id2"]
    assert worst[1]["worst_landmark"] == LANDMARK_SYMBOLS[3]
    assert worst[0]["mean_error_mm"] == pytest.approx(1.0)


def test_predictions_csv_has_one_row_per_image_and_landmark(tmp_path: Path) -> None:
    records, points, confidence = _setup()
    evaluation = build_evaluation(points, records)
    rows = prediction_rows(points, confidence, records, evaluation)
    path = tmp_path / "out" / "predictions.csv"
    write_predictions_csv(rows, path)
    with path.open(encoding="utf-8") as handle:
        loaded = list(csv.DictReader(handle))
    assert len(loaded) == 3 * 29
    symbol = LANDMARK_SYMBOLS[3]
    third = next(r for r in loaded if r["ceph_id"] == "id2" and r["landmark"] == symbol)
    assert float(third["error_mm"]) == pytest.approx(3.0)
    assert float(third["pred_y"]) == pytest.approx(80.0)
    assert third["contested"] == "0"


def test_overlay_marks_truth_prediction_and_error_line() -> None:
    image = np.zeros((60, 80), dtype=np.uint8)
    truth = np.array([[20.0, 30.0]])
    predicted = np.array([[50.0, 30.0]])
    canvas = np.asarray(draw_comparison(image, truth, predicted, radius=4))
    assert canvas.shape == (60, 80, 3)
    assert tuple(canvas[30, 24]) == (60, 255, 60)  # right edge of the green truth circle
    assert tuple(canvas[34, 54]) == (255, 60, 60)  # an end of the red prediction cross
    assert tuple(canvas[30, 35]) == (255, 220, 0)  # on the yellow error line
