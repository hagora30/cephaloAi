import numpy as np
import pytest

from cephaloai.data.records import Record
from cephaloai.evaluation import build_evaluation


def _record(index: int, pixel: float, contested_first: bool) -> Record:
    contested = np.zeros(29, dtype=bool)
    contested[0] = contested_first
    return Record(
        index=index,
        ceph_id=f"id{index}",
        split="valid",
        image_path="x.png",
        width=100,
        height=100,
        machine="m",
        pixel_size_mm=pixel,
        landmarks=np.full((29, 2), 50.0),
        contested=contested,
    )


def test_errors_are_in_mm_and_contested_landmarks_are_reported_separately() -> None:
    records = [_record(0, 0.1, contested_first=True), _record(1, 0.2, contested_first=False)]
    predictions = np.full((2, 29, 2), 50.0)
    predictions[:, :, 0] += 10.0  # every landmark is 10 px off in x
    predictions[0, 0, 0] += 990.0  # the contested landmark of image 0 is wildly wrong
    evaluation = build_evaluation(predictions, records)

    assert evaluation.errors[1, 5] == pytest.approx(2.0)  # 10 px * 0.2 mm
    assert evaluation.errors[0, 5] == pytest.approx(1.0)  # 10 px * 0.1 mm
    metrics = evaluation.metrics("valid")
    assert metrics["valid_n"] == 58.0
    assert metrics["valid_clean_n"] == 57.0
    assert metrics["valid_mre"] > 2.0  # polluted by the contested outlier
    assert metrics["valid_clean_mre"] == pytest.approx((28 * 1.0 + 29 * 2.0) / 57)
    assert metrics["valid_clean_sdr_2"] == pytest.approx(100.0)


def test_per_landmark_is_none_when_every_sample_is_contested() -> None:
    records = [_record(0, 0.1, contested_first=True)]
    evaluation = build_evaluation(np.full((1, 29, 2), 50.0), records)
    per_landmark = evaluation.per_landmark()
    assert per_landmark[0] is None
    assert per_landmark[1] == pytest.approx(0.0)
