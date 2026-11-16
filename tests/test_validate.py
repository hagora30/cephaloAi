import json
from pathlib import Path

import pytest

from cephaloai.data.aariz import MAPPING_FILE, annotation_path
from cephaloai.data.validate import Report, validate

COUNTS = {"train": 1, "valid": 1, "test": 1}
JUNIOR = "Junior Orthodontists"
SENIOR = "Senior Orthodontists"


def _run(root: Path) -> Report:
    return validate(root, expected_counts=COUNTS)


def _edit_csv(root: Path, old: str, new: str) -> None:
    path = root / MAPPING_FILE
    path.write_text(path.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")


def test_valid_dataset_has_no_problems(mini_aariz: Path) -> None:
    report = _run(mini_aariz)
    assert report.problems == []
    assert report.mean_annotator_diff_mm == pytest.approx(0.1)


def test_default_expected_counts_are_the_official_split(mini_aariz: Path) -> None:
    problems = validate(mini_aariz).problems
    assert any("train: 1 images, expected 700" in p for p in problems)


def test_missing_annotation_is_reported(mini_aariz: Path) -> None:
    annotation_path(mini_aariz, "valid", SENIOR, "id_valid").unlink()
    assert any("missing annotation" in p for p in _run(mini_aariz).problems)


def test_landmark_outside_image_is_reported(mini_aariz: Path) -> None:
    path = annotation_path(mini_aariz, "test", JUNIOR, "id_test")
    data = json.loads(path.read_text(encoding="utf-8"))
    data["landmarks"][0]["value"]["x"] = 5000
    path.write_text(json.dumps(data), encoding="utf-8")
    assert any("outside the image" in p for p in _run(mini_aariz).problems)


def test_reordered_landmarks_are_reported(mini_aariz: Path) -> None:
    path = annotation_path(mini_aariz, "train", JUNIOR, "id_train")
    data = json.loads(path.read_text(encoding="utf-8"))
    data["landmarks"].reverse()
    path.write_text(json.dumps(data), encoding="utf-8")
    assert any("symbols or order" in p for p in _run(mini_aariz).problems)


def test_implausible_pixel_size_is_reported(mini_aariz: Path) -> None:
    _edit_csv(mini_aariz, ",0.1,", ",1.139,")
    problems = _run(mini_aariz).problems
    assert any("outside" in p for p in problems)


def test_inconsistent_pixel_sizes_per_machine_are_reported(mini_aariz: Path) -> None:
    _edit_csv(mini_aariz, "id_valid,ART Plus,0.1", "id_valid,ART Plus,0.12")
    assert any("inconsistent pixel sizes" in p for p in _run(mini_aariz).problems)


def test_split_disagreeing_with_csv_is_reported(mini_aariz: Path) -> None:
    _edit_csv(mini_aariz, ",Test", ",Train")
    assert any("CSV says 'Train'" in p for p in _run(mini_aariz).problems)


def test_image_missing_from_csv_is_reported(mini_aariz: Path) -> None:
    path = mini_aariz / MAPPING_FILE
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(line for line in lines if "id_valid" not in line), encoding="utf-8")
    assert any("missing from valid machine-mapping CSV" in p for p in _run(mini_aariz).problems)


def test_corrupt_image_is_reported(mini_aariz: Path) -> None:
    (mini_aariz / "train" / "Cephalograms" / "id_train.png").write_bytes(b"not a png")
    assert any("unreadable or corrupt" in p for p in _run(mini_aariz).problems)


def test_largest_annotator_disagreements_are_listed(mini_aariz: Path) -> None:
    path = annotation_path(mini_aariz, "train", SENIOR, "id_train")
    data = json.loads(path.read_text(encoding="utf-8"))
    data["landmarks"][0]["value"]["x"] = 90  # junior x is 10: an 80 px = 8.0 mm disagreement
    path.write_text(json.dumps(data), encoding="utf-8")
    info = _run(mini_aariz).info
    assert "  8.0 mm  id_train  A" in info
    assert "pairs above 5.0 mm: 1 of 87" in info
    assert "pairs above 10.0 mm: 0 of 87" in info
