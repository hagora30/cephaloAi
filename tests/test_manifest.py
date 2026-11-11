import json
from pathlib import Path

from cephaloai.data.aariz import LANDMARK_SYMBOLS, annotation_path, symbol_key
from cephaloai.data.manifest import (
    build_manifest,
    main,
    manifest_columns,
    write_manifest,
)


def test_symbol_keys_are_column_safe_and_unique() -> None:
    keys = [symbol_key(symbol) for symbol in LANDMARK_SYMBOLS]
    assert len(set(keys)) == 29
    assert symbol_key("Pog`") == "Pog_st"
    assert not any("`" in key for key in keys)


def test_columns_cover_metadata_and_three_fields_per_landmark() -> None:
    columns = manifest_columns()
    assert len(columns) == 8 + 3 * 29
    assert {"A_x", "A_y", "A_contested", "Pog_st_x", "N_st_contested"} <= set(columns)


def test_one_row_per_image_ordered_by_split(mini_aariz: Path) -> None:
    rows = build_manifest(mini_aariz)
    assert [row["split"] for row in rows] == ["train", "valid", "test"]
    assert rows[0]["image_path"] == "train/Cephalograms/id_train.png"
    assert (rows[0]["width"], rows[0]["height"]) == ("100", "80")
    assert rows[0]["pixel_size_mm"] == "0.1"


def test_ground_truth_is_the_mean_of_junior_and_senior(mini_aariz: Path) -> None:
    row = build_manifest(mini_aariz)[0]
    # junior x = 10, senior x = 11 for the first landmark; y is identical (20)
    assert (row["A_x"], row["A_y"]) == ("10.5", "20.0")
    assert row["n_contested"] == "0"


def test_large_disagreement_is_flagged_as_contested(mini_aariz: Path) -> None:
    path = annotation_path(mini_aariz, "train", "Senior Orthodontists", "id_train")
    data = json.loads(path.read_text(encoding="utf-8"))
    data["landmarks"][0]["value"]["x"] = 200  # 190 px at 0.1 mm = 19 mm > 10 mm
    path.write_text(json.dumps(data), encoding="utf-8")
    row = build_manifest(mini_aariz)[0]
    assert row["A_contested"] == "1"
    assert row["n_contested"] == "1"
    assert row["ANS_contested"] == "0"


def test_manifest_file_is_byte_identical_across_runs(mini_aariz: Path, tmp_path: Path) -> None:
    first, second = tmp_path / "a" / "m.csv", tmp_path / "b" / "m.csv"
    write_manifest(build_manifest(mini_aariz), first)
    write_manifest(build_manifest(mini_aariz), second)
    assert first.read_bytes() == second.read_bytes()
    assert b"\r" not in first.read_bytes()


def test_cli_refuses_to_build_from_invalid_data(mini_aariz: Path, tmp_path: Path) -> None:
    output = tmp_path / "manifest.csv"
    # mini_aariz has 1 image per split, not the official 700/150/150, so validation fails
    assert main([str(mini_aariz), str(output)]) == 1
    assert not output.exists()
