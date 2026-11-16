from pathlib import Path

from cephaloai.data.aariz import (
    LANDMARK_SYMBOLS,
    annotation_path,
    list_images,
    read_landmarks,
    read_mapping,
)


def test_there_are_29_unique_landmark_symbols() -> None:
    assert len(LANDMARK_SYMBOLS) == 29
    assert len(set(LANDMARK_SYMBOLS)) == 29


def test_read_landmarks_preserves_file_order(mini_aariz: Path) -> None:
    path = annotation_path(mini_aariz, "train", "Junior Orthodontists", "id_train")
    points = read_landmarks(path)
    assert [symbol for symbol, _, _ in points] == list(LANDMARK_SYMBOLS)
    assert points[0] == ("A", 10.0, 20.0)


def test_read_mapping_returns_machine_pixel_size_and_mode(mini_aariz: Path) -> None:
    assert read_mapping(mini_aariz)["id_valid"] == ("ART Plus", 0.1, "Valid")


def test_list_images_finds_images_regardless_of_format(mini_aariz: Path) -> None:
    folder = mini_aariz / "train" / "Cephalograms"
    (folder / "extra.bmp").write_bytes(b"")
    (folder / "notes.txt").write_text("not an image")
    assert [p.name for p in list_images(mini_aariz, "train")] == ["extra.bmp", "id_train.png"]
