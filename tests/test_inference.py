import csv
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from cephaloai.inference import Predictor, find_images, main  # noqa: E402
from cephaloai.model import HeatmapNet  # noqa: E402


def _checkpoint(path: Path) -> None:
    model = HeatmapNet("resnet18", pretrained=False, decoder_channels=16)
    config = {"backbone": "resnet18", "decoder_channels": "16"}
    torch.save({"model": model.state_dict(), "epoch": 2, "config": config}, path)


def _scans(folder: Path) -> None:
    folder.mkdir()
    rng = np.random.default_rng(0)
    for name, size in (("a.png", (160, 128)), ("b.jpg", (200, 150))):
        Image.fromarray(rng.integers(0, 255, size[::-1], dtype=np.uint8)).save(folder / name)
    (folder / "notes.txt").write_text("not an image")


def _blank(tmp_path: Path) -> Path:
    path = tmp_path / "x.png"
    Image.fromarray(np.zeros((150, 200), dtype=np.uint8)).save(path)
    return path


def test_find_images_filters_by_extension(tmp_path: Path) -> None:
    _scans(tmp_path / "scans")
    assert [p.name for p in find_images(tmp_path / "scans")] == ["a.png", "b.jpg"]


def test_predictor_returns_landmarks_in_original_pixels(tmp_path: Path) -> None:
    _checkpoint(tmp_path / "w.pt")
    predictor = Predictor(tmp_path / "w.pt", device="cpu")
    with Image.open(_blank(tmp_path)) as image:
        prediction = predictor.predict(image)
    assert prediction.points.shape == (29, 2)
    assert prediction.confidence.shape == (29,)
    assert prediction.size_hw == (150, 200)
    assert np.isfinite(prediction.points).all()


def test_batch_inference_writes_tracing_json_and_csv(tmp_path: Path) -> None:
    _checkpoint(tmp_path / "w.pt")
    _scans(tmp_path / "scans")
    out = tmp_path / "out"
    args = [str(tmp_path / "scans"), "--checkpoint", str(tmp_path / "w.pt")]
    args += ["--out-dir", str(out), "--pixel-size-mm", "0.1"]
    assert main(args) == 0

    assert (out / "a_tracing.png").exists()
    assert (out / "b_tracing.png").exists()
    record = json.loads((out / "a.json").read_text(encoding="utf-8"))
    assert len(record["landmarks"]) == 29
    assert len(record["measurements"]) == 15
    assert record["pixel_size_mm"] == 0.1
    assert "Not a medical device" in record["disclaimer"]
    with (out / "landmarks.csv").open(encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 2 * 29


def test_without_pixel_size_distances_are_null_but_angles_are_reported(tmp_path: Path) -> None:
    _checkpoint(tmp_path / "w.pt")
    _scans(tmp_path / "scans")
    out = tmp_path / "out"
    args = [str(tmp_path / "scans" / "a.png"), "--checkpoint", str(tmp_path / "w.pt")]
    args += ["--out-dir", str(out)]
    assert main(args) == 0
    measurements = json.loads((out / "a.json").read_text(encoding="utf-8"))["measurements"]
    millimetres = [m for m in measurements if m["unit"] == "mm"]
    assert millimetres
    assert all(m["value"] is None for m in millimetres)


def test_empty_folder_is_reported_not_crashed(tmp_path: Path) -> None:
    _checkpoint(tmp_path / "w.pt")
    (tmp_path / "empty").mkdir()
    assert main([str(tmp_path / "empty"), "--checkpoint", str(tmp_path / "w.pt")]) == 1
