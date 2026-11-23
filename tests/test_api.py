import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from cephaloai.api import create_app  # noqa: E402
from cephaloai.model import HeatmapNet  # noqa: E402
from cephaloai.monitoring import read_logs  # noqa: E402


def _checkpoint(path: Path) -> Path:
    model = HeatmapNet("resnet18", pretrained=False, decoder_channels=16)
    config = {"backbone": "resnet18", "decoder_channels": "16"}
    torch.save({"model": model.state_dict(), "epoch": 2, "config": config}, path)
    return path


def _png() -> bytes:
    pixels = np.random.default_rng(0).integers(0, 255, (128, 160), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue()


def test_health_reports_the_loaded_model(tmp_path: Path) -> None:
    with TestClient(create_app(_checkpoint(tmp_path / "w.pt"))) as client:
        response = client.get("/health")
    body = response.json()
    assert response.status_code == 200
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_epoch"] == 3
    assert body["checkpoint"] == "w.pt"


def test_health_is_unavailable_when_the_weights_are_missing(tmp_path: Path) -> None:
    with TestClient(create_app(tmp_path / "missing.pt")) as client:
        health = client.get("/health")
        predict = client.post("/predict", files={"file": ("a.png", _png(), "image/png")})
    assert health.status_code == 503
    assert health.json()["model_loaded"] is False
    assert "FileNotFoundError" in health.json()["error"]
    assert predict.status_code == 503


def test_predict_returns_landmarks_measurements_and_warnings(tmp_path: Path) -> None:
    with TestClient(create_app(_checkpoint(tmp_path / "w.pt"))) as client:
        response = client.post(
            "/predict",
            files={"file": ("a.png", _png(), "image/png")},
            data={"pixel_size_mm": "0.1"},
        )
    body = response.json()
    assert response.status_code == 200
    assert len(body["landmarks"]) == 29
    assert len(body["measurements"]) == 15
    assert isinstance(body["warnings"], list)
    assert body["processing_ms"] >= 0
    assert body["model"]["checkpoint"] == "w.pt"  # the file name only, never a server path
    assert "Not a medical device" in body["disclaimer"]


def test_without_a_pixel_size_millimetres_are_null_and_explained(tmp_path: Path) -> None:
    with TestClient(create_app(_checkpoint(tmp_path / "w.pt"))) as client:
        response = client.post("/predict", files={"file": ("a.png", _png(), "image/png")})
    body = response.json()
    millimetres = [m for m in body["measurements"] if m["unit"] == "mm"]
    assert millimetres
    assert all(m["value"] is None for m in millimetres)
    assert "pixel_size_mm was not provided" in body["warnings"][0]


def test_trace_returns_a_png_image(tmp_path: Path) -> None:
    with TestClient(create_app(_checkpoint(tmp_path / "w.pt"))) as client:
        response = client.post("/trace", files={"file": ("a.png", _png(), "image/png")})
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.content.startswith(b"\x89PNG")


def test_unreadable_and_oversized_uploads_are_rejected(tmp_path: Path) -> None:
    checkpoint = _checkpoint(tmp_path / "w.pt")
    with TestClient(create_app(checkpoint)) as client:
        bad = client.post("/predict", files={"file": ("x.png", b"not an image", "image/png")})
    with TestClient(create_app(checkpoint, max_upload_bytes=100)) as client:
        big = client.post("/predict", files={"file": ("a.png", _png(), "image/png")})
    assert bad.status_code == 400
    assert big.status_code == 413


def test_invalid_pixel_size_is_a_validation_error(tmp_path: Path) -> None:
    with TestClient(create_app(_checkpoint(tmp_path / "w.pt"))) as client:
        response = client.post(
            "/predict",
            files={"file": ("a.png", _png(), "image/png")},
            data={"pixel_size_mm": "-1"},
        )
    assert response.status_code == 422


def test_batch_reports_each_file_separately(tmp_path: Path) -> None:
    files = [
        ("files", ("good.png", _png(), "image/png")),
        ("files", ("bad.png", b"junk", "image/png")),
    ]
    with TestClient(create_app(_checkpoint(tmp_path / "w.pt"))) as client:
        response = client.post("/predict/batch", files=files)
    results = response.json()["results"]
    assert response.status_code == 200
    assert len(results[0]["landmarks"]) == 29
    assert results[1] == {"image": "bad.png", "error": "the file is not a readable image"}


def test_requests_are_logged_without_file_names_and_stats_are_exposed(tmp_path: Path) -> None:
    log_dir = tmp_path / "logs"
    with TestClient(create_app(_checkpoint(tmp_path / "w.pt"), log_dir=log_dir)) as client:
        client.post(
            "/predict",
            files={"file": ("secret-name.png", _png(), "image/png")},
            data={"pixel_size_mm": "0.1"},
        )
        client.post("/predict", files={"file": ("x.png", b"bad", "image/png")})
        client.get("/health")  # not a monitored endpoint
        stats = client.get("/stats").json()
    records = read_logs(log_dir)
    assert [r["status"] for r in records] == [200, 400]
    image = records[0]["images"][0]
    assert image["pixel_size_provided"] is True
    assert {"width", "height", "intensity_mean", "confidence_min"} <= set(image)
    assert "secret-name" not in json.dumps(records)
    assert stats["requests"] == 2
    assert stats["failures"] == 1
    assert stats["window"] == 1
    assert stats["request_logging"] is True
