import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
mlflow = pytest.importorskip("mlflow")
pytest.importorskip("timm")

from cephaloai.model import HeatmapNet  # noqa: E402
from cephaloai.registry import (  # noqa: E402
    CHAMPION,
    pull_model,
    register_baseline,
    show_versions,
)

REPORT = {
    "split": "test",
    "n_images": 150,
    "official": {"mre": 1.09, "std": 1.4, "n": 4350.0, "sdr_2": 87.4},
    "clean": {"mre": 1.08, "std": 1.4, "n": 4343.0, "sdr_2": 87.5},
    "per_landmark_mre_mm": {"A": 0.85, "N`": 1.04},
    "per_machine": {"ART Plus": {"n_images": 55.0, "mre": 1.41, "sdr_2": 81.8}},
    "worst_images": [],
}


def _checkpoint(path: Path) -> Path:
    model = HeatmapNet("resnet18", pretrained=False, decoder_channels=16)
    history = [
        {"epoch": 0.0, "train_loss": 0.05, "valid_mre": 12.0, "valid_clean_mre": 12.0},
        {"epoch": 1.0, "train_loss": 0.04, "valid_mre": 9.0, "valid_clean_mre": 9.0},
    ]
    config = {"backbone": "resnet18", "decoder_channels": "16", "epochs": "2", "lr": "0.0005"}
    state = {"model": model.state_dict(), "epoch": 1, "history": history, "config": config}
    torch.save(state, path)
    return path


def _inputs(tmp_path: Path) -> tuple[Path, Path, str]:
    report = tmp_path / "metrics.json"
    report.write_text(json.dumps(REPORT), encoding="utf-8")
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    return _checkpoint(tmp_path / "best_weights.pt"), report, uri


def test_baseline_is_replayed_and_registered_with_a_champion_alias(tmp_path: Path) -> None:
    checkpoint, report, uri = _inputs(tmp_path)
    result = register_baseline(
        checkpoint, report, tracking_uri=uri, artifact_root=tmp_path / "artifacts"
    )
    client = mlflow.MlflowClient(tracking_uri=uri)
    run = client.get_run(result["run_id"])
    assert run.data.params["backbone"] == "resnet18"
    assert run.data.tags["replayed"] == "true"
    assert len(client.get_metric_history(result["run_id"], "valid_mre")) == 2
    assert run.data.metrics["test_mre"] == pytest.approx(1.09)
    assert run.data.metrics["test_landmark_N_st_mre_mm"] == pytest.approx(1.04)
    artifacts = {item.path for item in client.list_artifacts(result["run_id"], "model")}
    assert artifacts == {"model/best_weights.pt", "model/model_card.json"}
    version = client.get_model_version_by_alias(result["name"], CHAMPION)
    assert str(version.version) == result["version"]
    assert result["version"] == "1"
    assert any("test_mre_mm=1.090" in line for line in show_versions(tracking_uri=uri))


def test_pull_returns_the_registered_weights(tmp_path: Path) -> None:
    checkpoint, report, uri = _inputs(tmp_path)
    register_baseline(checkpoint, report, tracking_uri=uri, artifact_root=tmp_path / "artifacts")
    target = pull_model(tmp_path / "models", tracking_uri=uri)
    assert target == tmp_path / "models" / "best_weights.pt"
    assert target.read_bytes() == checkpoint.read_bytes()


def test_registering_again_creates_version_two_and_moves_the_alias(tmp_path: Path) -> None:
    checkpoint, report, uri = _inputs(tmp_path)
    first = register_baseline(
        checkpoint, report, tracking_uri=uri, artifact_root=tmp_path / "artifacts"
    )
    second = register_baseline(
        checkpoint, report, tracking_uri=uri, artifact_root=tmp_path / "artifacts"
    )
    client = mlflow.MlflowClient(tracking_uri=uri)
    assert first["version"] == "1"
    assert second["version"] == "2"
    assert str(client.get_model_version_by_alias(second["name"], CHAMPION).version) == "2"
