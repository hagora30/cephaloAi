import csv
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from cephaloai.data.cache import build_cache  # noqa: E402
from cephaloai.data.manifest import build_manifest, write_manifest  # noqa: E402
from cephaloai.data.records import read_manifest  # noqa: E402
from cephaloai.evaluate import load_model, main  # noqa: E402
from cephaloai.model import HeatmapNet  # noqa: E402


def _checkpoint(path: Path) -> None:
    model = HeatmapNet("resnet18", pretrained=False, decoder_channels=16)
    config = {"backbone": "resnet18", "decoder_channels": "16"}
    torch.save({"model": model.state_dict(), "epoch": 4, "config": config}, path)


def test_load_model_rebuilds_the_network_from_the_checkpoint(tmp_path: Path) -> None:
    _checkpoint(tmp_path / "w.pt")
    model, state = load_model(tmp_path / "w.pt", "cpu")
    assert model.stride == 4
    assert state["epoch"] == 4
    assert not model.training


def test_evaluate_writes_metrics_predictions_and_overlays(mini_aariz: Path, tmp_path: Path) -> None:
    manifest, cache = tmp_path / "m.csv", tmp_path / "c.npy"
    write_manifest(build_manifest(mini_aariz), manifest)
    build_cache(mini_aariz, read_manifest(manifest), (64, 64), cache)
    _checkpoint(tmp_path / "w.pt")
    out = tmp_path / "eval"
    args = [str(tmp_path / "w.pt"), "--split", "valid", "--manifest", str(manifest)]
    args += ["--cache", str(cache), "--out-dir", str(out), "--overlays", "1"]
    assert main(args) == 0

    report = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert report["split"] == "valid"
    assert report["checkpoint_epoch"] == 5
    assert report["official"]["n"] == 29.0
    assert "ART Plus" in report["per_machine"]
    with (out / "predictions.csv").open(encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 29
    assert len(list((out / "overlays").glob("*.png"))) == 1
