from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from cephaloai.data.cache import build_cache  # noqa: E402
from cephaloai.data.manifest import build_manifest, write_manifest  # noqa: E402
from cephaloai.data.records import read_manifest  # noqa: E402
from cephaloai.train import TrainConfig, load_config, train  # noqa: E402


def _config(mini_aariz: Path, tmp_path: Path, out: str, **overrides: object) -> TrainConfig:
    manifest, cache = tmp_path / "m.csv", tmp_path / "c.npy"
    if not manifest.exists():
        write_manifest(build_manifest(mini_aariz), manifest)
        build_cache(mini_aariz, read_manifest(manifest), (64, 64), cache)
    values: dict[str, object] = {
        "manifest": manifest,
        "cache": cache,
        "out_dir": tmp_path / out,
        "backbone": "resnet18",
        "pretrained": False,
        "decoder_channels": 16,
        "epochs": 3,
        "batch_size": 1,
        "num_workers": 0,
        "amp": False,
        "mlflow": False,
    }
    values.update(overrides)
    return TrainConfig(**values)  # type: ignore[arg-type]


def _saved_epoch(path: Path) -> int:
    return int(torch.load(path, map_location="cpu", weights_only=True)["epoch"])


def test_training_writes_checkpoints_and_millimetre_metrics(
    mini_aariz: Path, tmp_path: Path
) -> None:
    config = _config(mini_aariz, tmp_path, "run", epochs=2)
    result = train(config)
    assert (config.out_dir / "last.pt").exists()
    assert (config.out_dir / "valid_per_landmark_mre_mm.json").exists()
    assert result["valid_mre"] > 0.0
    assert result["valid_n"] == 29.0


def test_time_limit_stops_training_and_leaves_a_resumable_checkpoint(
    mini_aariz: Path, tmp_path: Path
) -> None:
    config = _config(mini_aariz, tmp_path, "run", max_minutes=0.0)
    train(config)
    assert _saved_epoch(config.out_dir / "last.pt") == 0  # stopped after the first epoch


def test_resumed_training_matches_uninterrupted_training(mini_aariz: Path, tmp_path: Path) -> None:
    straight = _config(mini_aariz, tmp_path, "straight")
    train(straight)

    interrupted = _config(mini_aariz, tmp_path, "interrupted", max_minutes=0.0)
    train(interrupted)
    assert _saved_epoch(interrupted.out_dir / "last.pt") == 0
    train(_config(mini_aariz, tmp_path, "interrupted"))  # same command, no limit: resumes
    assert _saved_epoch(interrupted.out_dir / "last.pt") == 2

    a = torch.load(straight.out_dir / "last.pt", map_location="cpu", weights_only=True)["model"]
    b = torch.load(interrupted.out_dir / "last.pt", map_location="cpu", weights_only=True)["model"]
    assert a.keys() == b.keys()
    for key in a:
        if a[key].is_floating_point():
            assert torch.allclose(a[key], b[key], atol=1e-4), key
        else:
            assert torch.equal(a[key], b[key]), key


def test_config_file_values_are_overridden_by_flags(tmp_path: Path) -> None:
    pytest.importorskip("yaml")
    path = tmp_path / "c.yaml"
    path.write_text("epochs: 7\nbackbone: resnet18\n", encoding="utf-8")
    config = load_config(path, {"epochs": 9, "batch_size": None})
    assert config.epochs == 9
    assert config.backbone == "resnet18"
    assert config.batch_size == 4  # untouched default
