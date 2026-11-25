from __future__ import annotations

import argparse
import importlib
import json
import math
import re
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from cephaloai.data.aariz import symbol_key

DEFAULT_NAME = "cephaloai-landmarks"
DEFAULT_URI = "sqlite:///mlflow.db"
DEFAULT_EXPERIMENT = "cephaloai"
CHAMPION = "champion"
HYPERPARAMETERS = (
    "backbone",
    "pretrained",
    "decoder_channels",
    "epochs",
    "batch_size",
    "lr",
    "weight_decay",
    "sigma",
    "foreground_boost",
    "augment",
    "amp",
    "seed",
)


# ---------------------------------------------------------------- pure helpers (torch-free)


def hyperparameters(config: Mapping[str, Any]) -> dict[str, str]:
    """The training hyperparameters worth logging (no machine-specific paths)."""
    return {key: str(config[key]) for key in HYPERPARAMETERS if key in config}


def epoch_metrics(history: list[dict[str, float]]) -> list[tuple[int, dict[str, float]]]:
    """Per-epoch (step, metrics) pairs from the checkpoint history; non-finite values dropped."""
    result = []
    for entry in history:
        metrics = {
            key: float(value)
            for key, value in entry.items()
            if key != "epoch" and isinstance(value, int | float) and math.isfinite(value)
        }
        result.append((int(entry["epoch"]), metrics))
    return result


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")


def report_metrics(report: Mapping[str, Any], prefix: str = "test") -> dict[str, float]:
    """Flatten an evaluation report (metrics.json) into MLflow-safe metric names."""
    flat: dict[str, float] = {}
    for key, value in report["official"].items():
        if value is not None:
            flat[f"{prefix}_{key}"] = float(value)
    for key, value in report["clean"].items():
        if value is not None:
            flat[f"{prefix}_clean_{key}"] = float(value)
    for machine, stats in report["per_machine"].items():
        for key in ("mre", "sdr_2"):
            if stats.get(key) is not None:
                flat[f"{prefix}_machine_{_slug(machine)}_{key}"] = float(stats[key])
    for symbol, value in report["per_landmark_mre_mm"].items():
        if value is not None:
            flat[f"{prefix}_landmark_{symbol_key(symbol)}_mre_mm"] = float(value)
    return flat


def model_card(config: Mapping[str, Any], report: Mapping[str, Any], epoch: int) -> dict[str, Any]:
    """A machine-readable summary of what the model is, how it was evaluated and its limits."""
    machines = report["per_machine"]
    ranked = sorted(machines, key=lambda name: machines[name]["mre"], reverse=True)
    return {
        "model": {
            "task": "cephalometric landmark detection (29 landmarks, lateral cephalograms)",
            "architecture": f"{config.get('backbone')} backbone + FPN decoder, heatmap regression",
            "input": "grayscale image resized to 768x768; output stride 4",
            "selected_epoch": epoch,
        },
        "training": {**hyperparameters(config), "data": "Aariz, official 700/150/150 split"},
        "evaluation": {
            "split": report["split"],
            "n_images": report["n_images"],
            "official": report["official"],
            "clean_excluding_contested_landmarks": report["clean"],
            "weakest_machines": ranked[:2],
            "strongest_machines": ranked[-2:],
        },
        "intended_use": "Research and education. Not a medical device.",
        "limitations": [
            "Trained and evaluated only on Aariz, a single-center dataset; no external validation.",
            "Accuracy depends strongly on the X-ray machine (see per-machine results).",
            "Millimetre values need a correct pixel size; the service never guesses one.",
            "Annotators disagree by about 0.5 mm on average, a floor for any model.",
            "No clinical accuracy is claimed.",
        ],
        "provenance": {
            "weights": "fine-tuned from ImageNet-pretrained timm weights",
            "mlflow_run": "replayed from the saved training history and evaluation report",
            "license_status": "dataset and repository licenses not yet recorded: verify before "
            "redistributing weights",
        },
    }


# ------------------------------------------------------------------- MLflow (lazy imports)


def _mlflow() -> Any:
    return importlib.import_module("mlflow")


def load_checkpoint(path: Path) -> dict[str, Any]:
    torch = importlib.import_module("torch")
    state: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=True)
    return state


def register_baseline(
    checkpoint: Path,
    test_report_path: Path,
    name: str = DEFAULT_NAME,
    tracking_uri: str = DEFAULT_URI,
    experiment: str = DEFAULT_EXPERIMENT,
    artifact_root: Path | None = None,
) -> dict[str, str]:
    """Create the MLflow run and the registered model version; returns their identifiers."""
    mlflow = _mlflow()
    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.MlflowClient()

    state = load_checkpoint(checkpoint)
    report = json.loads(test_report_path.read_text(encoding="utf-8"))
    epoch = int(state["epoch"]) + 1
    card = model_card(state["config"], report, epoch)

    existing = client.get_experiment_by_name(experiment)
    if existing is not None:
        experiment_id = existing.experiment_id
    else:
        location = artifact_root.resolve().as_uri() if artifact_root is not None else None
        experiment_id = client.create_experiment(experiment, artifact_location=location)

    with mlflow.start_run(experiment_id=experiment_id, run_name="baseline-replay") as run:
        mlflow.set_tags(
            {
                "replayed": "true",
                "source": "Kaggle T4 training; history and results replayed from the checkpoint",
                "dataset": "Aariz",
            }
        )
        mlflow.log_params(hyperparameters(state["config"]))
        for step, metrics in epoch_metrics(state["history"]):
            mlflow.log_metrics(metrics, step=step)
        mlflow.log_metrics(report_metrics(report, "test"))
        mlflow.log_dict(report, "evaluation/test_metrics.json")
        mlflow.log_dict(card, "model/model_card.json")
        with tempfile.TemporaryDirectory() as folder:
            weights = Path(folder) / "best_weights.pt"
            shutil.copy(checkpoint, weights)
            mlflow.log_artifact(str(weights), artifact_path="model")
        run_id = run.info.run_id
        source = f"{run.info.artifact_uri}/model"

    exceptions = importlib.import_module("mlflow.exceptions")
    try:
        client.get_registered_model(name)
    except exceptions.MlflowException:
        client.create_registered_model(
            name, description="Heatmap-regression landmark detector for lateral cephalograms."
        )
    official = report["official"]
    version = client.create_model_version(
        name,
        source,
        run_id,
        tags={
            "dataset": "Aariz",
            "test_mre_mm": f"{official['mre']:.3f}",
            "test_sdr_2mm_pct": f"{official['sdr_2']:.1f}",
        },
        description=f"Epoch {epoch}; evaluated on the {report['split']} split.",
    )
    client.set_registered_model_alias(name, CHAMPION, version.version)
    return {"run_id": run_id, "name": name, "version": str(version.version)}


def pull_model(
    out_dir: Path,
    name: str = DEFAULT_NAME,
    alias: str = CHAMPION,
    tracking_uri: str = DEFAULT_URI,
) -> Path:
    """Download the weights of a registered model version to out_dir/best_weights.pt."""
    mlflow = _mlflow()
    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.MlflowClient()
    version = client.get_model_version_by_alias(name, alias)
    uri = client.get_model_version_download_uri(name, version.version)
    with tempfile.TemporaryDirectory() as folder:
        local = Path(mlflow.artifacts.download_artifacts(artifact_uri=uri, dst_path=folder))
        weights = next(local.glob("*.pt"))
        out_dir.mkdir(parents=True, exist_ok=True)
        target = out_dir / "best_weights.pt"
        shutil.copy(weights, target)
    return target


def show_versions(name: str = DEFAULT_NAME, tracking_uri: str = DEFAULT_URI) -> list[str]:
    mlflow = _mlflow()
    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.MlflowClient()
    lines = []
    for item in client.search_model_versions(f"name='{name}'"):
        tags = dict(item.tags)
        lines.append(
            f"{name} v{item.version}  aliases={sorted(item.aliases)}  "
            f"test_mre_mm={tags.get('test_mre_mm')}  run={item.run_id[:8]}"
        )
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("register", "show", "pull"):
        sub = commands.add_parser(command)
        sub.add_argument("--name", default=DEFAULT_NAME)
        sub.add_argument("--tracking-uri", default=DEFAULT_URI)
        if command == "register":
            sub.add_argument("--checkpoint", type=Path, required=True)
            sub.add_argument("--test-metrics", type=Path, required=True)
            sub.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
        if command == "pull":
            sub.add_argument("--alias", default=CHAMPION)
            sub.add_argument("--out", type=Path, default=Path("models"))
    args = parser.parse_args(argv)

    if args.command == "register":
        result = register_baseline(
            args.checkpoint, args.test_metrics, args.name, args.tracking_uri, args.experiment
        )
        print(f"Registered {result['name']} version {result['version']} (run {result['run_id']})")
        print(f"Alias '{CHAMPION}' now points to version {result['version']}.")
    elif args.command == "pull":
        target = pull_model(args.out, args.name, args.alias, args.tracking_uri)
        print(f"Wrote {target}")
    else:
        for line in show_versions(args.name, args.tracking_uri):
            print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
