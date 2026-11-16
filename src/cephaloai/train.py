from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from cephaloai.data.aariz import LANDMARK_SYMBOLS
from cephaloai.data.dataset import AarizDataset
from cephaloai.data.heatmaps import decode_heatmaps
from cephaloai.data.records import Record, read_manifest, split_records
from cephaloai.data.sample import SampleConfig
from cephaloai.data.targets import heatmap_to_original
from cephaloai.evaluation import Evaluation, build_evaluation
from cephaloai.model import HeatmapNet, heatmap_loss

STRIDE = 4


@dataclass
class TrainConfig:
    manifest: Path = Path("data/manifest.csv")
    cache: Path = Path("data/images_768.npy")
    out_dir: Path = Path("outputs/run")
    backbone: str = "hrnet_w32"
    pretrained: bool = True
    decoder_channels: int = 128
    epochs: int = 60
    batch_size: int = 4
    lr: float = 5e-4
    weight_decay: float = 1e-4
    sigma: float = 2.5
    foreground_boost: float = 50.0
    augment: bool = True
    amp: bool = True
    num_workers: int = 2
    seed: int = 0
    limit_train: int | None = None
    limit_valid: int | None = None
    resume: bool = True
    mlflow: bool = True
    mlflow_uri: str = "sqlite:///mlflow.db"
    experiment: str = "cephaloai"
    max_minutes: float | None = None
    smoke: bool = False
    input_size: int | None = None  # resize cached images on the fly (used by --smoke)

    def __post_init__(self) -> None:
        self.manifest = Path(self.manifest)
        self.cache = Path(self.cache)
        self.out_dir = Path(self.out_dir)


def smoke_config(config: TrainConfig) -> TrainConfig:
    """Tiny CPU configuration that exercises the whole pipeline in a few minutes."""
    return dataclasses.replace(
        config,
        backbone="resnet18",
        decoder_channels=32,
        epochs=40,
        batch_size=2,
        lr=5e-4,
        sigma=2.0,
        input_size=256,
        limit_train=6,
        num_workers=0,
        mlflow=False,
        amp=False,
        augment=False,
        resume=False,
        out_dir=Path("outputs/smoke"),
        smoke=True,
    )


def evaluate(
    model: HeatmapNet, dataset: AarizDataset, device: str, batch_size: int, num_workers: int
) -> Evaluation:
    """Predict every record of the dataset and measure the error in mm, in original pixels."""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    by_index = {record.index: record for record in dataset.records}
    ordered: list[Record] = []
    predictions: list[Any] = []
    with torch.no_grad():
        for batch in loader:
            output = model(batch["image"].to(device)).float().cpu().numpy()
            points, _ = decode_heatmaps(output)
            input_hw = (output.shape[2] * STRIDE, output.shape[3] * STRIDE)
            for b, index in enumerate(batch["index"].tolist()):
                record = by_index[index]
                size = (record.height, record.width)
                predictions.append(heatmap_to_original(points[b], size, input_hw, STRIDE))
                ordered.append(record)
    return build_evaluation(np.stack(predictions), ordered)


def save_checkpoint(path: Path, state: dict[str, Any]) -> None:
    """Write atomically: a crash mid-write must never destroy the previous checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


class Tracker:
    """Thin MLflow wrapper; every method is a no-op when tracking is disabled."""

    def __init__(self, config: TrainConfig, run_id: str | None) -> None:
        self.run_id = run_id
        self._mlflow: Any = None
        if not config.mlflow:
            return
        import mlflow

        mlflow.set_tracking_uri(config.mlflow_uri)
        mlflow.set_experiment(config.experiment)
        run = mlflow.start_run(run_id=run_id)
        self.run_id = run.info.run_id
        if run_id is None:
            params = {k: str(v) for k, v in dataclasses.asdict(config).items()}
            mlflow.log_params(params)
        self._mlflow = mlflow

    def log(self, metrics: dict[str, float], step: int) -> None:
        if self._mlflow is not None:
            finite = {k: v for k, v in metrics.items() if math.isfinite(v)}
            self._mlflow.log_metrics(finite, step=step)

    def log_file(self, path: Path) -> None:
        if self._mlflow is not None and path.exists():
            self._mlflow.log_artifact(str(path))

    def end(self) -> None:
        if self._mlflow is not None:
            self._mlflow.end_run()


def train(config: TrainConfig) -> dict[str, float]:
    torch.manual_seed(config.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = config.amp and device == "cuda"

    records = read_manifest(config.manifest)
    train_records = split_records(records, "train")[: config.limit_train]
    valid_records = split_records(records, "valid")[: config.limit_valid]
    if config.smoke:
        valid_records = train_records  # smoke = overfit: can the pipeline learn what it sees?
    if len(train_records) < config.batch_size:
        raise ValueError("fewer training images than the batch size")

    train_sample = SampleConfig(stride=STRIDE, sigma=config.sigma, augment=config.augment)
    eval_sample = dataclasses.replace(train_sample, augment=False)
    train_set = AarizDataset(
        train_records, config.cache, train_sample, seed=config.seed, input_size=config.input_size
    )
    valid_set = AarizDataset(valid_records, config.cache, eval_sample, input_size=config.input_size)

    model = HeatmapNet(
        config.backbone, pretrained=config.pretrained, decoder_channels=config.decoder_channels
    ).to(device)
    if model.stride != STRIDE:
        raise ValueError(f"model stride {model.stride} != {STRIDE}")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.epochs, eta_min=config.lr * 0.01
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    first = train_set[0]
    zero_loss = heatmap_loss(
        torch.zeros_like(first["heatmaps"])[None],
        first["heatmaps"][None],
        first["weights"][None],
        config.foreground_boost,
    )
    print(
        f"reference: a model predicting zeros everywhere scores a loss of {float(zero_loss):.5f}; "
        "a training loss stuck near that value means the model has collapsed"
    )

    out_dir = config.out_dir
    last_path, best_path = out_dir / "last.pt", out_dir / "best.pt"
    start_epoch, best_mre = 0, float("inf")
    history: list[dict[str, float]] = []
    run_id: str | None = None
    if config.resume and last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch = int(state["epoch"]) + 1
        best_mre = float(state["best_mre"])
        history = list(state["history"])
        run_id = state["run_id"]
        print(f"Resuming from epoch {start_epoch} ({last_path})")

    baseline_mre = float("nan")
    if config.smoke:
        baseline = evaluate(model, valid_set, device, config.batch_size, config.num_workers)
        baseline_mre = baseline.metrics("valid")["valid_mre"]
        print(f"smoke: initial MRE on the training subset: {baseline_mre:.1f} mm")

    tracker = Tracker(config, run_id)
    started = time.monotonic()
    result: dict[str, float] = history[-1] if history else {}
    try:
        for epoch in range(start_epoch, config.epochs):
            epoch_started = time.monotonic()
            train_set.set_epoch(epoch)
            loader = DataLoader(
                train_set,
                batch_size=config.batch_size,
                shuffle=True,
                num_workers=config.num_workers,
                generator=torch.Generator().manual_seed(config.seed + epoch),
                drop_last=True,
                pin_memory=device == "cuda",
            )
            model.train()
            total, steps = 0.0, 0
            for batch in loader:
                image = batch["image"].to(device)
                target = batch["heatmaps"].to(device)
                weights = batch["weights"].to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device, enabled=use_amp):
                    prediction = model(image)
                loss = heatmap_loss(prediction.float(), target, weights, config.foreground_boost)
                torch.autograd.backward(scaler.scale(loss))
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
                total += float(loss.item())
                steps += 1
            scheduler.step()

            evaluation = evaluate(model, valid_set, device, config.batch_size, config.num_workers)
            result = {"epoch": float(epoch), "train_loss": total / max(steps, 1)}
            result.update(evaluation.metrics("valid"))
            history.append(result)
            tracker.log(result, step=epoch)

            improved = result["valid_clean_mre"] < best_mre
            if improved:
                best_mre = result["valid_clean_mre"]
            state = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch,
                "best_mre": best_mre,
                "history": history,
                "run_id": tracker.run_id,
                "config": {k: str(v) for k, v in dataclasses.asdict(config).items()},
            }
            save_checkpoint(last_path, state)
            if improved:
                save_checkpoint(best_path, state)
            seconds = time.monotonic() - epoch_started
            print(
                f"epoch {epoch + 1}/{config.epochs}  loss {result['train_loss']:.5f}  "
                f"valid MRE {result['valid_mre']:.2f} mm (clean {result['valid_clean_mre']:.2f})  "
                f"SDR@2mm {result['valid_clean_sdr_2']:.1f}%  [{seconds:.0f}s]"
            )
            elapsed_min = (time.monotonic() - started) / 60.0
            if config.max_minutes is not None and elapsed_min >= config.max_minutes:
                print(f"Time limit after epoch {epoch + 1}; rerun the same command to resume.")
                break

        out_dir.mkdir(parents=True, exist_ok=True)
        report = out_dir / "valid_per_landmark_mre_mm.json"
        final = evaluate(model, valid_set, device, config.batch_size, config.num_workers)
        report.write_text(
            json.dumps(dict(zip(LANDMARK_SYMBOLS, final.per_landmark(), strict=True)), indent=2),
            encoding="utf-8",
        )
        tracker.log_file(report)
        tracker.log_file(best_path)
    finally:
        tracker.end()

    result["best_valid_clean_mre"] = best_mre
    if config.smoke:
        final_mre = result["valid_mre"]
        ok = final_mre < 0.5 * baseline_mre
        result["smoke_ok"] = 1.0 if ok else 0.0
        verdict = "SMOKE OK" if ok else "SMOKE FAILED"
        print(f"{verdict}: MRE {baseline_mre:.1f} mm -> {final_mre:.1f} mm")
    return result


def load_config(path: Path | None, overrides: dict[str, Any]) -> TrainConfig:
    data: dict[str, Any] = {}
    if path is not None:
        import yaml

        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    data.update({key: value for key, value in overrides.items() if value is not None})
    return TrainConfig(**data)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="YAML file with TrainConfig fields")
    parser.add_argument("--smoke", action="store_true", help="tiny CPU run to check the plumbing")
    parser.add_argument("--backbone")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--limit-train", type=int)
    parser.add_argument("--limit-valid", type=int)
    parser.add_argument("--max-minutes", type=float)
    parser.add_argument("--no-pretrained", dest="pretrained", action="store_const", const=False)
    parser.add_argument("--no-mlflow", dest="mlflow", action="store_const", const=False)
    parser.add_argument("--no-resume", dest="resume", action="store_const", const=False)
    args = parser.parse_args(argv)

    overrides = {k: v for k, v in vars(args).items() if k not in {"config", "smoke"}}
    config = load_config(args.config, overrides)
    if args.smoke:
        config = smoke_config(config)
    result = train(config)
    return 0 if not config.smoke or result.get("smoke_ok") == 1.0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
