from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import DataLoader

from cephaloai.data.dataset import AarizDataset
from cephaloai.data.heatmaps import decode_heatmaps
from cephaloai.data.imaging import resize_affine
from cephaloai.data.records import Record, read_manifest, split_records
from cephaloai.data.sample import SampleConfig
from cephaloai.data.targets import heatmap_to_original
from cephaloai.evaluation import Evaluation, build_evaluation
from cephaloai.model import HeatmapNet
from cephaloai.overlay import draw_comparison
from cephaloai.report import build_metrics, prediction_rows, write_predictions_csv

STRIDE = 4


def load_model(checkpoint: Path, device: str) -> tuple[HeatmapNet, dict[str, Any]]:
    """Rebuild the network from the config stored in the checkpoint and load its weights."""
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    config = state["config"]
    model = HeatmapNet(
        config["backbone"], pretrained=False, decoder_channels=int(config["decoder_channels"])
    )
    model.load_state_dict(state["model"])
    model.to(device).eval()
    return model, state


def predict(
    model: HeatmapNet, dataset: AarizDataset, device: str, batch_size: int, num_workers: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Predicted landmarks in ORIGINAL pixels (N, L, 2) and heatmap peak confidences (N, L)."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    by_index = {record.index: record for record in dataset.records}
    points_out: list[Any] = []
    confidence_out: list[Any] = []
    with torch.no_grad():
        for batch in loader:
            output = model(batch["image"].to(device)).float().cpu().numpy()
            points, confidence = decode_heatmaps(output)
            input_hw = (output.shape[2] * STRIDE, output.shape[3] * STRIDE)
            for b, index in enumerate(batch["index"].tolist()):
                record = by_index[index]
                size = (record.height, record.width)
                points_out.append(heatmap_to_original(points[b], size, input_hw, STRIDE))
                confidence_out.append(confidence[b])
    return np.stack(points_out), np.stack(confidence_out)


def write_overlays(
    records: list[Record],
    points: NDArray[np.float64],
    evaluation: Evaluation,
    cache_path: Path,
    out_dir: Path,
    count: int,
) -> list[str]:
    """Save ground-truth vs prediction images for the `count` worst images."""
    cache = np.load(cache_path, mmap_mode="r")
    size_hw = (int(cache.shape[1]), int(cache.shape[2]))
    counts = evaluation.keep.sum(axis=1)
    totals = np.where(evaluation.keep, evaluation.errors, 0.0).sum(axis=1)
    mean = totals / np.maximum(counts, 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    names: list[str] = []
    for rank, i in enumerate(np.argsort(-mean)[:count]):
        record = records[i]
        to_input = resize_affine((record.height, record.width), size_hw)
        canvas = draw_comparison(
            np.asarray(cache[record.index]),
            to_input.apply(record.landmarks),
            to_input.apply(points[i]),
        )
        name = f"worst_{rank + 1:02d}_{record.ceph_id}_{mean[i]:.2f}mm.png"
        canvas.save(out_dir / name)
        names.append(name)
    return names


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--split", default="test", choices=["train", "valid", "test"])
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--cache", type=Path, default=Path("data/images_768.npy"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/eval"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--overlays", type=int, default=8, help="number of worst images to draw")
    args = parser.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, state = load_model(args.checkpoint, device)
    records = split_records(read_manifest(args.manifest), args.split)
    sample = SampleConfig(stride=STRIDE, sigma=2.5, augment=False)
    dataset = AarizDataset(records, args.cache, sample)
    epoch = int(state["epoch"]) + 1
    print(f"Evaluating {len(records)} {args.split} images on {device} (checkpoint epoch {epoch})")

    points, confidence = predict(model, dataset, device, args.batch_size, args.num_workers)
    evaluation = build_evaluation(points, records)
    report = build_metrics(evaluation, records, args.split)
    report["checkpoint"] = str(args.checkpoint)
    report["checkpoint_epoch"] = epoch

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    rows = prediction_rows(points, confidence, records, evaluation)
    write_predictions_csv(rows, args.out_dir / "predictions.csv")
    drawn = write_overlays(
        records, points, evaluation, args.cache, args.out_dir / "overlays", args.overlays
    )

    for name in ("official", "clean"):
        m = report[name]
        print(
            f"{name:9s} MRE {m['mre']:.3f} mm   SDR@2/2.5/3/4mm "
            f"{m['sdr_2']:.1f} {m['sdr_2.5']:.1f} {m['sdr_3']:.1f} {m['sdr_4']:.1f}"
        )
    print("per machine (clean landmarks):")
    for machine, stats in report["per_machine"].items():
        print(
            f"  {machine:22s} n={int(stats['n_images'] or 0):3d}  "
            f"MRE {stats['mre']:.2f} mm  SDR@2mm {stats['sdr_2']:.1f}%"
        )
    print(f"wrote {args.out_dir} ({len(drawn)} overlays)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
