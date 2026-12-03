"""Plot device-level test metrics from a saved CephaloAI evaluation report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def load_metrics(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        metrics = json.load(stream)
    if metrics.get("split") != "test":
        raise ValueError(f"Expected test metrics, got split={metrics.get('split')!r}")
    if not metrics.get("per_machine") or not metrics.get("clean"):
        raise ValueError("Metrics report must contain clean and per_machine results")
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=ROOT / "outputs/eval_test/metrics.json")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "docs/figures/test-device-performance.png"
    )
    args = parser.parse_args()
    report = load_metrics(args.metrics)
    devices = sorted(report["per_machine"].items(), key=lambda row: row[1]["mre"], reverse=True)
    names = [f"{name}  (n={int(values['n_images'])})" for name, values in devices]
    mre = [values["mre"] for _, values in devices]
    sdr = [values["sdr_2"] for _, values in devices]
    y = list(range(len(devices)))
    colors = {
        "paper": "#f5f4ef",
        "ink": "#25332f",
        "muted": "#69756e",
        "grid": "#d9ddd5",
        "mre": "#bd7744",
        "sdr": "#557565",
    }

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": colors["ink"],
            "axes.labelcolor": colors["muted"],
            "xtick.color": colors["muted"],
            "ytick.color": colors["ink"],
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.6), sharey=True)
    fig.patch.set_facecolor(colors["paper"])
    fig.subplots_adjust(left=0.22, right=0.97, top=0.77, bottom=0.16, wspace=0.34)
    fig.suptitle(
        "Test performance varies by imaging system",
        x=0.22,
        y=0.95,
        ha="left",
        fontsize=19,
        fontweight="bold",
        color=colors["ink"],
    )
    fig.text(
        0.22,
        0.885,
        "Aariz held-out test split · clean annotation mask · 150 images · 4,343 landmark pairs",
        ha="left",
        fontsize=10,
        color=colors["muted"],
    )

    panels = [
        (
            axes[0],
            mre,
            colors["mre"],
            "Mean radial error",
            "mm",
            2.35,
            report["clean"]["mre"],
            "lower is better",
            ".3f",
        ),
        (
            axes[1],
            sdr,
            colors["sdr"],
            "Within 2 mm",
            "%",
            112,
            report["clean"]["sdr_2"],
            "higher is better",
            ".1f",
        ),
    ]
    for ax, values, color, title, unit, xmax, reference, direction, fmt in panels:
        ax.set_facecolor(colors["paper"])
        ax.axvline(reference, color=colors["ink"], linestyle=(0, (4, 3)), linewidth=1.2)
        ax.barh(y, values, height=0.58, color=color, zorder=3)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=13)
        ax.set_xlabel(f"{unit}  ·  {direction}", labelpad=9)
        ax.set_xlim(0, xmax)
        ax.set_yticks(y, labels=names)
        ax.invert_yaxis()
        ax.xaxis.grid(True, color=colors["grid"], linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(colors["grid"])
        ax.tick_params(axis="y", length=0, pad=8)
        ax.tick_params(axis="x", length=0, pad=7)
        reference_label = f"overall {reference:{fmt}}{unit}"
        if unit == "mm":
            reference_label = f"overall {reference:{fmt}} {unit}"
        ax.text(
            reference,
            1.025,
            reference_label,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=colors["muted"],
        )
        for index, value in enumerate(values):
            ax.text(
                value + xmax * 0.018,
                index,
                f"{value:{fmt}}",
                va="center",
                fontsize=9,
                color=colors["ink"],
                bbox={"facecolor": colors["paper"], "edgecolor": "none", "pad": 1},
            )

    fig.text(
        0.22,
        0.045,
        "Device groups are small and uneven; interpret subgroup results cautiously. "
        "Dashed lines show overall clean-test metrics.",
        fontsize=8.5,
        color=colors["muted"],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
