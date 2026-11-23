from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image

from cephaloai.checks import plausibility_warnings
from cephaloai.data.aariz import IMAGE_SUFFIXES, LANDMARK_SYMBOLS
from cephaloai.data.heatmaps import decode_heatmaps
from cephaloai.data.imaging import normalize_intensity, resize_affine, resize_gray, to_gray_uint8
from cephaloai.data.targets import heatmap_to_original
from cephaloai.evaluate import load_model
from cephaloai.measurements import measure, measurement_dicts
from cephaloai.monitoring import confidence_statistics, image_statistics
from cephaloai.tracing import render_tracing

INPUT_SIZE = 768
STRIDE = 4
DISPLAY_MAX_SIDE = 1400
DISCLAIMER = (
    "Research prototype. Not a medical device. No clinical accuracy is claimed. "
    "Trained and evaluated only on the Aariz dataset (a single center)."
)


@dataclass
class Prediction:
    points: NDArray[np.float64]  # (29, 2) in ORIGINAL image pixels
    confidence: NDArray[np.float64]  # (29,) heatmap peak value per landmark
    size_hw: tuple[int, int]  # original (height, width)
    image_stats: dict[str, float]  # intensity summary of the resized input, for monitoring


class Predictor:
    """Loads a checkpoint once and predicts landmarks for PIL images."""

    def __init__(self, checkpoint: Path, device: str | None = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, state = load_model(checkpoint, self.device)
        self.checkpoint = checkpoint
        self.epoch = int(state["epoch"]) + 1

    def predict(self, image: Image.Image) -> Prediction:
        width, height = image.size
        resized = resize_gray(image, (INPUT_SIZE, INPUT_SIZE))
        tensor = torch.from_numpy(normalize_intensity(resized))[None, None].to(self.device)
        with torch.no_grad():
            output = self.model(tensor).float().cpu().numpy()
        points, confidence = decode_heatmaps(output[0])
        original = heatmap_to_original(points, (height, width), (INPUT_SIZE, INPUT_SIZE), STRIDE)
        return Prediction(original, confidence, (height, width), image_statistics(resized))


def find_images(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def analyze_image(
    predictor: Predictor, image: Image.Image, name: str, pixel_size_mm: float | None
) -> tuple[dict[str, Any], Image.Image]:
    """Predict, measure and render one image. Returns the JSON-ready record and the tracing."""
    prediction = predictor.predict(image)
    gray = to_gray_uint8(image)
    height, width = prediction.size_hw
    measurements = measure(prediction.points, pixel_size_mm)

    scale = min(1.0, DISPLAY_MAX_SIDE / max(height, width))
    display_hw = (round(height * scale), round(width * scale))
    shown = resize_gray(Image.fromarray(gray), display_hw)
    shown = np.asarray(np.rint(normalize_intensity(shown) * 255.0), dtype=np.uint8)
    points = resize_affine((height, width), display_hw).apply(prediction.points)
    warnings = plausibility_warnings(width, height, pixel_size_mm, measurements)
    notice = warnings[0] if pixel_size_mm is not None and warnings else None
    tracing = render_tracing(shown, points, measurements, notice)

    record: dict[str, Any] = {
        "image": name,
        "width": width,
        "height": height,
        "pixel_size_mm": pixel_size_mm,
        "model": {"checkpoint": predictor.checkpoint.name, "epoch": predictor.epoch},
        "landmarks": {
            symbol: {
                "x": round(float(prediction.points[i, 0]), 2),
                "y": round(float(prediction.points[i, 1]), 2),
                "confidence": round(float(prediction.confidence[i]), 4),
            }
            for i, symbol in enumerate(LANDMARK_SYMBOLS)
        },
        "measurements": measurement_dicts(measurements),
        "warnings": warnings,
        "diagnostics": {
            **prediction.image_stats,
            **confidence_statistics(prediction.confidence),
        },
        "disclaimer": DISCLAIMER,
    }
    return record, tracing


def trace_image(
    predictor: Predictor, path: Path, pixel_size_mm: float | None, out_dir: Path
) -> dict[str, Any]:
    """Analyze one file; writes <name>_tracing.png and <name>.json to out_dir."""
    with Image.open(path) as image:
        record, tracing = analyze_image(predictor, image, path.name, pixel_size_mm)
    out_dir.mkdir(parents=True, exist_ok=True)
    tracing.save(out_dir / f"{path.stem}_tracing.png")
    text = json.dumps(record, indent=2, allow_nan=False)  # strict JSON: NaN would raise here
    (out_dir / f"{path.stem}.json").write_text(text, encoding="utf-8")
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="an image file or a folder of images")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/inference"))
    parser.add_argument("--pixel-size-mm", type=float, default=None)
    args = parser.parse_args(argv)

    images = find_images(args.input)
    if not images:
        print(f"No images found in {args.input}")
        return 1
    predictor = Predictor(args.checkpoint)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "landmarks.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["image", "landmark", "x", "y", "confidence"])
        for path in images:
            record = trace_image(predictor, path, args.pixel_size_mm, args.out_dir)
            for symbol, values in record["landmarks"].items():
                writer.writerow([path.name, symbol, values["x"], values["y"], values["confidence"]])
            print(f"  traced {path.name}")
    print(f"Wrote {len(images)} tracing(s), JSON files and landmarks.csv to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
