from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from cephaloai.data.imaging import resize_affine
from cephaloai.data.records import read_manifest


def draw_landmarks(
    image: NDArray[np.uint8],
    points_xy: NDArray[np.float64],
    contested: NDArray[np.bool_],
    radius: int = 4,
) -> Image.Image:
    canvas = Image.fromarray(image).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    for (x, y), bad in zip(points_xy, contested, strict=True):
        color = (255, 60, 60) if bad else (60, 255, 60)
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=color, width=1)
    return canvas


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("cache", type=Path, help="image cache .npy (cephaloai.data.cache)")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--per-machine", type=int, default=1)
    args = parser.parse_args(argv)

    records = read_manifest(args.manifest)
    cache = np.load(args.cache, mmap_mode="r")
    size_hw = (int(cache.shape[1]), int(cache.shape[2]))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    taken: dict[str, int] = {}
    for record in records:
        if taken.get(record.machine, 0) >= args.per_machine:
            continue
        taken[record.machine] = taken.get(record.machine, 0) + 1
        points = resize_affine((record.height, record.width), size_hw).apply(record.landmarks)
        canvas = draw_landmarks(np.asarray(cache[record.index]), points, record.contested)
        name = f"{record.machine.replace(' ', '_')}_{record.ceph_id}.png"
        canvas.save(args.output_dir / name)
        print(f"  wrote {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
