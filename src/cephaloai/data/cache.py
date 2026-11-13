from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
from PIL import Image

from cephaloai.data.imaging import resize_gray
from cephaloai.data.records import Record, read_manifest


def build_cache(root: Path, records: list[Record], size_hw: tuple[int, int], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    cache = np.lib.format.open_memmap(
        output, mode="w+", dtype=np.uint8, shape=(len(records), *size_hw)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", Image.DecompressionBombWarning)
        for i, record in enumerate(records):
            with Image.open(root / record.image_path) as image:
                cache[i] = resize_gray(image, size_hw)
            if (i + 1) % 100 == 0 or i + 1 == len(records):
                print(f"  cached {i + 1}/{len(records)}")
    cache.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Aariz root folder")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path, help="output .npy file")
    parser.add_argument("--size", type=int, default=768, help="square output size in pixels")
    args = parser.parse_args(argv)
    records = read_manifest(args.manifest)
    build_cache(args.root, records, (args.size, args.size), args.output)
    print(f"Wrote {args.output} with shape ({len(records)}, {args.size}, {args.size}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
