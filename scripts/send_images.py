from __future__ import annotations

import argparse
import io
from pathlib import Path

import httpx
from PIL import Image, ImageEnhance

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--pixel-size-mm", type=float, default=None)
    parser.add_argument("--repeat", type=int, default=1, help="send the folder this many times")
    parser.add_argument("--brightness", type=float, default=1.0, help="1.0 = unchanged")
    args = parser.parse_args()

    paths = sorted(p for p in args.folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    form = {"pixel_size_mm": str(args.pixel_size_mm)} if args.pixel_size_mm else {}
    sent = ok = 0
    with httpx.Client(timeout=300) as client:
        for _ in range(args.repeat):
            for path in paths:
                with Image.open(path) as source:
                    image = source.convert("L")
                if args.brightness != 1.0:
                    image = ImageEnhance.Brightness(image).enhance(args.brightness)
                buffer = io.BytesIO()
                image.save(buffer, format="PNG")
                files = {"file": (path.name, buffer.getvalue(), "image/png")}
                response = client.post(f"{args.url}/predict", files=files, data=form)
                sent += 1
                ok += response.status_code == 200
    print(f"sent {sent} requests, {ok} succeeded")
    return 0 if ok == sent else 1


if __name__ == "__main__":
    raise SystemExit(main())
