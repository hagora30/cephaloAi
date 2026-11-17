from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from cephaloai.data.aariz import LANDMARK_SYMBOLS
from cephaloai.measurements import Measurement

SOFT_TISSUE = frozenset({"Pn", "Sn", "Ls", "Li", "N`", "Pog`"})
# Four cusp-tip points sit within a few pixels of each other; their labels would overlap.
UNLABELED = frozenset({"UMT", "LMT", "UPM", "LPM"})

# Reference lines: (landmark from, landmark to).
PLANES = (
    ("S", "N"),
    ("PNS", "ANS"),
    ("Go", "Me"),
    ("N", "A"),
    ("N", "B"),
    ("Pn", "Pog`"),
)

# Polylines through landmarks, in order.
OUTLINES = (
    ("N`", "Pn", "Sn", "Ls", "Li", "Pog`"),  # soft-tissue profile
    ("Co", "Ar", "Go", "Me", "Gn", "Pog", "B"),  # mandible
    ("PNS", "ANS", "A"),  # maxilla
)

HARD_COLOR = (255, 70, 70)
SOFT_COLOR = (80, 255, 120)
LABEL_COLOR = (255, 230, 60)
PLANE_COLOR = (255, 160, 40)
OUTLINE_COLOR = (70, 160, 255)
CAPTION = "Landmark-derived tracing - research prototype, not a medical device"


def _label(symbol: str) -> str:
    return symbol.replace("`", "'")


def _wrap(
    text: str, font: ImageFont.ImageFont | ImageFont.FreeTypeFont, max_width: float
) -> list[str]:
    """Greedy word wrap using the real rendered width of the text."""
    ruler = ImageDraw.Draw(Image.new("L", (1, 1)))
    lines: list[str] = []
    current = ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if not current or ruler.textlength(candidate, font=font) <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def render_tracing(
    image: NDArray[np.uint8],
    points: NDArray[np.float64],
    measurements: list[Measurement],
    notice: str | None = None,
) -> Image.Image:
    """image: (H, W) grayscale; points: (29, 2) landmarks in the pixel frame of this image.

    notice, if given, is drawn as a red banner above the caption (used for input warnings).
    """

    height = image.shape[0]
    canvas = Image.fromarray(image).convert("RGBA")
    where = {
        symbol: (float(points[i, 0]), float(points[i, 1]))
        for i, symbol in enumerate(LANDMARK_SYMBOLS)
    }
    line_width = max(1, height // 400)
    radius = max(3, height // 200)
    font_size = max(11, height // 55)
    font = ImageFont.load_default(size=font_size)

    draw = ImageDraw.Draw(canvas)
    for outline in OUTLINES:
        draw.line([where[s] for s in outline], fill=OUTLINE_COLOR, width=line_width + 1)
    for start, end in PLANES:
        draw.line([where[start], where[end]], fill=PLANE_COLOR, width=line_width)
    for symbol, (x, y) in where.items():
        color = SOFT_COLOR if symbol in SOFT_TISSUE else HARD_COLOR
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
    for symbol, (x, y) in where.items():
        if symbol in UNLABELED:
            continue
        draw.text((x + radius + 2, y - radius - 2), _label(symbol), fill=LABEL_COLOR, font=font)

    lines = [f"{m.name}: {m.value:.1f} {m.unit}" for m in measurements if m.value is not None]
    if lines:
        spacing = font_size + 4
        panel_width = int(max(draw.textlength(line, font=font) for line in lines)) + 16
        overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        overlay_draw = ImageDraw.Draw(overlay)
        overlay_draw.rectangle((0, 0, panel_width, spacing * len(lines) + 12), fill=(0, 0, 0, 170))
        for i, line in enumerate(lines):
            overlay_draw.text((8, 6 + i * spacing), line, fill=(255, 255, 255, 255), font=font)
        canvas = Image.alpha_composite(canvas, overlay)

    if notice:
        lines_of_notice = _wrap(notice, font, canvas.width - 16)
        spacing = font_size + 4
        banner_height = len(lines_of_notice) * spacing + 12
        top = height - font_size - 16 - banner_height
        banner = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        banner_draw = ImageDraw.Draw(banner)
        banner_draw.rectangle((0, top, canvas.width, top + banner_height), fill=(170, 20, 20, 225))
        for i, line in enumerate(lines_of_notice):
            banner_draw.text((8, top + 6 + i * spacing), line, fill=(255, 255, 255, 255), font=font)
        canvas = Image.alpha_composite(canvas, banner)

    caption_draw = ImageDraw.Draw(canvas)
    caption_draw.text((8, height - font_size - 8), CAPTION, fill=(200, 200, 200), font=font)
    return canvas.convert("RGB")
