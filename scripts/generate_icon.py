"""Generate StarCraft-themed PNG and multi-size Windows ICO icons for the app."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw

ROOT_DIR = Path(__file__).resolve().parents[1]
ICO_SIZES = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]


def _hexagon_points(cx: float, cy: float, radius: float, rotation_deg: float = -30.0):
    pts = []
    for i in range(6):
        ang = math.radians(rotation_deg + i * 60.0)
        pts.append((cx + radius * math.cos(ang), cy + radius * math.sin(ang)))
    return pts


def _apply_rounded_mask(img: Image.Image, radius: int = 44) -> Image.Image:
    rgba = img.convert("RGBA")
    w, h = rgba.size
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    draw.rounded_rectangle((0, 0, w - 1, h - 1), radius=radius, fill=255)
    existing_alpha = rgba.getchannel("A")
    combined = Image.composite(existing_alpha, Image.new("L", (w, h), 0), mask)
    rgba.putalpha(combined)
    return rgba


def _process_source_image(source_path: Path, size: int = 256) -> Image.Image:
    src = Image.open(source_path).convert("RGBA")
    w, h = src.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    cropped = src.crop((left, top, left + side, top + side))
    resized = cropped.resize((size, size), Image.Resampling.LANCZOS)
    return _apply_rounded_mask(resized, radius=44)


def _render_procedural_icon(size: int = 256) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    cx = cy = size / 2.0

    draw.polygon(
        _hexagon_points(cx, cy, 118.0),
        fill=(11, 18, 34, 255),
        outline=(56, 189, 248, 255),
        width=8,
    )
    draw.polygon(
        _hexagon_points(cx, cy, 96.0),
        fill=(18, 34, 62, 255),
        outline=(59, 130, 246, 220),
        width=4,
    )
    star_pts = [
        (cx, cy - 58),
        (cx + 16, cy - 16),
        (cx + 58, cy),
        (cx + 16, cy + 16),
        (cx, cy + 58),
        (cx - 16, cy + 16),
        (cx - 58, cy),
        (cx - 16, cy - 16),
    ]
    draw.polygon(star_pts, fill=(245, 197, 66, 255), outline=(254, 240, 138, 255), width=2)
    draw.ellipse(
        (cx - 15, cy - 15, cx + 15, cy + 15),
        fill=(56, 189, 248, 255),
        outline=(255, 255, 255, 230),
        width=3,
    )
    return img


def generate_icons(output_dir: Path, source_path: Optional[Path] = None) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    if source_path is not None:
        if not source_path.is_file():
            raise FileNotFoundError(f"Source icon image not found: {source_path}")
        img = _process_source_image(source_path, size=256)
    else:
        img = _render_procedural_icon(size=256)

    png_path = output_dir / "app_icon.png"
    ico_path = output_dir / "app_icon.ico"
    img.save(png_path, format="PNG")
    img.save(ico_path, format="ICO", sizes=ICO_SIZES)
    return png_path, ico_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate StarTavern Adjutant PNG & ICO icons.")
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help="Optional source PNG/JPG image to crop, round, and convert into app_icon.png/.ico",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT_DIR / "installer",
        help="Output directory for app_icon.png and app_icon.ico",
    )
    args = parser.parse_args()

    png_path, ico_path = generate_icons(args.output, source_path=args.source)
    print(f"[OK] Generated icons:\n  - {png_path}\n  - {ico_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
