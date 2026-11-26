"""Deterministic template extraction from calibrated 2560x1440 CN screenshots."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Tuple

import cv2

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.core.platform import configure_utf8_stdio, imread_unicode, imwrite_unicode

configure_utf8_stdio()

# Source screenshots in docs/assets/ (all 2560x1440 RGB)
SRC_161 = "微信图片_20261126143002_161_221.png"
SRC_164 = "微信图片_20261126143003_164_221.png"
SRC_165 = "微信图片_20261126143004_165_221.png"
SRC_167 = "微信图片_20261126143005_167_221.png"
SRC_172 = "微信图片_20261126143009_172_221.png"
SRC_173 = "微信图片_20261126143010_173_221.png"

# Center (cx, cy) for 52x52 inner race emblems
EMBLEM_SPECS: Dict[str, Tuple[str, int, int]] = {
    "badges/emblem_zerg.png": (SRC_161, 904, 273),
    "badges/emblem_neutral.png": (SRC_161, 1280, 273),
    "badges/emblem_protoss.png": (SRC_161, 1655, 273),
    "badges/emblem_terran.png": (SRC_164, 2011, 273),
}

# Center (cx, cy) of the badge whose top-above digit crop is [cy-68:cy-44, cx-14:cx+14] (24x28)
DIGIT_SPECS: Dict[str, Tuple[str, int, int]] = {
    "digits/tier_1.png": (SRC_161, 904, 273),
    "digits/tier_2.png": (SRC_167, 1325, 273),
    "digits/tier_3.png": (SRC_164, 2387, 273),
    "digits/tier_4.png": (SRC_165, 1480, 273),
    "digits/tier_5.png": (SRC_173, 1483, 199),
    "digits/tier_6.png": (SRC_172, 414, 781),
}


def extract_templates(assets_dir: Path, templates_dir: Path) -> Dict[str, Path]:
    """Extract all 11 badge, digit, and anchor PNG templates from docs/assets."""
    cache = {}

    def _load(filename: str):
        if filename not in cache:
            path = assets_dir / filename
            img = imread_unicode(path, cv2.IMREAD_COLOR)
            if img is None:
                raise FileNotFoundError(f"Missing reference screenshot: {path}")
            if img.shape[1] != 2560 or img.shape[0] != 1440:
                img = cv2.resize(img, (2560, 1440), interpolation=cv2.INTER_AREA)
            cache[filename] = img
        return cache[filename]

    written: Dict[str, Path] = {}

    for rel_path, (fname, cx, cy) in EMBLEM_SPECS.items():
        img = _load(fname)
        crop = img[cy - 26 : cy + 26, cx - 26 : cx + 26]
        out_path = templates_dir / rel_path
        if not imwrite_unicode(out_path, crop):
            raise RuntimeError(f"Failed to write template: {out_path}")
        written[rel_path] = out_path

    for rel_path, (fname, cx, cy) in DIGIT_SPECS.items():
        img = _load(fname)
        crop = img[cy - 68 : cy - 44, cx - 14 : cx + 14]
        out_path = templates_dir / rel_path
        if not imwrite_unicode(out_path, crop):
            raise RuntimeError(f"Failed to write template: {out_path}")
        written[rel_path] = out_path

    img161 = _load(SRC_161)
    anchor_crop = img161[1270:1399, 80:199]
    anchor_rel = "anchors/upgrade_button.png"
    anchor_path = templates_dir / anchor_rel
    if not imwrite_unicode(anchor_path, anchor_crop):
        raise RuntimeError(f"Failed to write template: {anchor_path}")
    written[anchor_rel] = anchor_path

    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract badge, digit, and anchor templates.")
    parser.add_argument(
        "--assets",
        type=Path,
        default=ROOT_DIR / "docs" / "assets",
        help="Path to docs/assets screenshot directory",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT_DIR / "data" / "templates",
        help="Output templates directory",
    )
    args = parser.parse_args()

    written = extract_templates(args.assets, args.output)
    print(f"[OK] Extracted {len(written)} templates into {args.output}:")
    for rel, path in written.items():
        print(f"  - {rel} -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
