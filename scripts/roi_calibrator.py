"""ROI calibration, preview overlay rendering, and template slot extraction tool."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.core.config import GameDataRepository
from src.core.platform import (
    configure_utf8_stdio,
    imread_unicode,
    imwrite_unicode,
    normalized_to_pixel_rect,
    select_roi_profile,
)

configure_utf8_stdio()


def _draw_group(
    canvas,
    rects,
    label_prefix: str,
    color: Tuple[int, int, int],
    width: int,
    height: int,
    offset_x: int,
    offset_y: int,
) -> None:
    items = rects.items() if isinstance(rects, dict) else enumerate(rects)
    for key, norm in items:
        px = normalized_to_pixel_rect(norm, width, height, offset_x, offset_y)
        cv2.rectangle(
            canvas,
            (px.x, px.y),
            (px.x + px.width, px.y + px.height),
            color,
            2,
        )
        cv2.putText(
            canvas,
            f"{label_prefix}:{key}",
            (px.x + 2, max(16, px.y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )


def preview_rois(image_path: Path, output_path: Path, data_dir: Path | None = None) -> Path:
    repo = GameDataRepository(data_dir)
    img = imread_unicode(image_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")

    height, width = img.shape[:2]
    profile = select_roi_profile(repo.roi_bundle, width, height)
    canvas = img.copy()

    _draw_group(
        canvas,
        profile.anchors,
        "anchor",
        (255, 255, 0),
        width,
        height,
        profile.offset_x,
        profile.offset_y,
    )
    _draw_group(
        canvas,
        profile.hud_fields,
        "hud",
        (255, 165, 0),
        width,
        height,
        profile.offset_x,
        profile.offset_y,
    )
    _draw_group(
        canvas,
        profile.shop_slots,
        "shop",
        (0, 220, 0),
        width,
        height,
        profile.offset_x,
        profile.offset_y,
    )
    _draw_group(
        canvas,
        profile.player_board_slots,
        "board",
        (255, 100, 100),
        width,
        height,
        profile.offset_x,
        profile.offset_y,
    )
    _draw_group(
        canvas,
        profile.player_hand_slots,
        "hand",
        (200, 100, 255),
        width,
        height,
        profile.offset_x,
        profile.offset_y,
    )

    imwrite_unicode(output_path, canvas)
    print(f"[OK] 已生成 ROI 预览图 ({width}x{height}): {output_path}")
    return output_path


def extract_slots(image_path: Path, output_dir: Path, data_dir: Path | None = None) -> List[Path]:
    repo = GameDataRepository(data_dir)
    img = imread_unicode(image_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")

    height, width = img.shape[:2]
    profile = select_roi_profile(repo.roi_bundle, width, height)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved: List[Path] = []
    groups = {
        "shop": profile.shop_slots,
        "board": profile.player_board_slots,
        "hand": profile.player_hand_slots,
    }
    stem = image_path.stem
    for group_name, rects in groups.items():
        for idx, norm in enumerate(rects):
            px = normalized_to_pixel_rect(
                norm, width, height, profile.offset_x, profile.offset_y
            )
            crop = img[px.y : px.y + px.height, px.x : px.x + px.width]
            out_file = output_dir / f"{stem}_{group_name}_{idx}.png"
            imwrite_unicode(out_file, crop)
            saved.append(out_file)

    print(f"[OK] 已导出 {len(saved)} 个槽位切片至: {output_dir}")
    return saved


def interactive_calibrate(image_path: Path, roi_json_path: Path) -> None:
    img = imread_unicode(image_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")

    height, width = img.shape[:2]
    with roi_json_path.open("r", encoding="utf-8") as fh:
        payload: Dict = json.load(fh)

    profile = payload["profiles"]["16_9_base"]
    print(f"[INFO] 正在标定 {width}x{height} 截图；框选后按 Enter/Space 确认，按 c 跳过/结束当前组。")

    def _select_list(group_title: str, max_items: int) -> List[Dict[str, float]]:
        items: List[Dict[str, float]] = []
        for idx in range(max_items):
            x, y, w, h = cv2.selectROI(f"{group_title} #{idx}", img, showCrosshair=True)
            cv2.destroyWindow(f"{group_title} #{idx}")
            if w <= 0 or h <= 0:
                break
            items.append(
                {
                    "x": round(x / width, 5),
                    "y": round(y / height, 5),
                    "w": round(w / width, 5),
                    "h": round(h / height, 5),
                }
            )
        return items

    shop = _select_list("shop_slot", 7)
    if shop:
        profile["shop_slots"] = shop
    board = _select_list("player_board_slot", 8)
    if board:
        profile["player_board_slots"] = board
    hand = _select_list("player_hand_slot", 8)
    if hand:
        profile["player_hand_slots"] = hand

    payload["calibrated"] = True
    payload["calibration_note"] = f"Calibrated from {image_path.name} ({width}x{height})"
    with roi_json_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    print(f"[OK] 已写回校准后的 ROI 配置: {roi_json_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="StarTavern Adjutant ROI 校准与槽位切片工具")
    parser.add_argument("--image", type=Path, required=True, help="实机游戏截图路径")
    parser.add_argument("--preview", type=Path, help="输出带 ROI 框线的预览图路径")
    parser.add_argument("--extract-slots", type=Path, help="按当前 ROI 批量裁切槽位图到指定目录")
    parser.add_argument("--interactive", action="store_true", help="启动 OpenCV 交互框选校准")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT_DIR / "data" / "roi_profiles.json",
        help="roi_profiles.json 路径",
    )
    args = parser.parse_args()

    if args.preview:
        preview_rois(args.image, args.preview)
    if args.extract_slots:
        extract_slots(args.image, args.extract_slots)
    if args.interactive:
        interactive_calibrate(args.image, args.output)
    if not (args.preview or args.extract_slots or args.interactive):
        parser.error("请至少指定 --preview、--extract-slots 或 --interactive 之一")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
