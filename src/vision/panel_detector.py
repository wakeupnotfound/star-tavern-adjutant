"""Detector for 2D 386x494 card detail popups and modal reward panels."""

from __future__ import annotations

from typing import Callable, List, Optional

import cv2
import numpy as np

from src.core.models import PixelRect
from src.vision.models import DetectedPanel, PanelKind
from src.vision.ocr_engine import LocalOcrEngine


def _iou(a: PixelRect, b: PixelRect) -> float:
    ax2, ay2 = a.x + a.width, a.y + a.height
    bx2, by2 = b.x + b.width, b.y + b.height
    ix1, iy1 = max(a.x, b.x), max(a.y, b.y)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = a.width * a.height + b.width * b.height - inter
    return inter / max(1, union)


class PanelDetector:
    """Finds 2D bordered card panels (shop/board tooltips and triple/mutation/upgrade modals)."""

    def __init__(
        self,
        ocr: Optional[LocalOcrEngine] = None,
        known_title_matcher: Optional[Callable[[PanelKind, str], bool]] = None,
    ) -> None:
        self.ocr = ocr
        self.known_title_matcher = known_title_matcher

    def detect(
        self,
        frame: np.ndarray,
        enable_ocr: bool = True,
    ) -> List[DetectedPanel]:
        if frame is None or frame.size == 0:
            return []

        h, w = frame.shape[:2]
        # SC2 scales 2D card popups/modals uniformly with viewport height across 16:9, 16:10, and 21:9.
        scale = h / 1440.0

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        blue_border = (
            (hsv[:, :, 0] >= 80)
            & (hsv[:, :, 0] <= 118)
            & (hsv[:, :, 1] >= 115)
            & (hsv[:, :, 2] >= 150)
        )
        gold_border = (
            (hsv[:, :, 0] >= 10)
            & (hsv[:, :, 0] <= 28)
            & (hsv[:, :, 1] >= 140)
            & (hsv[:, :, 2] >= 160)
        )
        green_border = (
            (hsv[:, :, 0] >= 46)
            & (hsv[:, :, 0] <= 79)
            & (hsv[:, :, 1] >= 100)
            & (hsv[:, :, 2] >= 120)
        )
        border_mask = (blue_border | gold_border | green_border).astype(np.uint8) * 255
        contours, _ = cv2.findContours(border_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        min_w, max_w = int(round(340 * scale)), int(round(435 * scale))
        min_h, max_h = int(round(445 * scale)), int(round(550 * scale))

        raw_rects: List[PixelRect] = []
        for cnt in contours:
            rx, ry, rw, rh = cv2.boundingRect(cnt)
            if min_w <= rw <= max_w and min_h <= rh <= max_h:
                raw_rects.append(PixelRect(x=rx, y=ry, width=rw, height=rh))

        # Deduplicate overlapping contours.
        raw_rects.sort(key=lambda r: (r.x, r.y))
        deduped: List[PixelRect] = []
        for rect in raw_rects:
            if any(_iou(rect, prev) > 0.5 for prev in deduped):
                continue
            deduped.append(rect)

        if not deduped:
            return []

        # Determine golden vs blue border per panel.
        is_golden_flags: List[bool] = []
        teal_ratios: List[float] = []
        band_px = max(2, int(round(6 * scale)))
        for rect in deduped:
            patch_g = gold_border[rect.y : rect.y + rect.height, rect.x : rect.x + rect.width]
            patch_b = blue_border[rect.y : rect.y + rect.height, rect.x : rect.x + rect.width]
            # Sample perimeter mask
            perim = np.zeros(patch_g.shape, dtype=bool)
            perim[:band_px, :] = True
            perim[-band_px:, :] = True
            perim[:, :band_px] = True
            perim[:, -band_px:] = True
            g_cnt = int(np.sum(patch_g[perim]))
            b_cnt = int(np.sum(patch_b[perim]))
            is_golden_flags.append(g_cnt > b_cnt)

            # Check teal/green border hue (H in [78, 96]) to help distinguish upgrade/alliance modals.
            patch_h = hsv[rect.y : rect.y + rect.height, rect.x : rect.x + rect.width, 0]
            patch_s = hsv[rect.y : rect.y + rect.height, rect.x : rect.x + rect.width, 1]
            patch_v = hsv[rect.y : rect.y + rect.height, rect.x : rect.x + rect.width, 2]
            teal = (patch_h >= 78) & (patch_h <= 96) & (patch_s >= 110) & (patch_v >= 130)
            teal_ratios.append(float(np.mean(teal[perim])))

        panel_kind = self._classify_modal_kind(
            frame=frame,
            rects=deduped,
            is_golden_flags=is_golden_flags,
            teal_ratios=teal_ratios,
            scale_y=scale,
            enable_ocr=enable_ocr,
        )

        desc_kinds = {
            PanelKind.UPGRADE_MODAL,
            PanelKind.ALLIANCE_MODAL,
            PanelKind.TRIPLE_MODAL,
            PanelKind.MUTATION_MODAL,
        }
        panels: List[DetectedPanel] = []
        matcher = self.known_title_matcher
        for rect, is_gold in zip(deduped, is_golden_flags):
            raw_title = ""
            raw_desc = ""
            conf = 0.0
            if enable_ocr and self.ocr is not None and self.ocr.available:
                tx0 = rect.x + int(round(rect.width * 0.12))
                tx1 = rect.x + int(round(rect.width * 0.88))
                ty0 = rect.y + int(round(rect.height * 0.03))
                ty1 = rect.y + int(round(rect.height * 0.15))
                title_crop = frame[ty0:ty1, tx0:tx1]
                raw_title, conf = self.ocr.read_title_fast(title_crop)
                need_desc = panel_kind in desc_kinds and (
                    matcher is None or not raw_title or not matcher(panel_kind, raw_title)
                )
                if need_desc:
                    dx0 = rect.x + int(round(rect.width * 0.06))
                    dx1 = rect.x + int(round(rect.width * 0.94))
                    dy0 = rect.y + int(round(rect.height * 0.20))
                    dy1 = rect.y + int(round(rect.height * 0.90))
                    desc_crop = frame[dy0:dy1, dx0:dx1]
                    raw_desc, _ = self.ocr.read_text(desc_crop)
            panels.append(
                DetectedPanel(
                    kind=panel_kind,
                    rect=rect,
                    is_golden=is_gold,
                    raw_title=raw_title,
                    raw_desc=raw_desc,
                    confidence=round(min(1.0, max(0.0, conf)), 3),
                )
            )
        return panels

    def _classify_modal_kind(
        self,
        frame: np.ndarray,
        rects: List[PixelRect],
        is_golden_flags: List[bool],
        teal_ratios: List[float],
        scale_y: float,
        enable_ocr: bool,
    ) -> PanelKind:
        h, w = frame.shape[:2]
        if len(rects) >= 2:
            ys = [r.y for r in rects]
            if max(ys) - min(ys) <= int(round(30 * scale_y)):
                avg_y = sum(ys) / len(ys)
                if enable_ocr and self.ocr is not None and self.ocr.available:
                    hy0 = max(0, int(round(avg_y - 95 * scale_y)))
                    hy1 = max(hy0 + 1, int(round(avg_y - 10 * scale_y)))
                    hx0, hx1 = int(round(0.35 * w)), int(round(0.65 * w))
                    header_crop = frame[hy0:hy1, hx0:hx1]
                    header_text, _ = self.ocr.read_title_fast(header_crop)
                    if "三连" in header_text:
                        return PanelKind.TRIPLE_MODAL
                    if "突变" in header_text:
                        return PanelKind.MUTATION_MODAL
                    if "升级" in header_text:
                        return PanelKind.UPGRADE_MODAL
                    if "古老" in header_text or "学识" in header_text or "联盟" in header_text:
                        return PanelKind.ALLIANCE_MODAL
                    if "选择卡牌" in header_text or "发现" in header_text or "选择" in header_text:
                        return PanelKind.TRIPLE_MODAL

                # Deterministic visual fallback when OCR is disabled or header missed.
                if avg_y <= 458 * scale_y:
                    return PanelKind.ALLIANCE_MODAL
                if len(rects) == 3:
                    return PanelKind.MUTATION_MODAL
                if sum(1 for r in teal_ratios if r >= 0.35) >= 3:
                    return PanelKind.UPGRADE_MODAL
                return PanelKind.TRIPLE_MODAL

        if len(rects) == 1:
            r = rects[0]
            if is_golden_flags[0] or r.y >= int(round(0.48 * h)):
                return PanelKind.BOARD_DETAIL
            return PanelKind.SHOP_DETAIL

        return PanelKind.UNKNOWN
