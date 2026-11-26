"""Scale-invariant detector for 77x77 circular card badges and tier digits (1-6)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.core.models import PixelRect, Race
from src.core.platform import imread_unicode
from src.vision.models import DetectedBadge


class BadgeDetector:
    """Detects floating Race+Tier circular badges across panned shop & board views."""

    EMBLEM_FILES: Dict[Race, str] = {
        Race.ZERG: "badges/emblem_zerg.png",
        Race.NEUTRAL: "badges/emblem_neutral.png",
        Race.PROTOSS: "badges/emblem_protoss.png",
        Race.TERRAN: "badges/emblem_terran.png",
    }

    def __init__(
        self,
        templates_dir: Path,
        match_threshold: float = 0.68,
        ring_min_coverage: float = 0.22,
    ) -> None:
        self.templates_dir = Path(templates_dir)
        self.match_threshold = match_threshold
        self.ring_min_coverage = ring_min_coverage

        self._emblems_v: Dict[Race, np.ndarray] = {}
        for race, rel in self.EMBLEM_FILES.items():
            img = imread_unicode(self.templates_dir / rel, cv2.IMREAD_COLOR)
            if img is None:
                raise FileNotFoundError(f"Missing badge emblem template: {self.templates_dir / rel}")
            self._emblems_v[race] = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 2]

        self._digit_grays: Dict[int, np.ndarray] = {}
        for tier in range(1, 7):
            rel = f"digits/tier_{tier}.png"
            img = imread_unicode(self.templates_dir / rel, cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise FileNotFoundError(f"Missing tier digit template: {self.templates_dir / rel}")
            self._digit_grays[tier] = img

        self._scaled_cache: Dict[float, Tuple[Dict[Race, np.ndarray], Dict[int, np.ndarray], np.ndarray]] = {}

    def _get_scaled_assets(
        self, scale: float
    ) -> Tuple[Dict[Race, np.ndarray], Dict[int, np.ndarray], np.ndarray]:
        key = round(scale, 3)
        if key in self._scaled_cache:
            return self._scaled_cache[key]

        emblems: Dict[Race, np.ndarray] = {}
        for race, tmpl in self._emblems_v.items():
            th, tw = tmpl.shape[:2]
            nw = max(8, int(round(tw * scale)))
            nh = max(8, int(round(th * scale)))
            interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
            emblems[race] = cv2.resize(tmpl, (nw, nh), interpolation=interp)

        digits: Dict[int, np.ndarray] = {}
        for tier, tmpl in self._digit_grays.items():
            th, tw = tmpl.shape[:2]
            nw = max(6, int(round(tw * scale)))
            nh = max(6, int(round(th * scale)))
            interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
            digits[tier] = cv2.resize(tmpl, (nw, nh), interpolation=interp)

        # Precompute annular mask at r in [30*scale, 39*scale] inside a square patch.
        r_outer = max(12, int(round(41 * scale)))
        yy, xx = np.ogrid[-r_outer : r_outer + 1, -r_outer : r_outer + 1]
        dist2 = xx * xx + yy * yy
        ring_mask = (dist2 >= (29.0 * scale) ** 2) & (dist2 <= (39.5 * scale) ** 2)

        self._scaled_cache[key] = (emblems, digits, ring_mask)
        return emblems, digits, ring_mask

    @staticmethod
    def _point_in_rects(x: int, y: int, rects: List[PixelRect]) -> bool:
        for r in rects:
            if r.x <= x <= (r.x + r.width) and r.y <= y <= (r.y + r.height):
                return True
        return False

    def _classify_ring(
        self,
        hsv_frame: np.ndarray,
        cx: int,
        cy: int,
        ring_mask: np.ndarray,
    ) -> Tuple[bool, bool]:
        """Return (is_valid_ring, is_golden) by sampling the badge outer ring."""
        h, w = hsv_frame.shape[:2]
        r_outer = ring_mask.shape[0] // 2
        x0, x1 = cx - r_outer, cx + r_outer + 1
        y0, y1 = cy - r_outer, cy + r_outer + 1
        if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
            return False, False

        patch = hsv_frame[y0:y1, x0:x1]
        ring_pixels = patch[ring_mask]
        if ring_pixels.size == 0:
            return False, False

        hue = ring_pixels[:, 0]
        sat = ring_pixels[:, 1]
        val = ring_pixels[:, 2]

        blue_ratio = float(np.mean((hue >= 95) & (hue <= 122) & (sat >= 100) & (val >= 110)))
        gold_ratio = float(np.mean((hue >= 5) & (hue <= 30) & (sat >= 110) & (val >= 120)))

        if max(blue_ratio, gold_ratio) < self.ring_min_coverage:
            return False, False
        return True, gold_ratio > blue_ratio

    def _match_tier_digit(
        self,
        gray_frame: np.ndarray,
        cx: int,
        cy: int,
        scale: float,
        digits: Dict[int, np.ndarray],
    ) -> int:
        h, w = gray_frame.shape[:2]
        y0 = max(0, cy - int(round(72 * scale)))
        y1 = min(h, cy - int(round(40 * scale)))
        x0 = max(0, cx - int(round(18 * scale)))
        x1 = min(w, cx + int(round(18 * scale)))
        patch = gray_frame[y0:y1, x0:x1]

        best_tier = 1
        best_score = -1.0
        for tier, tmpl in digits.items():
            th, tw = tmpl.shape[:2]
            if patch.shape[0] < th or patch.shape[1] < tw:
                continue
            res = cv2.matchTemplate(patch, tmpl, cv2.TM_CCOEFF_NORMED)
            score = float(res.max())
            if score > best_score:
                best_score = score
                best_tier = tier
        return best_tier

    def detect(
        self,
        frame: np.ndarray,
        exclude_rects: Optional[List[PixelRect]] = None,
    ) -> Tuple[List[DetectedBadge], List[DetectedBadge]]:
        if frame is None or frame.size == 0:
            return [], []

        h, w = frame.shape[:2]
        scale = h / 1440.0
        emblems, digits, ring_mask = self._get_scaled_assets(scale)

        y_start = int(round(0.10 * h))
        y_end = int(round(0.80 * h))
        band = frame[y_start:y_end, :]
        hsv_band = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
        v_band = hsv_band[:, :, 2]

        # Collect peaks across all 4 race emblems using 0.5x coarse search + 1.0x local refinement.
        coarse_scale = 0.5
        v_coarse = cv2.resize(
            v_band,
            (max(1, int(round(v_band.shape[1] * coarse_scale))), max(1, int(round(v_band.shape[0] * coarse_scale)))),
            interpolation=cv2.INTER_AREA,
        )
        margin = max(4, int(round(6 * scale)))
        candidates: List[Tuple[float, int, int, Race]] = []
        for race, tmpl in emblems.items():
            th, tw = tmpl.shape[:2]
            if v_band.shape[0] < th or v_band.shape[1] < tw:
                continue
            ctw = max(6, int(round(tw * coarse_scale)))
            cth = max(6, int(round(th * coarse_scale)))
            tmpl_coarse = cv2.resize(tmpl, (ctw, cth), interpolation=cv2.INTER_AREA)
            if v_coarse.shape[0] < cth or v_coarse.shape[1] < ctw:
                continue
            res_c = cv2.matchTemplate(v_coarse, tmpl_coarse, cv2.TM_CCOEFF_NORMED)
            ys, xs = np.where(res_c >= max(0.55, self.match_threshold - 0.10))
            # Group coarse hits within half-badge radius before 1.0x local refinement.
            coarse_pts = sorted(
                ((float(res_c[py, px]), int(round(px / coarse_scale)), int(round(py / coarse_scale)))
                 for py, px in zip(ys.tolist(), xs.tolist())),
                reverse=True,
            )
            visited: List[Tuple[int, int]] = []
            nms_c2 = (28.0 * scale) ** 2
            for _, rx, ry in coarse_pts:
                if any((rx - vx) ** 2 + (ry - vy) ** 2 < nms_c2 for vx, vy in visited):
                    continue
                visited.append((rx, ry))
                wx0 = max(0, rx - margin)
                wy0 = max(0, ry - margin)
                wx1 = min(v_band.shape[1], rx + tw + margin)
                wy1 = min(v_band.shape[0], ry + th + margin)
                win = v_band[wy0:wy1, wx0:wx1]
                if win.shape[0] < th or win.shape[1] < tw:
                    continue
                local_res = cv2.matchTemplate(win, tmpl, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(local_res)
                if max_val >= self.match_threshold:
                    cx = wx0 + max_loc[0] + tw // 2
                    cy = y_start + wy0 + max_loc[1] + th // 2
                    candidates.append((float(max_val), cx, cy, race))

        candidates.sort(key=lambda item: item[0], reverse=True)

        nms_dist2 = (58.0 * scale) ** 2
        kept: List[Tuple[float, int, int, Race]] = []
        for score, cx, cy, race in candidates:
            if any(((cx - kx) ** 2 + (cy - ky) ** 2) < nms_dist2 for _, kx, ky, _ in kept):
                continue
            kept.append((score, cx, cy, race))

        hsv_full = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        excluded = exclude_rects or []

        shop_raw: List[DetectedBadge] = []
        board_raw: List[DetectedBadge] = []

        badge_size = max(16, int(round(77 * scale)))
        card_w = max(48, int(round(320 * scale)))
        card_h = max(48, int(round(340 * scale)))
        shop_split_y = int(round(0.45 * h))

        for score, cx, cy, race in kept:
            if self._point_in_rects(cx, cy, excluded):
                continue
            valid_ring, is_golden = self._classify_ring(hsv_full, cx, cy, ring_mask)
            if not valid_ring:
                continue

            tier = self._match_tier_digit(gray_full, cx, cy, scale, digits)

            bx = max(0, min(w - 1, cx - badge_size // 2))
            by = max(0, min(h - 1, cy - badge_size // 2))
            bw = min(badge_size, w - bx)
            bh = min(badge_size, h - by)
            badge_rect = PixelRect(x=bx, y=by, width=max(1, bw), height=max(1, bh))

            rx = max(0, min(w - 1, cx - card_w // 2))
            ry = max(0, min(h - 1, cy - int(round(70 * scale))))
            rw = min(card_w, w - rx)
            rh = min(card_h, h - ry)
            card_rect = PixelRect(x=rx, y=ry, width=max(1, rw), height=max(1, rh))

            row = "shop" if cy < shop_split_y else "board"
            badge = DetectedBadge(
                row=row,
                slot_index=0,
                center_x=cx,
                center_y=cy,
                badge_rect=badge_rect,
                card_rect=card_rect,
                race=race,
                tier=tier,
                is_golden=is_golden,
                confidence=round(min(1.0, max(0.0, score)), 3),
            )
            if row == "shop":
                shop_raw.append(badge)
            else:
                board_raw.append(badge)

        shop_raw.sort(key=lambda b: b.center_x)
        board_raw.sort(key=lambda b: b.center_x)

        shop_badges = [b.model_copy(update={"slot_index": idx}) for idx, b in enumerate(shop_raw)]
        board_badges = [b.model_copy(update={"slot_index": idx}) for idx, b in enumerate(board_raw)]
        return shop_badges, board_badges
