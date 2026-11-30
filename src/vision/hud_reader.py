"""HUD reader combining deterministic 6-pip tavern tier detection with local OCR."""

from __future__ import annotations

import re
from typing import Optional

import cv2
import numpy as np

from src.core.models import GamePhase, RoiProfile, RoiProfileBundle
from src.core.platform import normalized_to_pixel_rect, select_roi_profile
from src.vision.models import HudReadout
from src.vision.ocr_engine import LocalOcrEngine


class HudReader:
    """Reads tavern tier, round number, minerals, gas, combat power, hero, and banners."""

    # Calibrated on 2560x1440 reference frame (6 parallel pips at y=1334).
    PIP_X_CENTERS_2K = (231, 254, 277, 300, 323, 346)
    PIP_Y_CENTER_2K = 1334

    def __init__(
        self,
        roi_bundle: RoiProfileBundle,
        ocr: Optional[LocalOcrEngine] = None,
    ) -> None:
        self.roi_bundle = roi_bundle
        self.ocr = ocr
        self._self_portrait_crop: Optional[np.ndarray] = None
        self._last_prep_self_power: int = 0
        self._combat_self_side: Optional[str] = None

    def reset_match_context(self) -> None:
        """Clear cached portrait, prep combat power, and round combat side on match reset."""
        self._self_portrait_crop = None
        self._last_prep_self_power = 0
        self._combat_self_side = None

    @staticmethod
    def _portrait_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """Compare inner portrait center (ignores circular vs square border frames)."""
        if a is None or b is None or a.size == 0 or b.size == 0:
            return -1.0

        def _inner_center(img: np.ndarray) -> np.ndarray:
            h, w = img.shape[:2]
            y0, y1 = int(h * 0.20), max(int(h * 0.20) + 1, int(h * 0.80))
            x0, x1 = int(w * 0.20), max(int(w * 0.20) + 1, int(w * 0.80))
            return cv2.resize(img[y0:y1, x0:x1], (48, 48))

        ia = _inner_center(a)
        ib = _inner_center(b)
        ncc = float(cv2.matchTemplate(ia, ib, cv2.TM_CCOEFF_NORMED)[0, 0])
        ha = cv2.calcHist([cv2.cvtColor(ia, cv2.COLOR_BGR2HSV)], [0, 1], None, [18, 16], [0, 180, 0, 256])
        hb = cv2.calcHist([cv2.cvtColor(ib, cv2.COLOR_BGR2HSV)], [0, 1], None, [18, 16], [0, 180, 0, 256])
        cv2.normalize(ha, ha)
        cv2.normalize(hb, hb)
        hist_corr = float(cv2.compareHist(ha, hb, cv2.HISTCMP_CORREL))
        return 0.7 * hist_corr + 0.3 * ncc

    def read_tavern_tier_from_pips(self, frame: np.ndarray) -> int:
        if frame is None or frame.size == 0:
            return 1
        h, w = frame.shape[:2]
        scale_x = w / 2560.0
        scale_y = h / 1440.0
        half_w = max(2, int(round(6 * scale_x)))
        half_h = max(3, int(round(11 * scale_y)))
        cy = int(round(self.PIP_Y_CENTER_2K * scale_y))
        y0 = max(0, cy - half_h)
        y1 = min(h, cy + half_h)

        gray = cv2.cvtColor(frame[y0:y1, :], cv2.COLOR_BGR2GRAY)
        lit_count = 0
        for px in self.PIP_X_CENTERS_2K:
            cx = int(round(px * scale_x))
            x0 = max(0, cx - half_w)
            x1 = min(w, cx + half_w)
            if x1 <= x0:
                continue
            mean_val = float(np.mean(gray[:, x0:x1]))
            if mean_val >= 95.0:
                lit_count += 1
            else:
                break
        return max(1, min(6, lit_count if lit_count > 0 else 1))

    @staticmethod
    def _has_deploy_banner(crop: np.ndarray) -> bool:
        """Sub-millisecond HSV gate for central `[ 为XXX选择部署位置 ]` bright white text."""
        if crop is None or crop.size == 0:
            return False
        ch, cw = crop.shape[:2]
        y0, y1 = int(round(ch * 0.25)), max(1, int(round(ch * 0.75)))
        x0, x1 = int(round(cw * 0.15)), max(1, int(round(cw * 0.85)))
        mid = crop[y0:y1, x0:x1]
        if mid.size == 0:
            return False
        hsv = cv2.cvtColor(mid, cv2.COLOR_BGR2HSV)
        bright_ratio = float(np.mean((hsv[:, :, 2] >= 220) & (hsv[:, :, 1] <= 70)))
        return bright_ratio >= 0.06

    def read_deploy_card_name(self, frame: np.ndarray, force: bool = False) -> Optional[str]:
        """OCR the centered deploy prompt `[ 为XXX选择部署位置 ]` and extract card name."""
        if frame is None or frame.size == 0 or self.ocr is None or not self.ocr.available:
            return None
        h, w = frame.shape[:2]
        profile = select_roi_profile(self.roi_bundle, w, h)
        deploy_crop = self._crop_field(frame, profile, "deploy_banner")
        if deploy_crop is None or deploy_crop.size == 0:
            return None
        if not force and not self._has_deploy_banner(deploy_crop):
            return None

        readers = [lambda c: self.ocr.read_single_line_raw(c)]
        if force:
            readers.extend(
                [
                    lambda c: self.ocr.read_single_line_bright(c, thresh=135),
                    lambda c: self.ocr.read_text(c),
                ]
            )
        pattern = re.compile(r"(?:为|力|对)\s*(.+?)\s*(?:选择|选泽|选)?\s*(?:部署|部暑|定点|位置)")
        for reader_fn in readers:
            text, _ = reader_fn(deploy_crop)
            if not text:
                continue
            match = pattern.search(text)
            if match:
                cleaned = match.group(1).strip(" \t\r\n[]【】()（）:：")
                if cleaned:
                    return cleaned
            if "部署" in text or "位置" in text:
                stripped = re.sub(
                    r"^.*?[为力对]|(?:选择|选泽|选)?(?:部署|部暑|定点)?(?:位置)?",
                    "",
                    text,
                )
                stripped = stripped.strip(" \t\r\n[]【】()（）:：")
                if 2 <= len(stripped) <= 12:
                    return stripped
        return None

    @staticmethod
    def _crop_field(frame: np.ndarray, profile: RoiProfile, key: str) -> Optional[np.ndarray]:
        norm = profile.hud_fields.get(key)
        if norm is None:
            return None
        h, w = frame.shape[:2]
        px = normalized_to_pixel_rect(norm, w, h, profile.offset_x, profile.offset_y)
        return frame[px.y : px.y + px.height, px.x : px.x + px.width]

    def read_hud(
        self,
        frame: np.ndarray,
        phase: GamePhase,
        enable_ocr: bool = True,
        capture_self_context: bool = True,
        read_deploy_banner: bool = True,
    ) -> HudReadout:
        if frame is None or frame.size == 0:
            return HudReadout()

        h, w = frame.shape[:2]
        profile = select_roi_profile(self.roi_bundle, w, h)
        use_ocr = bool(enable_ocr and self.ocr is not None and self.ocr.available)

        if phase in {GamePhase.HERO_SELECT, GamePhase.GAME_OVER}:
            self.reset_match_context()

        if phase == GamePhase.HERO_SELECT:
            hero_name: Optional[str] = None
            timer_text = ""
            if use_ocr and self.ocr is not None:
                hero_crop = self._crop_field(frame, profile, "hero_select_name")
                if hero_crop is not None:
                    text, _ = self.ocr.read_text(hero_crop)
                    if text:
                        hero_name = text.strip()
                timer_crop = self._crop_field(frame, profile, "round_timer")
                if timer_crop is not None:
                    timer_text, _ = self.ocr.read_single_line_bright(timer_crop, thresh=170)
            return HudReadout(hero_name=hero_name, timer_text=timer_text)

        if phase == GamePhase.COMBAT:
            left_pwr = 0
            right_pwr = 0
            if use_ocr and self.ocr is not None:
                self_crop = self._crop_field(frame, profile, "combat_self_power")
                if self_crop is not None:
                    text, _ = self.ocr.read_single_line_raw(self_crop)
                    val = self.ocr.parse_int(text)
                    if val is not None:
                        left_pwr = val
                opp_crop = self._crop_field(frame, profile, "combat_opp_power")
                if opp_crop is not None:
                    text, _ = self.ocr.read_single_line_raw(opp_crop)
                    val = self.ocr.parse_int(text)
                    if val is not None:
                        right_pwr = val

            self_side = "left"
            resolved = False
            if self._self_portrait_crop is not None:
                left_p = self._crop_field(frame, profile, "combat_left_portrait")
                right_p = self._crop_field(frame, profile, "combat_right_portrait")
                if left_p is not None and right_p is not None and left_p.size > 0 and right_p.size > 0:
                    sim_left = self._portrait_similarity(self._self_portrait_crop, left_p)
                    sim_right = self._portrait_similarity(self._self_portrait_crop, right_p)
                    if abs(sim_left - sim_right) >= 0.10:
                        self_side = "left" if sim_left > sim_right else "right"
                        self._combat_self_side = self_side
                        resolved = True

            if not resolved and self._combat_self_side is not None:
                self_side = self._combat_self_side
                resolved = True

            if (
                not resolved
                and self._last_prep_self_power > 0
                and left_pwr > 0
                and right_pwr > 0
                and left_pwr != right_pwr
            ):
                diff_left = abs(left_pwr - self._last_prep_self_power)
                diff_right = abs(right_pwr - self._last_prep_self_power)
                self_side = "left" if diff_left <= diff_right else "right"
                self._combat_self_side = self_side

            if self_side == "right":
                self_pwr, opp_pwr = right_pwr, left_pwr
            else:
                self_pwr, opp_pwr = left_pwr, right_pwr

            return HudReadout(
                combat_power=self_pwr,
                combat_self_power=self_pwr,
                combat_opp_power=opp_pwr,
            )

        if phase != GamePhase.TAVERN_PREP:
            return HudReadout()

        self._combat_self_side = None
        if capture_self_context:
            hp_crop = self._crop_field(frame, profile, "hero_portrait")
            if hp_crop is not None and hp_crop.size > 0:
                ph, pw = hp_crop.shape[:2]
                y0, y1 = int(round(ph * 0.14)), max(1, int(round(ph * 0.82)))
                x0, x1 = int(round(pw * 0.12)), max(1, int(round(pw * 0.80)))
                self._self_portrait_crop = hp_crop[y0:y1, x0:x1].copy()

        tavern_tier = self.read_tavern_tier_from_pips(frame)
        upgrade_cost: Optional[int] = 0 if tavern_tier >= 6 else None
        round_num = 1
        minerals = 0
        minerals_max = 0
        gas = 0
        gas_max = 0
        combat_power = 0
        timer_text = ""
        deploy_card_name: Optional[str] = None

        if use_ocr and self.ocr is not None:
            min_crop = self._crop_field(frame, profile, "minerals")
            if min_crop is not None:
                text, _ = self.ocr.read_single_line_bright(min_crop, thresh=150)
                frac = self.ocr.parse_fraction(text)
                if frac is not None:
                    minerals, minerals_max = frac

            gas_crop = self._crop_field(frame, profile, "gas")
            if gas_crop is not None:
                text, _ = self.ocr.read_single_line_bright(gas_crop, thresh=130)
                frac = self.ocr.parse_fraction(text)
                if frac is not None:
                    gas, gas_max = frac

            rnd_crop = self._crop_field(frame, profile, "round_num")
            if rnd_crop is not None:
                text, _ = self.ocr.read_single_line_bright(rnd_crop, thresh=165)
                val = self.ocr.parse_int(text)
                if val is not None and val >= 1:
                    round_num = val

            pwr_crop = self._crop_field(frame, profile, "combat_power")
            if pwr_crop is not None:
                text, _ = self.ocr.read_single_line_bright(pwr_crop, thresh=160)
                val = self.ocr.parse_int(text)
                if val is not None:
                    combat_power = val
                    if capture_self_context and combat_power > 0:
                        self._last_prep_self_power = combat_power

            timer_crop = self._crop_field(frame, profile, "round_timer")
            if timer_crop is not None:
                timer_text, _ = self.ocr.read_single_line_bright(timer_crop, thresh=170)

            if tavern_tier < 6:
                upg_crop = self._crop_field(frame, profile, "upgrade_cost")
                if upg_crop is not None:
                    text, _ = self.ocr.read_single_line_bright(upg_crop, thresh=140)
                    if "最高" in text:
                        upgrade_cost = 0
                    else:
                        val = self.ocr.parse_int(text)
                        if val is not None and 0 <= val <= 25:
                            upgrade_cost = val

            if read_deploy_banner:
                deploy_card_name = self.read_deploy_card_name(frame, force=False)

        return HudReadout(
            tavern_tier=tavern_tier,
            upgrade_cost=upgrade_cost,
            round_num=round_num,
            minerals=minerals,
            minerals_max=minerals_max,
            gas=gas,
            gas_max=gas_max,
            combat_power=combat_power,
            timer_text=timer_text,
            deploy_card_name=deploy_card_name,
        )
