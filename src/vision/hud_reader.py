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
    ) -> HudReadout:
        if frame is None or frame.size == 0:
            return HudReadout()

        h, w = frame.shape[:2]
        profile = select_roi_profile(self.roi_bundle, w, h)
        use_ocr = bool(enable_ocr and self.ocr is not None and self.ocr.available)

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
            self_pwr = 0
            opp_pwr = 0
            if use_ocr and self.ocr is not None:
                self_crop = self._crop_field(frame, profile, "combat_self_power")
                if self_crop is not None:
                    text, _ = self.ocr.read_single_line_raw(self_crop)
                    val = self.ocr.parse_int(text)
                    if val is not None:
                        self_pwr = val
                opp_crop = self._crop_field(frame, profile, "combat_opp_power")
                if opp_crop is not None:
                    text, _ = self.ocr.read_single_line_raw(opp_crop)
                    val = self.ocr.parse_int(text)
                    if val is not None:
                        opp_pwr = val
            return HudReadout(
                combat_power=self_pwr,
                combat_self_power=self_pwr,
                combat_opp_power=opp_pwr,
            )

        if phase != GamePhase.TAVERN_PREP:
            return HudReadout()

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

            deploy_crop = self._crop_field(frame, profile, "deploy_banner")
            if deploy_crop is not None and self._has_deploy_banner(deploy_crop):
                text, _ = self.ocr.read_single_line_raw(deploy_crop)
                match = re.search(r"为\s*(.+?)\s*选择部署", text)
                if not match:
                    text, _ = self.ocr.read_text(deploy_crop)
                    match = re.search(r"为\s*(.+?)\s*选择部署", text)
                if match:
                    deploy_card_name = match.group(1).strip()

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
