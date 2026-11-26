"""Fast deterministic game phase detector for StarCraft Tavern."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.core.models import GamePhase
from src.core.platform import imread_unicode


class PhaseDetector:
    """Classifies frames into HERO_SELECT, TAVERN_PREP, COMBAT, or UNKNOWN."""

    def __init__(self, templates_dir: Optional[Path] = None) -> None:
        self._upgrade_template: Optional[np.ndarray] = None
        if templates_dir is not None:
            anchor_path = templates_dir / "anchors" / "upgrade_button.png"
            self._upgrade_template = imread_unicode(anchor_path, cv2.IMREAD_COLOR)

    def detect(self, frame: np.ndarray) -> GamePhase:
        if frame is None or frame.size == 0:
            return GamePhase.UNKNOWN

        h, w = frame.shape[:2]

        # 1. SC2 combat UI has a solid pure-black bottom command bar.
        combat_roi = frame[int(h * 0.82) : int(h * 0.97), int(w * 0.20) : int(w * 0.70)]
        if combat_roi.size > 0:
            black_ratio = float(np.mean(combat_roi < 18))
            if black_ratio >= 0.88:
                return GamePhase.COMBAT

        # 2. Tavern prep UI has the bright blue hexagonal upgrade button at bottom-left.
        bl_roi = frame[int(h * 0.88) : int(h * 0.97), int(w * 0.025) : int(w * 0.080)]
        if bl_roi.size > 0:
            hsv = cv2.cvtColor(bl_roi, cv2.COLOR_BGR2HSV)
            blue_mask = (
                (hsv[:, :, 0] >= 95)
                & (hsv[:, :, 0] <= 125)
                & (hsv[:, :, 1] > 100)
                & (hsv[:, :, 2] > 90)
            )
            if float(np.mean(blue_mask)) >= 0.25:
                return GamePhase.TAVERN_PREP

        # 3. Hero selection screen: dark space lower half, bright centered title, 8 portrait boxes.
        lower_band = frame[int(h * 0.70) : int(h * 0.94), int(w * 0.15) : int(w * 0.85)]
        title_band = frame[int(h * 0.21) : int(h * 0.26), int(w * 0.43) : int(w * 0.57)]
        portrait_band = frame[int(h * 0.31) : int(h * 0.46), int(w * 0.16) : int(w * 0.84)]
        if lower_band.size > 0 and title_band.size > 0 and portrait_band.size > 0:
            lower_gray = cv2.cvtColor(lower_band, cv2.COLOR_BGR2GRAY)
            title_gray = cv2.cvtColor(title_band, cv2.COLOR_BGR2GRAY)
            port_gray = cv2.cvtColor(portrait_band, cv2.COLOR_BGR2GRAY)
            if (
                float(np.median(lower_gray)) < 35.0
                and float(np.mean(title_gray > 160)) >= 0.03
                and float(np.mean(port_gray)) >= 55.0
                and float(np.std(port_gray)) >= 25.0
            ):
                return GamePhase.HERO_SELECT

        return GamePhase.UNKNOWN
