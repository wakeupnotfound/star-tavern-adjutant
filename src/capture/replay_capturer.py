"""Offline image sequence capturer for macOS development and regression tests."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional

import cv2
import numpy as np

from src.core.platform import ScreenCapturerBase, WindowGeometry, imread_unicode


class ReplayImageCapturer(ScreenCapturerBase):
    """Reads pre-recorded screenshots sequentially to simulate live frame capture."""

    def __init__(self, image_paths: Iterable[Path], loop: bool = True) -> None:
        self.image_paths: List[Path] = [Path(p) for p in image_paths]
        if not self.image_paths:
            raise ValueError("ReplayImageCapturer requires at least one image path")
        self.loop = loop
        self._index = 0

    def capture_client_area(self, geom: WindowGeometry) -> Optional[np.ndarray]:
        if not geom.is_valid or geom.is_minimized:
            return None
        if self._index >= len(self.image_paths):
            if not self.loop:
                return None
            self._index = 0

        path = self.image_paths[self._index]
        self._index += 1
        frame = imread_unicode(path, cv2.IMREAD_COLOR)
        if frame is None:
            raise FileNotFoundError(f"Failed to read replay frame: {path}")

        if frame.shape[1] != geom.width or frame.shape[0] != geom.height:
            frame = cv2.resize(
                frame,
                (geom.width, geom.height),
                interpolation=cv2.INTER_AREA,
            )
        return frame

    def reset(self) -> None:
        self._index = 0
