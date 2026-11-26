"""Windows screen capturer using DXGI (dxcam) with mss fallback."""

from __future__ import annotations

import sys
from typing import Any, Optional

import numpy as np

from src.core.platform import ScreenCapturerBase, WindowGeometry


class WindowsScreenCapturer(ScreenCapturerBase):
    """Captures the StarCraft II client region on Windows."""

    def __init__(self) -> None:
        self._camera: Optional[Any] = None
        self._mss: Optional[Any] = None
        self._initialized = False

    def _init_backend(self) -> None:
        if self._initialized:
            return
        self._initialized = True
        if sys.platform != "win32":
            return
        try:
            import dxcam  # type: ignore

            self._camera = dxcam.create(output_color="BGR")
            return
        except Exception:
            self._camera = None

        try:
            import mss  # type: ignore

            self._mss = mss.mss()
        except Exception:
            self._mss = None

    def capture_client_area(self, geom: WindowGeometry) -> Optional[np.ndarray]:
        if sys.platform != "win32" or not geom.is_valid or geom.is_minimized:
            return None
        self._init_backend()

        region = (
            geom.left,
            geom.top,
            geom.left + geom.width,
            geom.top + geom.height,
        )

        if self._camera is not None:
            frame = self._camera.grab(region=region)
            if frame is not None:
                return frame

        if self._mss is not None:
            monitor = {
                "left": geom.left,
                "top": geom.top,
                "width": geom.width,
                "height": geom.height,
            }
            shot = self._mss.grab(monitor)
            bgra = np.asarray(shot)
            return bgra[:, :, :3].copy()

        return None
