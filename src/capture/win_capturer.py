"""Windows screen capturer using DXGI (dxcam) with thread-local mss fallback."""

from __future__ import annotations

import sys
import threading
from typing import Any, Optional

import numpy as np

from src.core.platform import ScreenCapturerBase, WindowGeometry


class WindowsScreenCapturer(ScreenCapturerBase):
    """Captures the StarCraft II client region on Windows cleanly across worker threads."""

    def __init__(self) -> None:
        self._tls = threading.local()

    def _get_thread_backends(self) -> tuple[Optional[Any], Optional[Any]]:
        if not getattr(self._tls, "initialized", False):
            self._tls.initialized = True
            self._tls.camera = None
            self._tls.mss = None
            self._tls.dxcam_failures = 0
            self._tls.dxcam_disabled = False

            if sys.platform == "win32":
                try:
                    import dxcam  # type: ignore

                    self._tls.camera = dxcam.create(output_color="BGR")
                except Exception:
                    self._tls.camera = None

                try:
                    import mss  # type: ignore

                    self._tls.mss = mss.mss()
                except Exception:
                    self._tls.mss = None

        return self._tls.camera, self._tls.mss

    def capture_client_area(self, geom: WindowGeometry) -> Optional[np.ndarray]:
        if sys.platform != "win32" or not geom.is_valid or geom.is_minimized:
            return None

        camera, mss_inst = self._get_thread_backends()

        if camera is not None and not getattr(self._tls, "dxcam_disabled", False):
            region = (
                geom.left,
                geom.top,
                geom.left + geom.width,
                geom.top + geom.height,
            )
            try:
                frame = camera.grab(region=region)
                if frame is not None:
                    self._tls.dxcam_failures = 0
                    return frame
            except Exception:
                pass
            failures = int(getattr(self._tls, "dxcam_failures", 0)) + 1
            self._tls.dxcam_failures = failures
            if failures >= 3:
                # Repeated None/errors (common on RDP/virtual/static displays) -> use mss directly.
                self._tls.dxcam_disabled = True

        if mss_inst is not None:
            try:
                monitor = {
                    "left": geom.left,
                    "top": geom.top,
                    "width": geom.width,
                    "height": geom.height,
                }
                shot = mss_inst.grab(monitor)
                bgra = np.asarray(shot)
                return bgra[:, :, :3].copy()
            except Exception:
                return None

        return None
