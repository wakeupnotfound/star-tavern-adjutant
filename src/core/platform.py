"""Platform abstraction interfaces and multi-resolution 16:9 ROI mapping helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
import sys
from typing import Optional

import cv2
import numpy as np
from pydantic import BaseModel

from src.core.models import NormalizedRect, PixelRect, RoiProfile, RoiProfileBundle


class WindowGeometry(BaseModel):
    left: int
    top: int
    width: int
    height: int
    dpi_scale: float = 1.0
    is_focused: bool = True
    is_minimized: bool = False
    is_valid: bool = True


class WindowTrackerBase(ABC):
    """Abstract interface for detecting StarCraft II process and client area."""

    @abstractmethod
    def is_game_running(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def get_window_geometry(self) -> WindowGeometry:
        raise NotImplementedError


class ScreenCapturerBase(ABC):
    """Abstract interface for capturing game client area frames."""

    @abstractmethod
    def capture_client_area(self, geom: WindowGeometry) -> Optional[np.ndarray]:
        raise NotImplementedError


def select_roi_profile(bundle: RoiProfileBundle, width: int, height: int) -> RoiProfile:
    """Select an ROI profile matching exact resolution preset or 16:9 aspect ratio."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid client dimensions: {width}x{height}")

    res_key = f"{width}x{height}"
    if res_key in bundle.resolution_presets:
        preset = bundle.resolution_presets[res_key]
        base = bundle.profiles[preset.base_profile]
        return base.model_copy(
            update={"offset_x": preset.offset_x, "offset_y": preset.offset_y}
        )

    aspect = width / height
    if abs(aspect - (16.0 / 9.0)) <= 0.02 and "16_9_base" in bundle.profiles:
        return bundle.profiles["16_9_base"]

    return bundle.profiles[bundle.default_profile]


def normalized_to_pixel_rect(
    norm: NormalizedRect,
    client_width: int,
    client_height: int,
    offset_x: int = 0,
    offset_y: int = 0,
) -> PixelRect:
    """Convert normalized [0, 1] ROI coordinates into clamped pixel rectangles."""
    if client_width <= 0 or client_height <= 0:
        raise ValueError(f"Invalid client dimensions: {client_width}x{client_height}")

    x = int(round(norm.x * client_width)) + offset_x
    y = int(round(norm.y * client_height)) + offset_y
    w = max(1, int(round(norm.w * client_width)))
    h = max(1, int(round(norm.h * client_height)))

    x = max(0, min(x, client_width - 1))
    y = max(0, min(y, client_height - 1))
    w = min(w, client_width - x)
    h = min(h, client_height - y)

    return PixelRect(x=x, y=y, width=max(1, w), height=max(1, h))


def imread_unicode(path: Path | str, flags: int = cv2.IMREAD_COLOR) -> Optional[np.ndarray]:
    """Read an image from a path that may contain non-ASCII (e.g. Chinese) characters."""
    file_path = Path(path)
    if not file_path.is_file():
        return None
    buf = np.fromfile(str(file_path), dtype=np.uint8)
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, flags)


def imwrite_unicode(path: Path | str, image: np.ndarray) -> bool:
    """Write an image to a path that may contain non-ASCII (e.g. Chinese) characters."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    ext = file_path.suffix or ".png"
    ok, encoded = cv2.imencode(ext, image)
    if not ok:
        return False
    encoded.tofile(str(file_path))
    return True


def configure_utf8_stdio() -> None:
    """Reconfigure stdout/stderr to UTF-8 so Chinese logs never fail on Windows cp1252."""
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
