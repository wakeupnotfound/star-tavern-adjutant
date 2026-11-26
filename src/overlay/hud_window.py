"""Frameless transparent always-on-top overlay window aligned to SC2 client rect."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import List, Optional

import cv2
import numpy as np
from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QIcon, QImage, QPainter, QRegion
from PySide6.QtWidgets import QApplication, QWidget

from src.core.models import OverlayAnnotation, OverlayState, PixelRect
from src.core.platform import WindowGeometry
from src.overlay.widgets import ShopHighlightLayer, TacticalSidebar
from src.overlay.win32_overlay import apply_win32_click_through
from src.vision.models import DetectedBadge, VisionFrameResult
from src.vision.pipeline import VisionPipeline


def _resolve_overlay_icon() -> Optional[Path]:
    candidates = []
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.append(exe_dir / "installer" / "app_icon.png")
        candidates.append(exe_dir / "_internal" / "installer" / "app_icon.png")
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.append(Path(meipass) / "installer" / "app_icon.png")
    candidates.append(Path(__file__).resolve().parents[2] / "installer" / "app_icon.png")
    for p in candidates:
        if p.is_file():
            return p
    return None


class OverlayWindow(QWidget):
    """Top-level frameless HUD window hosting the shop highlight layer and tactical sidebar."""

    compLockRequested = Signal(str)
    poolAdjustRequested = Signal(str, int)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("StarTavern Adjutant Overlay")
        icon_path = _resolve_overlay_icon()
        if icon_path is not None:
            self.setWindowIcon(QIcon(str(icon_path)))
        self.setWindowFlags(
            Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool
        )
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)

        self._user_hidden = False
        self._interactive_mode = False
        self._last_geom: Optional[WindowGeometry] = None

        self.highlight_layer = ShopHighlightLayer(self)
        self.sidebar = TacticalSidebar(self)

        self.sidebar.compLockToggled.connect(self.compLockRequested)
        self.sidebar.poolAdjusted.connect(self.poolAdjustRequested)
        self.sidebar.collapseToggled.connect(lambda _c: self._position_sidebar())

        self.resize(1280, 720)
        self._position_sidebar()
        self._sync_click_through()

    @property
    def interactive_mode(self) -> bool:
        return self._interactive_mode

    @property
    def user_hidden(self) -> bool:
        return self._user_hidden

    def _position_sidebar(self) -> None:
        w = self.width()
        h = self.height()
        self.highlight_layer.setGeometry(0, 0, w, h)
        margin_x = 14
        margin_top = int(round(h * 0.14))
        sb_w = self.sidebar.width()
        sb_h = min(int(round(h * 0.72)), max(340, h - margin_top - 48))
        self.sidebar.setGeometry(max(0, w - sb_w - margin_x), margin_top, sb_w, sb_h)

    def _sync_click_through(self) -> None:
        self.setAttribute(Qt.WA_TransparentForMouseEvents, not self._interactive_mode)
        self.sidebar.set_interactive_mode(self._interactive_mode)
        hwnd = int(self.winId()) if self.winId() else 0
        apply_win32_click_through(hwnd, click_through=not self._interactive_mode)

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        self._position_sidebar()

    def sync_geometry(self, geom: WindowGeometry) -> None:
        self._last_geom = geom
        should_hide = (
            self._user_hidden
            or not geom.is_valid
            or geom.is_minimized
            or (not geom.is_focused and not self._interactive_mode)
        )
        if should_hide:
            if self.isVisible():
                self.hide()
            return

        dpi = geom.dpi_scale if geom.dpi_scale > 0 else 1.0
        lx = int(round(geom.left / dpi))
        ly = int(round(geom.top / dpi))
        lw = max(320, int(round(geom.width / dpi)))
        lh = max(240, int(round(geom.height / dpi)))

        if (self.x(), self.y(), self.width(), self.height()) != (lx, ly, lw, lh):
            self.setGeometry(lx, ly, lw, lh)
            self._position_sidebar()

        if not self.isVisible():
            self.show()
            self._sync_click_through()

    @staticmethod
    def _scale_rect(rect: PixelRect, sx: float, sy: float) -> PixelRect:
        return rect.model_copy(
            update={
                "x": int(round(rect.x * sx)),
                "y": int(round(rect.y * sy)),
                "width": max(1, int(round(rect.width * sx))),
                "height": max(1, int(round(rect.height * sy))),
            }
        )

    def update_state(
        self,
        state: OverlayState,
        vision_result: Optional[VisionFrameResult] = None,
        show_passive_badges: bool = False,
    ) -> None:
        rects = dict(state.highlight_rects)
        annotations: List[OverlayAnnotation] = list(state.annotations)
        badges: List[DetectedBadge] = []

        if vision_result is not None:
            if not rects:
                rects = VisionPipeline.build_highlight_rects(vision_result)
            badges = list(vision_result.shop_badges) + list(vision_result.board_badges)

        if self._last_geom is not None and self._last_geom.width > 0:
            sx = self.width() / max(1, self._last_geom.width)
            sy = self.height() / max(1, self._last_geom.height)
            if abs(sx - 1.0) > 0.01 or abs(sy - 1.0) > 0.01:
                rects = {k: self._scale_rect(r, sx, sy) for k, r in rects.items()}
                annotations = [
                    ann.model_copy(update={"rect": self._scale_rect(ann.rect, sx, sy)})
                    for ann in annotations
                ]
                badges = [
                    b.model_copy(
                        update={
                            "badge_rect": self._scale_rect(b.badge_rect, sx, sy),
                            "card_rect": self._scale_rect(b.card_rect, sx, sy),
                        }
                    )
                    for b in badges
                ]

        if annotations:
            self.highlight_layer.set_annotations(
                annotations=annotations,
                badges=badges,
                show_passive_badges=show_passive_badges,
            )
        else:
            self.highlight_layer.set_data(
                highlights=state.shop_highlights,
                rects=rects,
                badges=badges,
                show_passive_badges=show_passive_badges,
            )
        self.sidebar.update_state(state)

    @staticmethod
    def render_on_frame(
        frame_bgr: np.ndarray,
        state: OverlayState,
        vision_result: Optional[VisionFrameResult] = None,
        show_sidebar: bool = True,
        show_passive_badges: bool = False,
    ) -> np.ndarray:
        """Render the real PySide6 OverlayWindow offscreen onto a BGR screenshot (WYSIWYG)."""
        app = QApplication.instance()
        if app is None:
            app = QApplication([])

        h, w = frame_bgr.shape[:2]
        overlay = OverlayWindow()
        overlay.setAttribute(Qt.WA_DontShowOnScreen, True)
        overlay._last_geom = WindowGeometry(left=0, top=0, width=w, height=h, dpi_scale=1.0)
        overlay.resize(w, h)
        overlay.sidebar.setVisible(show_sidebar)
        overlay._position_sidebar()
        overlay.update_state(
            state,
            vision_result=vision_result,
            show_passive_badges=show_passive_badges,
        )
        overlay.show()
        app.processEvents()

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        canvas = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888).copy()
        painter = QPainter(canvas)
        try:
            painter.setRenderHint(QPainter.Antialiasing, True)
            overlay.render(
                painter,
                QPoint(0, 0),
                QRegion(),
                QWidget.RenderFlag.DrawChildren,
            )
        finally:
            painter.end()
            overlay.hide()
            overlay.deleteLater()
            app.processEvents()

        ptr = canvas.constBits()
        out_rgb = np.frombuffer(ptr, dtype=np.uint8).reshape((h, canvas.bytesPerLine()))[:, : w * 3]
        out_rgb = out_rgb.reshape((h, w, 3))
        return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)

    def set_interactive_mode(self, interactive: bool) -> None:
        self._interactive_mode = interactive
        self._sync_click_through()
        if self._last_geom is not None:
            self.sync_geometry(self._last_geom)

    def toggle_interactive_mode(self) -> bool:
        self.set_interactive_mode(not self._interactive_mode)
        return self._interactive_mode

    def toggle_visible(self) -> bool:
        self._user_hidden = not self._user_hidden
        if self._user_hidden:
            self.hide()
        elif self._last_geom is not None:
            self.sync_geometry(self._last_geom)
        else:
            self.show()
        return not self._user_hidden
