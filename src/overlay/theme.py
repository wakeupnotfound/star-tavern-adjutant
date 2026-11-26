"""21st.dev-inspired Obsidian & Bento PySide6 design tokens, fonts, and custom primitives."""

from __future__ import annotations

import os
import sys
from typing import Optional

from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QConicalGradient,
    QFont,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget

BG_OBSIDIAN = "#09090B"
BG_SURFACE = "#111217"
BG_ELEVATED = "#181920"
BORDER_HAIRLINE = "rgba(255, 255, 255, 22)"
BORDER_HOVER = "rgba(255, 255, 255, 48)"
TEXT_PRIMARY = "#FAFAFA"
TEXT_SECONDARY = "#D4D4D8"
TEXT_MUTED = "#A1A1AA"
TEXT_SUBTLE = "#71717A"

ACCENT_SKY = "#38BDF8"
ACCENT_INDIGO = "#818CF8"
ACCENT_AMBER = "#FBBF24"
ACCENT_EMERALD = "#34D399"
ACCENT_VIOLET = "#C084FC"
ACCENT_ROSE = "#FB7185"

SLIM_SCROLLBAR_QSS = """
QScrollBar:vertical {
    background: transparent;
    width: 4px;
    margin: 2px 0px;
}
QScrollBar::handle:vertical {
    background: rgba(161, 161, 170, 75);
    min-height: 24px;
    border-radius: 2px;
}
QScrollBar::handle:vertical:hover {
    background: rgba(212, 212, 216, 130);
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    height: 0px;
    background: none;
}
"""


def ui_font(size: int, bold: bool = False) -> QFont:
    if sys.platform == "darwin":
        family = "PingFang SC"
    elif sys.platform == "win32":
        family = "Microsoft YaHei"
    else:
        family = "Noto Sans CJK SC"
    return QFont(family, size, QFont.Bold if bold else QFont.Normal)


def mono_font(size: int, bold: bool = False) -> QFont:
    if sys.platform == "darwin":
        family = "SF Mono"
    elif sys.platform == "win32":
        family = "Cascadia Mono"
    else:
        family = "DejaVu Sans Mono"
    return QFont(family, size, QFont.Bold if bold else QFont.Normal)


class ObsidianCanvas(QWidget):
    """Deep #09090B background canvas with a subtle top atmospheric ambient radial glow."""

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.fillRect(self.rect(), QColor(BG_OBSIDIAN))

        glow_r = max(self.width(), self.height()) * 0.65
        grad = QRadialGradient(self.width() * 0.5, -self.height() * 0.08, glow_r)
        grad.setColorAt(0.0, QColor(99, 102, 241, 36))
        grad.setColorAt(0.45, QColor(56, 189, 248, 16))
        grad.setColorAt(1.0, QColor(9, 9, 11, 0))
        painter.fillRect(self.rect(), grad)
        super().paintEvent(event)


class SpotlightCard(QFrame):
    """21st.dev-style dark card with top specular hairline & cursor-tracking spotlight radial glow."""

    def __init__(
        self,
        accent_color: str = ACCENT_SKY,
        highlighted: bool = False,
        radius: int = 10,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._accent = QColor(accent_color)
        self._highlighted = highlighted
        self._radius = radius
        self._hovered = False
        self._mouse_pos = QPointF(0.0, 0.0)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WA_TranslucentBackground, True)

    def set_accent(self, color_hex: str, highlighted: Optional[bool] = None) -> None:
        self._accent = QColor(color_hex)
        if highlighted is not None:
            self._highlighted = highlighted
        self.update()

    def enterEvent(self, event) -> None:  # type: ignore[override]
        self._hovered = True
        self._mouse_pos = event.position()
        self.update()
        super().enterEvent(event)

    def mouseMoveEvent(self, event) -> None:  # type: ignore[override]
        self._hovered = True
        self._mouse_pos = event.position()
        self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:  # type: ignore[override]
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, _event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        r = self.rect().adjusted(1, 1, -1, -1)
        if r.width() <= 2 or r.height() <= 2:
            return

        path = QPainterPath()
        path.addRoundedRect(r, self._radius, self._radius)

        base_bg = QColor(20, 21, 28, 228) if self._highlighted else QColor(17, 18, 23, 220)
        painter.fillPath(path, base_bg)

        # Subtle static ambient wash when locked/highlighted
        if self._highlighted:
            glow_top = QRadialGradient(r.width() * 0.18, 0.0, max(r.width(), r.height()) * 0.8)
            c0 = QColor(self._accent)
            c0.setAlpha(30)
            c1 = QColor(self._accent)
            c1.setAlpha(0)
            glow_top.setColorAt(0.0, c0)
            glow_top.setColorAt(1.0, c1)
            painter.fillPath(path, glow_top)

        # Dynamic cursor-tracking spotlight gradient
        if self._hovered:
            spot_r = max(120.0, max(r.width(), r.height()) * 0.65)
            spot = QRadialGradient(self._mouse_pos, spot_r)
            s0 = QColor(self._accent)
            s0.setAlpha(32)
            s1 = QColor(self._accent)
            s1.setAlpha(0)
            spot.setColorAt(0.0, s0)
            spot.setColorAt(1.0, s1)
            painter.fillPath(path, spot)

        # Outer hairline border
        if self._highlighted:
            border = QColor(self._accent)
            border.setAlpha(150)
        elif self._hovered:
            border = QColor(255, 255, 255, 52)
        else:
            border = QColor(255, 255, 255, 22)
        painter.setPen(QPen(border, 1.0))
        painter.drawPath(path)

        # Crisp top-edge specular hairline highlight (glass sheen)
        spec_y = r.top() + 1
        spec_grad = QLinearGradient(r.left() + 12, spec_y, r.right() - 12, spec_y)
        spec_grad.setColorAt(0.0, QColor(255, 255, 255, 0))
        spec_col = QColor(self._accent) if self._highlighted else QColor(255, 255, 255)
        spec_col.setAlpha(95 if self._highlighted else 38)
        spec_grad.setColorAt(0.5, spec_col)
        spec_grad.setColorAt(1.0, QColor(255, 255, 255, 0))
        painter.setPen(QPen(spec_grad, 1.0))
        painter.drawLine(r.left() + 14, spec_y, r.right() - 14, spec_y)


class BorderBeamFrame(QFrame):
    """Card with a subtle animated conic Border Beam around its perimeter when active."""

    def __init__(
        self,
        radius: int = 12,
        beam_active: bool = False,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._radius = radius
        self._beam_active = beam_active
        self._angle = 0.0
        self._is_offscreen = os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen"
        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._advance_beam)
        self.setAttribute(Qt.WA_TranslucentBackground, True)

    def set_beam_active(self, active: bool) -> None:
        self._beam_active = active
        if active and not self._is_offscreen and self.isVisible():
            if not self._timer.isActive():
                self._timer.start()
        else:
            self._timer.stop()
        self.update()

    def _advance_beam(self) -> None:
        self._angle = (self._angle + 3.0) % 360.0
        self.update()

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        if self._beam_active and not self._is_offscreen:
            self._timer.start()

    def hideEvent(self, event) -> None:  # type: ignore[override]
        self._timer.stop()
        super().hideEvent(event)

    def paintEvent(self, _event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        r = self.rect().adjusted(1, 1, -1, -1)
        if r.width() <= 2 or r.height() <= 2:
            return

        path = QPainterPath()
        path.addRoundedRect(r, self._radius, self._radius)
        painter.fillPath(path, QColor(17, 18, 24, 238))

        if self._beam_active:
            conic = QConicalGradient(r.center(), self._angle)
            conic.setColorAt(0.0, QColor(56, 189, 248, 220))
            conic.setColorAt(0.12, QColor(129, 140, 248, 190))
            conic.setColorAt(0.24, QColor(52, 211, 153, 180))
            conic.setColorAt(0.36, QColor(255, 255, 255, 26))
            conic.setColorAt(1.0, QColor(255, 255, 255, 22))
            painter.setPen(QPen(conic, 1.8))
            painter.drawPath(path)
        else:
            painter.setPen(QPen(QColor(255, 255, 255, 24), 1.0))
            painter.drawPath(path)


class MetricTile(QFrame):
    """Compact Bento stat tile with colored dot indicator and monospace value."""

    def __init__(
        self,
        label: str,
        accent_color: str = ACCENT_SKY,
        initial_value: str = "0",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._accent = accent_color
        self.setStyleSheet(
            """
            MetricTile {
                background-color: rgba(24, 24, 29, 215);
                border: 1px solid rgba(255, 255, 255, 20);
                border-radius: 8px;
            }
            """
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 5, 8, 5)
        lay.setSpacing(1)

        top = QHBoxLayout()
        top.setSpacing(4)
        dot = QLabel("●")
        dot.setStyleSheet(f"font-size: 7px; color: {accent_color}; background: transparent;")
        lbl = QLabel(label)
        lbl.setFont(ui_font(9))
        lbl.setStyleSheet(f"color: {TEXT_MUTED}; background: transparent;")
        top.addWidget(dot)
        top.addWidget(lbl)
        top.addStretch(1)
        lay.addLayout(top)

        self.value_label = QLabel(initial_value)
        self.value_label.setFont(mono_font(12, bold=True))
        self.value_label.setStyleSheet(f"color: {TEXT_PRIMARY}; background: transparent;")
        lay.addWidget(self.value_label)

    def set_value(self, text: str) -> None:
        self.value_label.setText(text)


class MatchScoreBar(QWidget):
    """Minimal 4px rounded progress bar visualizing composition match strength."""

    def __init__(
        self,
        score: float = 0.0,
        locked: bool = False,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._score = max(0.0, min(100.0, score))
        self._locked = locked
        self.setFixedHeight(4)

    def set_score(self, score: float, locked: bool = False) -> None:
        self._score = max(0.0, min(100.0, score))
        self._locked = locked
        self.update()

    def paintEvent(self, _event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        if w <= 2 or h <= 0:
            return

        track = QPainterPath()
        track.addRoundedRect(0, 0, w, h, h / 2.0, h / 2.0)
        painter.fillPath(track, QColor(255, 255, 255, 18))

        fill_w = int(round(w * (self._score / 100.0)))
        if fill_w <= 0:
            return
        fill_w = max(h, min(w, fill_w))
        bar = QPainterPath()
        bar.addRoundedRect(0, 0, fill_w, h, h / 2.0, h / 2.0)

        grad = QLinearGradient(0, 0, w, 0)
        if self._locked or self._score >= 75.0:
            grad.setColorAt(0.0, QColor("#F59E0B"))
            grad.setColorAt(1.0, QColor("#FDE68A"))
        else:
            grad.setColorAt(0.0, QColor("#38BDF8"))
            grad.setColorAt(1.0, QColor("#818CF8"))
        painter.fillPath(bar, grad)


class KbdPill(QLabel):
    """Sleek 21st.dev keycap shortcut badge."""

    def __init__(self, text: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(text, parent)
        self.setFont(mono_font(9, bold=True))
        self.setStyleSheet(
            """
            KbdPill {
                background-color: #18181B;
                color: #D4D4D8;
                border: 1px solid rgba(255, 255, 255, 28);
                border-bottom: 2px solid rgba(255, 255, 255, 42);
                border-radius: 5px;
                padding: 1px 5px;
            }
            """
        )
