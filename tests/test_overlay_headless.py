"""Headless PySide6 tests for OverlayWindow, ShopHighlightLayer, and TacticalSidebar."""

from __future__ import annotations

import os
from typing import List

import pytest
from PySide6.QtWidgets import QApplication

from src.core.config import GameDataRepository
from src.core.models import (
    BoardSnapshot,
    DetectedCard,
    GamePhase,
    HighlightLevel,
    PixelRect,
)
from src.core.platform import WindowGeometry
from src.engine.coordinator import GameAdvisorEngine
from src.overlay.hud_window import OverlayWindow
from src.overlay.win32_overlay import DEFAULT_HOTKEYS, apply_win32_click_through


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_default_hotkeys_avoid_sc_tavern_conflicts() -> None:
    all_keys = set(DEFAULT_HOTKEYS.values())
    assert "F5" not in all_keys
    assert "F7" not in all_keys
    assert "F8" not in all_keys
    assert "F10" not in all_keys
    assert "Ctrl+Shift+R" not in all_keys
    assert DEFAULT_HOTKEYS["force_recalibrate"] == "Ctrl+Alt+K"
    assert len(all_keys) == 3


def test_overlay_window_geometry_state_and_signals(qapp: QApplication) -> None:
    repo = GameDataRepository()
    engine = GameAdvisorEngine(repo)
    overlay = OverlayWindow()

    # Sync with valid focused geometry -> visible (both click-through canvas and sidebar window)
    geom = WindowGeometry(left=0, top=0, width=2560, height=1440, dpi_scale=1.0, is_focused=True)
    overlay.sync_geometry(geom)
    assert overlay.isVisible() is True
    assert overlay.sidebar_window is not None
    assert overlay.sidebar_window.isVisible() is True
    assert overlay.width() == 2560
    assert overlay.height() == 1440

    # Minimized or unfocused -> both hidden
    overlay.sync_geometry(geom.model_copy(update={"is_minimized": True}))
    assert overlay.isVisible() is False
    assert overlay.sidebar_window.isVisible() is False

    overlay.sync_geometry(geom.model_copy(update={"is_focused": False}))
    assert overlay.isVisible() is False
    assert overlay.sidebar_window.isVisible() is False

    overlay.sync_geometry(geom)
    assert overlay.isVisible() is True
    assert overlay.sidebar_window.isVisible() is True

    # Populate state with live highlight_rects
    snapshot = BoardSnapshot(
        phase=GamePhase.TAVERN_PREP,
        tavern_tier=4,
        hero_id="hero_raynor",
        self_board=[
            DetectedCard(card_id="terran_marine_t4", slot_index=0),
            DetectedCard(card_id="terran_marine_t4", slot_index=1),
        ],
        shop_cards=[DetectedCard(card_id="terran_marine_t4", slot_index=0)],
    )
    state = engine.evaluate(snapshot).model_copy(
        update={
            "highlight_rects": {0: PixelRect(x=500, y=200, width=320, height=340)},
            "active_panel_title": "机枪兵",
            "minerals": 7,
            "minerals_max": 3,
            "gas": 6,
            "gas_max": 6,
        }
    )
    overlay.update_state(state)
    qapp.processEvents()

    assert "机枪兵" in overlay.sidebar.detection_detail.text()
    assert len(overlay.highlight_layer._highlights) == 1
    assert overlay.highlight_layer._highlights[0].level == HighlightLevel.GOLD

    # Directly clickable by default; clicking collapse button shrinks sidebar_window height
    assert overlay.interactive_mode is True
    assert "可点击" in overlay.sidebar.mode_badge.text()
    expanded_h = overlay.sidebar_window.height()
    overlay.sidebar.collapse_btn.click()
    qapp.processEvents()
    assert overlay.sidebar_window.height() <= 100
    assert overlay.sidebar_window.height() < expanded_h
    overlay.sidebar.collapse_btn.click()
    qapp.processEvents()

    # Interactive mode toggle: click-through lock <-> clickable
    assert overlay.toggle_interactive_mode() is False
    assert "穿透锁定" in overlay.sidebar.mode_badge.text()
    assert overlay.toggle_interactive_mode() is True
    assert "可点击" in overlay.sidebar.mode_badge.text()

    locked_events: List[str] = []
    pool_events: List[tuple[str, int]] = []
    overlay.compLockRequested.connect(locked_events.append)
    overlay.poolAdjustRequested.connect(lambda cid, delta: pool_events.append((cid, delta)))

    overlay.sidebar.compLockToggled.emit("comp_terran_bio")
    overlay.sidebar.poolAdjusted.emit("terran_marine_t4", +1)
    assert locked_events == ["comp_terran_bio"]
    assert pool_events == [("terran_marine_t4", +1)]

    # Toggle visibility hotkey handler hides and restores both windows
    assert overlay.toggle_visible() is False
    assert overlay.isVisible() is False
    assert overlay.sidebar_window.isVisible() is False
    assert overlay.toggle_visible() is True
    assert overlay.isVisible() is True
    assert overlay.sidebar_window.isVisible() is True

    # Non-Windows apply_win32_click_through returns False cleanly on macOS/Linux
    if os.name != "nt":
        assert apply_win32_click_through(int(overlay.winId()), True) is False

    overlay.close()
    assert overlay.sidebar_window.isVisible() is False


def test_21st_dev_theme_primitives_render_offscreen(qapp: QApplication) -> None:
    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QImage, QPainter, QRegion
    from PySide6.QtWidgets import QWidget

    from src.overlay.theme import BorderBeamFrame, MatchScoreBar, MetricTile, SpotlightCard

    card = SpotlightCard(highlighted=True)
    card.resize(300, 120)
    beam = BorderBeamFrame(beam_active=True)
    beam.resize(400, 100)
    tile = MetricTile("晶体矿", "#38BDF8", "9/9")
    tile.resize(110, 48)
    bar = MatchScoreBar(score=88.0, locked=True)
    bar.resize(260, 4)

    for widget in (card, beam, tile, bar):
        img = QImage(widget.size(), QImage.Format_ARGB32)
        painter = QPainter(img)
        widget.render(painter, QPoint(0, 0), QRegion(), QWidget.RenderFlag.DrawChildren)
        painter.end()
        assert img.width() > 0
        widget.close()
