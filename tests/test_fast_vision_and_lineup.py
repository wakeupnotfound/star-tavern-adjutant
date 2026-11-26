"""Tests for sub-second OCR latency, crop caching, MatchLineupTracker, expanded comps, and async worker."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Dict

import cv2
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from src.core.config import GameDataRepository
from src.core.models import (
    BoardSnapshot,
    DetectedCard,
    GamePhase,
    Race,
)
from src.core.platform import ScreenCapturerBase, WindowGeometry, imread_unicode
from src.detector.win_tracker import MockWindowTracker
from src.engine.coordinator import GameAdvisorEngine
from src.engine.lineup_tracker import MatchLineupTracker
from src.overlay.launcher_window import AssistantRuntime
from src.overlay.widgets import TacticalSidebar
from src.vision.models import HudReadout, VisionFrameResult
from src.vision.pipeline import VisionPipeline

ASSETS_DIR = Path(__file__).resolve().parents[1] / "docs" / "assets"

SHOTS: Dict[str, str] = {
    "160": "微信图片_20261126143001_160_221.png",
    "161": "微信图片_20261126143002_161_221.png",
    "166": "微信图片_20261126143005_166_221.png",
    "168": "微信图片_20261126143006_168_221.png",
    "169": "微信图片_20261126143007_169_221.png",
    "170": "微信图片_20261126143008_170_221.png",
    "173": "微信图片_20261126143010_173_221.png",
}


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _load_shot(key: str) -> np.ndarray:
    path = ASSETS_DIR / SHOTS[key]
    if not path.is_file():
        pytest.skip(f"Missing screenshot: {path}")
    img = imread_unicode(path, cv2.IMREAD_COLOR)
    assert img is not None
    return img


def test_subsecond_modal_latency_and_crop_cache() -> None:
    if not ASSETS_DIR.is_dir() or not list(ASSETS_DIR.glob("*.png")):
        pytest.skip("docs/assets/ screenshots not present")

    repo = GameDataRepository()
    pipe = VisionPipeline(repo, enable_ocr=True, smooth_window=2)
    assert pipe.ocr.available is True

    # Warm up ONNX runtime once, then clear crop cache for true cold measurement.
    pipe.process_frame(_load_shot("161"))
    pipe.ocr.clear_cache()

    cold_limit = 1200.0 if os.environ.get("CI") else 450.0
    warm_limit = 350.0 if os.environ.get("CI") else 120.0

    for key in ("168", "169", "170"):
        frame = _load_shot(key)
        cold_res = pipe.process_frame(frame)
        warm_res = pipe.process_frame(frame)
        assert len(cold_res.panels) >= 3
        assert cold_res.latency_ms < cold_limit, f"Shot {key} cold={cold_res.latency_ms}ms"
        assert warm_res.latency_ms < warm_limit, f"Shot {key} warm={warm_res.latency_ms}ms"
        assert warm_res.latency_ms <= cold_res.latency_ms + 25.0


def test_match_lineup_tracker_persistence_and_reset() -> None:
    if not ASSETS_DIR.is_dir() or not list(ASSETS_DIR.glob("*.png")):
        pytest.skip("docs/assets/ screenshots not present")

    repo = GameDataRepository()
    pipe = VisionPipeline(repo, enable_ocr=True, smooth_window=1)
    tracker = MatchLineupTracker(repo)

    # Hero -> Deploy -> Board Popup -> Occluded Choice Modal
    for key in ("160", "166", "173"):
        vis = pipe.process_frame(_load_shot(key))
        tracker.update_and_enrich(vis)

    # Frame 168 has TRIPLE_MODAL covering center; tracker must retain hero + board cards + Protoss races.
    vis168 = pipe.process_frame(_load_shot("168"))
    enriched168 = tracker.update_and_enrich(vis168)

    assert enriched168.snapshot.hero_id == "hero_cyclone"
    owned_ids = {c.card_id for c in enriched168.snapshot.self_board}
    assert "tavern_protoss_blade_of_aiur_t1" in owned_ids
    assert "tavern_protoss_golden_armada_t5" in owned_ids
    assert enriched168.snapshot.board_race_counts.get(Race.PROTOSS, 0) >= 3

    summary = tracker.format_summary()
    assert "飓风" in summary
    assert "神族" in summary
    assert "艾尔之刃" in summary
    assert "黄金舰队" in summary

    # Game-over phase automatically resets match state.
    tracker.update_and_enrich(
        VisionFrameResult(
            phase=GamePhase.GAME_OVER,
            hud=HudReadout(),
            snapshot=BoardSnapshot(phase=GamePhase.GAME_OVER),
        )
    )
    assert tracker.hero_id is None
    assert tracker.confirmed_cards == {}


def test_expanded_meta_catalog_and_sidebar_filters(qapp: QApplication) -> None:
    repo = GameDataRepository()
    assert len(repo.cards_by_id) >= 58
    assert len(repo.comps_by_id) >= 15
    races_present = {c.race for c in repo.comp_catalog.comps}
    assert races_present == {Race.TERRAN, Race.PROTOSS, Race.ZERG, Race.NEUTRAL}

    # Substring matching must not let 1-char alias "牛" shadow "牛头人".
    tauren = repo.find_card_by_name("牛头人")
    assert tauren is not None
    assert tauren.id == "tavern_terran_tauren_t3"

    engine = GameAdvisorEngine(repo)
    snap = BoardSnapshot(
        phase=GamePhase.TAVERN_PREP,
        tavern_tier=5,
        hero_id="hero_nova",
        self_board=[DetectedCard(card_id="tavern_terran_covert_ops_t6", slot_index=0)],
        board_race_counts={Race.TERRAN: 5},
    )
    state = engine.evaluate(snap, top_k=6).model_copy(
        update={
            "current_lineup_summary": "指挥官：诺娃 · 主力：人族×5 · 已记卡牌：隐秘行动",
            "parse_latency_ms": 68.5,
        }
    )
    assert len(state.top_comps) == 6
    assert len(state.all_comps) >= 15

    sidebar = TacticalSidebar()
    sidebar.update_state(state)
    qapp.processEvents()

    assert "68ms" in sidebar.status_label.text() or "69ms" in sidebar.status_label.text()
    assert "诺娃" in sidebar.lineup_detail.text()
    assert "Top 6" in sidebar.comp_header.text()

    # Click Protoss race filter pill and verify header & filtered cards update.
    sidebar._filter_buttons[Race.PROTOSS].click()
    qapp.processEvents()
    assert "神" in sidebar.comp_header.text()

    reset_hits = []
    sidebar.matchResetRequested.connect(lambda: reset_hits.append(True))
    sidebar.reset_lineup_btn.click()
    qapp.processEvents()
    assert reset_hits == [True]
    sidebar.close()


class _StaticFrameCapturer(ScreenCapturerBase):
    def __init__(self, frame: np.ndarray) -> None:
        self._frame = frame

    def capture_client_area(self, geom: WindowGeometry):
        return self._frame


def test_async_vision_worker_runtime(qapp: QApplication) -> None:
    frame = _load_shot("169")
    tracker = MockWindowTracker(running=True, focused=True, width=frame.shape[1], height=frame.shape[0])
    capturer = _StaticFrameCapturer(frame)
    runtime = AssistantRuntime(tracker=tracker, capturer=capturer, enable_hotkeys=False)

    assert runtime.start() is True
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        qapp.processEvents()
        if runtime.overlay.sidebar.comp_header.text() == "推荐阵容 Top 6" and runtime._last_phase is not None:
            break
        time.sleep(0.05)

    assert runtime._last_phase == GamePhase.TAVERN_PREP
    assert "神族" in runtime.overlay.sidebar.lineup_detail.text()
    runtime.shutdown()
