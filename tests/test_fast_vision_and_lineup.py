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

    cold_limit = 1500.0 if os.environ.get("CI") else 450.0
    warm_limit = 350.0 if os.environ.get("CI") else 120.0
    jitter_slack = 100.0 if os.environ.get("CI") else 25.0

    for key in ("168", "169", "170"):
        frame = _load_shot(key)
        cold_res = pipe.process_frame(frame)
        cache_after_cold = len(pipe.ocr._cache)
        assert cache_after_cold > 0

        warm_a = pipe.process_frame(frame)
        warm_b = pipe.process_frame(frame)
        best_warm = min(warm_a.latency_ms, warm_b.latency_ms)

        assert len(cold_res.panels) >= 3
        assert len(pipe.ocr._cache) == cache_after_cold
        assert cold_res.latency_ms < cold_limit, f"Shot {key} cold={cold_res.latency_ms}ms"
        assert best_warm < warm_limit, f"Shot {key} warm={best_warm}ms"
        assert best_warm <= cold_res.latency_ms + jitter_slack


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


def test_unseen_choice_modal_always_recommends_and_shop_skip_label() -> None:
    from src.core.models import AnnotationKind, HighlightLevel, PixelRect
    from src.engine.choice_advisor import ChoiceAdvisor
    from src.overlay.win32_overlay import apply_win32_exclude_from_capture
    from src.vision.models import DetectedPanel, PanelKind

    if os.name != "nt":
        assert apply_win32_exclude_from_capture(0, True) is False

    repo = GameDataRepository()
    advisor = ChoiceAdvisor(repo)
    engine = GameAdvisorEngine(repo)
    engine.lock_comp("comp_terran_bio")

    snap = BoardSnapshot(
        phase=GamePhase.TAVERN_PREP,
        tavern_tier=1,
        round_num=1,
        minerals=10,
        board_race_counts={Race.TERRAN: 2},
    )
    # Completely unseen card titles should still infer Terran/Reactor and produce Rank 1 GOLD!
    vis_modal = VisionFrameResult(
        phase=GamePhase.TAVERN_PREP,
        hud=HudReadout(tavern_tier=1, round_num=1, minerals=10, upgrade_cost=5),
        panels=[
            DetectedPanel(
                kind=PanelKind.TRIPLE_MODAL,
                rect=PixelRect(x=680, y=470, width=386, height=494),
                raw_title="未知虫群牌",
                raw_desc="每回合结束时孵化异虫 蟑螂 4",
            ),
            DetectedPanel(
                kind=PanelKind.TRIPLE_MODAL,
                rect=PixelRect(x=1087, y=470, width=386, height=494),
                raw_title="未知生化兵营",
                raw_desc="快速生产陆战队员 幽魂 反应堆 1",
            ),
            DetectedPanel(
                kind=PanelKind.TRIPLE_MODAL,
                rect=PixelRect(x=1494, y=470, width=386, height=494),
                raw_title="未知异星机械",
                raw_desc="普通单位 2",
            ),
        ],
        snapshot=snap,
    )
    st = engine.evaluate(snap)
    anns_modal = advisor.build_annotations(vis_modal, st, frame_shape=(1440, 2560))
    modal_picks = [a for a in anns_modal if a.kind == AnnotationKind.MODAL_CHOICE]
    assert len(modal_picks) >= 1
    assert modal_picks[0].level == HighlightLevel.GOLD
    assert modal_picks[0].rect.x == 1087  # Terran + Reactor option selected!

    # Non-core shop card hover should say 可跳过 instead of 查看中.
    vis_hover = VisionFrameResult(
        phase=GamePhase.TAVERN_PREP,
        hud=HudReadout(tavern_tier=1, round_num=1, minerals=10, upgrade_cost=5),
        panels=[
            DetectedPanel(
                kind=PanelKind.SHOP_DETAIL,
                rect=PixelRect(x=475, y=484, width=386, height=494),
                raw_title="孵化蟑螂",
                card_id="tavern_zerg_hatch_roach_t2",
                card_name="孵化蟑螂",
            )
        ],
        snapshot=snap,
    )
    anns_hover = advisor.build_annotations(vis_hover, st, frame_shape=(1440, 2560))
    shop_anns = [a for a in anns_hover if a.kind == AnnotationKind.SHOP_CARD]
    assert shop_anns and "可跳过" in shop_anns[0].title_badge
    assert "查看中" not in shop_anns[0].title_badge

    # Minerals=10 vs upgrade_cost=5 at T1 -> recommends upgrading T1->T2 & highlights upgrade button!
    should_upg, msg, _ = advisor.advise_tavern_upgrade(vis_hover, st)
    assert should_upg is True
    assert "建议立即升本 T1→T2" in msg
    assert any(
        a.kind == AnnotationKind.ACTION_HINT and "建议升本" in a.title_badge
        for a in anns_hover
    )

    # Tier 1 with 3 minerals and cost 5 -> says how many more minerals needed.
    vis_poor = VisionFrameResult(
        phase=GamePhase.TAVERN_PREP,
        hud=HudReadout(tavern_tier=1, round_num=1, minerals=3, upgrade_cost=5),
        snapshot=snap.model_copy(update={"minerals": 3}),
    )
    should_upg_poor, msg_poor, _ = advisor.advise_tavern_upgrade(vis_poor, st)
    assert should_upg_poor is False
    assert "还差 2 矿" in msg_poor

    # Tier 6 -> max level message.
    vis_max = VisionFrameResult(
        phase=GamePhase.TAVERN_PREP,
        hud=HudReadout(tavern_tier=6, round_num=12, minerals=12, upgrade_cost=0),
        snapshot=snap.model_copy(update={"tavern_tier": 6}),
    )
    should_upg_max, msg_max, _ = advisor.advise_tavern_upgrade(vis_max, st)
    assert should_upg_max is False
    assert "满级" in msg_max
