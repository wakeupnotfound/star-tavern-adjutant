"""Tests for official SC2 6119 read-only client API, opponent scouting isolation, combat VS OCR, and pool returns."""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import pytest
from PySide6.QtWidgets import QApplication

from src.core.config import GameDataRepository
from src.core.models import (
    BoardSnapshot,
    DetectedCard,
    GamePhase,
    OpponentIntelSummary,
    OverlayState,
    PixelRect,
    Race,
)
from src.core.platform import imread_unicode
from src.detector.sc2_client_api import SC2LocalApiClient
from src.engine.coordinator import GameAdvisorEngine
from src.engine.lineup_tracker import MatchLineupTracker
from src.engine.opponent_tracker import OpponentIntelTracker
from src.overlay.widgets import TacticalSidebar
from src.vision.models import DetectedBadge, DetectedPanel, HudReadout, PanelKind, VisionFrameResult
from src.vision.pipeline import VisionPipeline

ASSETS_DIR = Path(__file__).resolve().parents[1] / "docs" / "assets"


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_sc2_local_api_parsing_and_new_match_transitions() -> None:
    payloads = {
        "ui": {"activeScreens": ["ScreenScore/ScreenScore"]},
        "game": {"isReplay": False, "displayTime": 420.0, "players": []},
    }

    def fake_fetcher(url: str, _timeout: float):
        if url.endswith("/ui"):
            return payloads["ui"]
        return payloads["game"]

    client = SC2LocalApiClient(min_poll_interval=0.0, fetcher=fake_fetcher)

    st_menu = client.poll(force=True)
    assert st_menu.reachable is True
    assert st_menu.in_menu is True
    assert st_menu.in_game is False
    assert client.detect_new_match_transition(st_menu) is False

    # Entering active match -> transition triggers once
    payloads["ui"] = {"activeScreens": []}
    payloads["game"] = {
        "isReplay": False,
        "displayTime": 12.0,
        "players": [
            {"id": 1, "name": "Junie", "type": "user", "race": "Terr", "result": "Undecided"},
            {"id": 2, "name": "Alpha", "type": "user", "race": "Prot", "result": "Undecided"},
            {"id": 3, "name": "Beta", "type": "user", "race": "Zerg", "result": "Defeat"},
        ],
    }
    st_game1 = client.poll(force=True)
    assert st_game1.in_game is True
    assert len(st_game1.players) == 3
    assert st_game1.players[1].alive is True
    assert st_game1.players[2].alive is False
    assert client.detect_new_match_transition(st_game1) is True
    assert client.detect_new_match_transition(st_game1) is False

    # Unreachable SC2 client degrades cleanly without raising
    down_client = SC2LocalApiClient(min_poll_interval=0.0, fetcher=lambda _u, _t: None)
    st_down = down_client.poll(force=True)
    assert st_down.reachable is False
    assert st_down.in_game is False


def test_opponent_scouting_isolation_and_eliminated_pool_return() -> None:
    repo = GameDataRepository()
    lineup = MatchLineupTracker(repo)
    opp_tracker = OpponentIntelTracker(repo)
    engine = GameAdvisorEngine(repo)

    # 1. Establish player's own Terran lineup first
    self_vis = VisionFrameResult(
        phase=GamePhase.TAVERN_PREP,
        hud=HudReadout(tavern_tier=4, round_num=5, minerals=6),
        board_badges=[
            DetectedBadge(
                row="board",
                slot_index=0,
                center_x=500,
                center_y=900,
                badge_rect=PixelRect(x=460, y=860, width=77, height=77),
                card_rect=PixelRect(x=340, y=830, width=320, height=340),
                race=Race.TERRAN,
                tier=4,
                confidence=0.95,
            )
        ],
        panels=[
            DetectedPanel(
                kind=PanelKind.BOARD_DETAIL,
                rect=PixelRect(x=475, y=484, width=386, height=494),
                card_id="terran_marine_t4",
                card_name="机枪兵",
                confidence=0.95,
            )
        ],
        snapshot=BoardSnapshot(
            phase=GamePhase.TAVERN_PREP,
            round_num=5,
            tavern_tier=4,
            self_board=[DetectedCard(card_id="terran_marine_t4", slot_index=0)],
            board_race_counts={Race.TERRAN: 1},
        ),
    )
    enriched_self = lineup.update_and_enrich(self_vis)
    assert "terran_marine_t4" in lineup.confirmed_cards

    # 2. Switch into scouting opponent p2_Alpha via 6119 API roster
    api_client = SC2LocalApiClient(
        min_poll_interval=0.0,
        fetcher=lambda u, _t: {"activeScreens": []}
        if u.endswith("/ui")
        else {
            "isReplay": False,
            "displayTime": 240.0,
            "players": [
                {"id": 1, "name": "Junie", "type": "user", "result": "Undecided"},
                {"id": 2, "name": "Alpha", "type": "user", "result": "Undecided"},
            ],
        },
    )
    status = api_client.poll(force=True)
    opp_tracker.sync_from_sc2_api(status)
    chosen = opp_tracker.set_scouting_target("p2_Alpha")
    assert chosen == "p2_Alpha"

    # Observe golden Protoss Colossi on Alpha's board
    scout_vis = VisionFrameResult(
        phase=GamePhase.TAVERN_PREP,
        hud=HudReadout(tavern_tier=5, round_num=5, combat_power=4200),
        board_badges=[
            DetectedBadge(
                row="board",
                slot_index=0,
                center_x=500,
                center_y=900,
                badge_rect=PixelRect(x=460, y=860, width=77, height=77),
                card_rect=PixelRect(x=340, y=830, width=320, height=340),
                race=Race.PROTOSS,
                tier=5,
                is_golden=True,
                confidence=0.95,
            )
        ],
        panels=[
            DetectedPanel(
                kind=PanelKind.BOARD_DETAIL,
                rect=PixelRect(x=475, y=484, width=386, height=494),
                is_golden=True,
                card_id="protoss_colossus_t5",
                card_name="火巨像",
                confidence=0.95,
            )
        ],
        snapshot=BoardSnapshot(
            phase=GamePhase.TAVERN_PREP,
            round_num=5,
            tavern_tier=5,
            self_board=[DetectedCard(card_id="protoss_colossus_t5", is_golden=True, slot_index=0)],
            board_race_counts={Race.PROTOSS: 3},
        ),
    )
    opp_tracker.record_scout_frame(scout_vis)
    preserved = lineup.build_preserved_snapshot(scout_vis)

    # Self lineup must NOT be polluted by scouted Protoss cards!
    assert "protoss_colossus_t5" not in lineup.confirmed_cards
    assert [c.card_id for c in preserved.snapshot.self_board] == ["terran_marine_t4"]
    assert preserved.snapshot.board_race_counts.get(Race.PROTOSS, 0) == 0

    # CardPoolTracker deducts Alpha's golden 火巨像 (3 copies out of 9 -> 6 left)
    snap_with_opp = enriched_self.snapshot.model_copy(
        update={"opponents": opp_tracker.build_opponent_snapshots()}
    )
    engine.evaluate(snap_with_opp)
    assert engine.pool_tracker.get_remaining_estimate("protoss_colossus_t5") == 6

    # 3. Eliminate Alpha -> cards return to pool (9 left)
    opp_tracker.mark_eliminated("p2_Alpha")
    snap_after_elim = enriched_self.snapshot.model_copy(
        update={"opponents": opp_tracker.build_opponent_snapshots()}
    )
    engine.evaluate(snap_after_elim)
    assert engine.pool_tracker.get_remaining_estimate("protoss_colossus_t5") == 9


def test_combat_vs_power_ocr_on_real_screenshots() -> None:
    if not ASSETS_DIR.is_dir() or not list(ASSETS_DIR.glob("*.png")):
        pytest.skip("docs/assets/ screenshots not present")

    repo = GameDataRepository()
    pipe = VisionPipeline(repo, enable_ocr=True, smooth_window=1)
    opp_tracker = OpponentIntelTracker(repo)

    f162 = imread_unicode(ASSETS_DIR / "微信图片_20261126143002_162_221.png", cv2.IMREAD_COLOR)
    f163 = imread_unicode(ASSETS_DIR / "微信图片_20261126143003_163_221.png", cv2.IMREAD_COLOR)
    assert f162 is not None and f163 is not None

    r162 = pipe.process_frame(f162)
    assert r162.phase == GamePhase.COMBAT
    assert r162.hud.combat_self_power == 600
    assert r162.hud.combat_opp_power == 300
    opp_tracker.record_combat_readout(r162.hud)
    assert "600 vs 对手 300" in opp_tracker.last_combat_matchup

    r163 = pipe.process_frame(f163)
    assert r163.phase == GamePhase.COMBAT
    assert r163.hud.combat_self_power == 1200
    assert r163.hud.combat_opp_power == 600


def test_sidebar_opponent_intel_and_scouting_signals(qapp: QApplication) -> None:
    sidebar = TacticalSidebar()
    scouts = []
    elims = []
    sidebar.scoutTargetChanged.connect(scouts.append)
    sidebar.opponentEliminated.connect(elims.append)

    state = OverlayState(
        phase=GamePhase.TAVERN_PREP,
        tavern_tier=4,
        round_num=5,
        sc2_api_connected=True,
        alive_players_count=4,
        scouting_opponent_id="p2_Alpha",
        combat_matchup_summary="战斗对比：己方 1200 vs 对手 600（优势明显）",
        opponent_summaries=[
            OpponentIntelSummary(
                opponent_id="p2_Alpha",
                name="Alpha",
                alive=True,
                dominant_race=Race.PROTOSS,
                known_cards=["火巨像★"],
            )
        ],
    )
    sidebar.update_state(state)
    qapp.processEvents()

    assert "6119已连" in sidebar.api_status_badge.text()
    assert "Alpha" in sidebar.scout_toggle_btn.text()
    assert "正在侦查" in sidebar.opponent_hint_lbl.text()

    # Clicking scout button cycles off p2_Alpha back to self (None)
    sidebar.scout_toggle_btn.click()
    qapp.processEvents()
    assert scouts == [None]
    sidebar.close()
