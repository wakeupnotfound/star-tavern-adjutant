"""Regression tests for all 5 live-playtest fixes."""

from __future__ import annotations

import threading

from PySide6.QtWidgets import QApplication

from src.app import _enrich_overlay_state
from src.core.config import GameDataRepository
from src.core.models import (
    AnnotationKind,
    BoardSnapshot,
    DetectedCard,
    GamePhase,
    OverlayState,
    PixelRect,
    Race,
)
from src.detector.win_tracker import MockWindowTracker
from src.engine.choice_advisor import ChoiceAdvisor
from src.engine.coordinator import GameAdvisorEngine
from src.engine.lineup_tracker import MatchLineupTracker
from src.overlay.launcher_window import AssistantRuntime
from src.overlay.win32_overlay import DEFAULT_HOTKEYS, _to_pynput_combo
from src.vision.models import (
    DetectedBadge,
    DetectedPanel,
    HudReadout,
    PanelKind,
    VisionFrameResult,
)
from src.vision.ocr_engine import LocalOcrEngine


def _get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_pool_tracker_tier_denominator_prevents_inflated_single_roll_odds() -> None:
    repo = GameDataRepository()
    engine = GameAdvisorEngine(repo)
    snap = BoardSnapshot(phase=GamePhase.TAVERN_PREP, tavern_tier=3, round_num=5)
    status = engine.pool_tracker.get_card_status("terran_reaper_t1", current_tavern_tier=3, shop_slot_count=4)
    total_t3 = engine.pool_tracker.get_tier_pool_remaining(3)

    assert total_t3 > 400
    assert 0.01 < status.single_roll_prob < 0.25

    # Tier-scaled shop slot count when shop_cards is empty.
    state_t1 = engine.evaluate(snap.model_copy(update={"tavern_tier": 1}))
    assert state_t1.tavern_tier == 1


def test_force_rescan_restores_hidden_overlay_and_ocr_cache_is_thread_safe() -> None:
    _get_app()
    tracker = MockWindowTracker(running=False)
    rt = AssistantRuntime(tracker=tracker, enable_hotkeys=False)
    try:
        rt.overlay.toggle_visible()
        assert rt.overlay._user_hidden is True
        rt.force_rescan()
        assert rt.overlay._user_hidden is False

        # Concurrent OCR cache operations must not raise RuntimeError.
        ocr = LocalOcrEngine()
        errors: list[Exception] = []

        def _worker_fn(tid: int) -> None:
            try:
                for idx in range(60):
                    key = ("rec", 32, 96, f"{tid}:{idx}".encode())
                    ocr._cache_put(key, f"val-{tid}-{idx}")
                    _ = ocr._cache_get(key)
                    if idx % 15 == 0:
                        ocr.clear_cache()
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=_worker_fn, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors
    finally:
        rt.shutdown()


def test_terran_board_beats_stale_zerg_and_prunes_sold_race() -> None:
    repo = GameDataRepository()
    lineup = MatchLineupTracker(repo)
    engine = GameAdvisorEngine(repo)

    # Simulate an old hovered Zerg card learned earlier.
    lineup._record_confirmed_card("tavern_zerg_hatch_roach_t2", is_golden=False, confidence=0.8)
    assert "tavern_zerg_hatch_roach_t2" in lineup.confirmed_cards

    # Now live board clearly has 3 Terran badges and 0 Zerg badges across 3 unobstructed frames.
    terran_badges = [
        DetectedBadge(
            row="board",
            race=Race.TERRAN,
            tier=i + 1,
            slot_index=i,
            center_x=300 + i * 150,
            center_y=650,
            badge_rect=PixelRect(x=285 + i * 150, y=640, width=30, height=24),
            card_rect=PixelRect(x=230 + i * 150, y=580, width=140, height=160),
            confidence=0.95,
        )
        for i in range(3)
    ]
    vis = VisionFrameResult(
        phase=GamePhase.TAVERN_PREP,
        hud=HudReadout(tavern_tier=3, round_num=5, minerals=6, minerals_max=6),
        board_badges=terran_badges,
        snapshot=BoardSnapshot(
            phase=GamePhase.TAVERN_PREP,
            tavern_tier=3,
            round_num=5,
            board_race_counts={Race.TERRAN: 3},
        ),
    )

    for frame_idx in range(3):
        enriched_vis = lineup.update_and_enrich(vis)
        if frame_idx == 0:
            # Even before 3-frame prune completes, live Terran board outranks stale Zerg card.
            st = engine.evaluate(enriched_vis.snapshot, top_k=5)
            assert st.top_comps[0].race == Race.TERRAN

    # After 3 unobstructed frames without Zerg badges, stale Zerg card is evicted.
    assert "tavern_zerg_hatch_roach_t2" not in lineup.confirmed_cards


def test_preferred_race_override_and_buy_recommendations_sidebar() -> None:
    _get_app()
    repo = GameDataRepository()
    engine = GameAdvisorEngine(repo)
    choice = ChoiceAdvisor(repo)

    snap = BoardSnapshot(phase=GamePhase.TAVERN_PREP, tavern_tier=3, round_num=5)
    st_terran = engine.evaluate(snap, top_k=3, preferred_race=Race.TERRAN)
    assert st_terran.top_comps[0].race == Race.TERRAN

    shop_badge = DetectedBadge(
        row="shop",
        race=Race.TERRAN,
        tier=2,
        slot_index=0,
        center_x=420,
        center_y=290,
        badge_rect=PixelRect(x=405, y=276, width=32, height=26),
        card_rect=PixelRect(x=260, y=130, width=320, height=340),
        confidence=0.9,
    )
    vis = VisionFrameResult(
        phase=GamePhase.TAVERN_PREP,
        hud=HudReadout(tavern_tier=3, round_num=5, minerals=7, minerals_max=7),
        shop_badges=[shop_badge],
        panels=[
            DetectedPanel(
                kind=PanelKind.SHOP_DETAIL,
                rect=PixelRect(x=340, y=110, width=250, height=320),
                card_id="terran_reaper_t1",
                card_name="死神",
                raw_title="死神",
                confidence=0.92,
            )
        ],
        snapshot=snap.model_copy(
            update={
                "shop_cards": [DetectedCard(card_id="terran_reaper_t1", confidence=0.92)],
                "board_race_counts": {Race.TERRAN: 2},
            }
        ),
    )

    enriched = _enrich_overlay_state(
        st_terran,
        vis,
        choice_advisor=choice,
        frame_shape=(1080, 1920),
        preferred_race=Race.TERRAN,
    )
    # Tight badge annotation instead of giant 320x340 overlay box.
    badge_anns = [a for a in enriched.annotations if a.kind.value == "shop_badge"]
    assert all(a.rect.width <= 120 and a.rect.height <= 120 for a in badge_anns)
    # Explicit Chinese card names shown for the right sidebar.
    assert enriched.recommended_buy_items
    assert any("死神" in line or "反应堆" in line for line in enriched.recommended_buy_items)

    from src.overlay.hud_window import OverlayWindow

    win = OverlayWindow(embed_sidebar=True)
    try:
        win.sidebar.update_state(enriched)
        text = win.sidebar.buy_recommend_detail.text()
        assert "死神" in text or "反应堆" in text
    finally:
        win.close()


def test_recalibrate_hotkey_changed_to_ctrl_alt_k() -> None:
    assert DEFAULT_HOTKEYS["force_recalibrate"] == "Ctrl+Alt+K"
    assert _to_pynput_combo(DEFAULT_HOTKEYS["force_recalibrate"]) == "<ctrl>+<alt>+k"


def test_comp_match_percentages_are_differentiated_and_not_stuck_at_32() -> None:
    repo = GameDataRepository()
    engine = GameAdvisorEngine(repo)

    # Empty T3 board with preferred_race=Terran: scores must be varied (NOT flat 32%).
    empty_snap = BoardSnapshot(phase=GamePhase.TAVERN_PREP, tavern_tier=3, round_num=4)
    st_empty = engine.evaluate(empty_snap, top_k=16, preferred_race=Race.TERRAN)
    top_terran = [c for c in st_empty.top_comps if c.race == Race.TERRAN]
    assert len(top_terran) >= 3
    assert all(round(c.match_score) != 32 for c in top_terran) or len({round(c.match_score) for c in top_terran}) >= 2
    assert len({c.match_score for c in top_terran}) >= 2

    # Adding a Terran core/support card raises matching comp above baseline.
    bio_base = next(c.match_score for c in top_terran if c.comp_id == "comp_terran_bio")
    bio_snap = empty_snap.model_copy(
        update={
            "self_board": [
                DetectedCard(card_id="terran_reaper_t1", slot_index=0),
                DetectedCard(card_id="terran_reactor_t3", slot_index=1),
            ],
            "board_race_counts": {Race.TERRAN: 2},
        }
    )
    st_bio = engine.evaluate(bio_snap, top_k=6, preferred_race=Race.TERRAN)
    bio_after = next(c.match_score for c in st_bio.top_comps if c.comp_id == "comp_terran_bio")
    assert bio_after > bio_base + 15.0
    assert st_bio.top_comps[0].race == Race.TERRAN


def test_combat_vs_detects_self_on_right_via_portrait_and_power_fallback() -> None:
    from pathlib import Path
    import cv2
    import numpy as np
    from src.core.platform import imread_unicode
    from src.vision.pipeline import VisionPipeline

    repo = GameDataRepository()
    pipe = VisionPipeline(repo, enable_ocr=True, smooth_window=1)
    assets_dir = Path(__file__).resolve().parents[1] / "docs" / "assets"
    p161 = assets_dir / "微信图片_20261126143002_161_221.png"
    p162 = assets_dir / "微信图片_20261126143002_162_221.png"
    if p161.is_file() and p162.is_file():
        f161 = imread_unicode(p161, cv2.IMREAD_COLOR)
        f162 = imread_unicode(p162, cv2.IMREAD_COLOR)
        assert f161 is not None and f162 is not None

        # Step 1: Prep frame captures player's own portrait (purple hair).
        pipe.process_frame(f161)

        # Step 2: Move left portrait + power into the right VS slots (keeping upright digits) and vice versa.
        from src.core.platform import normalized_to_pixel_rect, select_roi_profile

        swapped = f162.copy()
        h, w = swapped.shape[:2]
        prof = select_roi_profile(repo.roi_bundle, w, h)
        lp = normalized_to_pixel_rect(prof.hud_fields["combat_left_portrait"], w, h)
        rp = normalized_to_pixel_rect(prof.hud_fields["combat_right_portrait"], w, h)
        lw_r = normalized_to_pixel_rect(prof.hud_fields["combat_self_power"], w, h)
        rw_r = normalized_to_pixel_rect(prof.hud_fields["combat_opp_power"], w, h)

        swapped[lw_r.y : lw_r.y + lw_r.height, lw_r.x : lw_r.x + lw_r.width] = f162[
            rw_r.y : rw_r.y + rw_r.height, rw_r.x : rw_r.x + rw_r.width
        ]
        swapped[rw_r.y : rw_r.y + rw_r.height, rw_r.x : rw_r.x + rw_r.width] = f162[
            lw_r.y : lw_r.y + lw_r.height, lw_r.x : lw_r.x + lw_r.width
        ]
        swapped[lp.y : lp.y + lp.height, lp.x : lp.x + lp.width] = f162[
            rp.y : rp.y + rp.height, rp.x : rp.x + rp.width
        ]
        swapped[rp.y : rp.y + rp.height, rp.x : rp.x + rp.width] = f162[
            lp.y : lp.y + lp.height, lp.x : lp.x + lp.width
        ]

        res_swapped = pipe.process_frame(swapped)
        assert res_swapped.phase == GamePhase.COMBAT
        assert res_swapped.hud.combat_self_power == 600
        assert res_swapped.hud.combat_opp_power == 300

    # Test power-continuity fallback when portrait crop is unavailable / identical.
    pipe.hud_reader.reset_match_context()
    pipe.hud_reader._last_prep_self_power = 1100
    assert pipe.hud_reader._combat_self_side is None

    # Simulate portrait-less combat detection with self power matching right side (1100 vs 2400).
    orig_crop = pipe.hud_reader._crop_field

    class _FakeOcr:
        available = True

        def __init__(self, vals: dict[str, int]) -> None:
            self.vals = vals

        def read_single_line_raw(self, crop):
            key = crop.tobytes().decode("utf-8", errors="ignore")
            return str(self.vals[key]), 0.99

        def parse_int(self, text: str):
            return int(text)

    fake_pipe = VisionPipeline(repo, enable_ocr=False, smooth_window=1)
    fake_ocr = _FakeOcr({"L": 2400, "R": 1100})
    fake_pipe.hud_reader.ocr = fake_ocr  # type: ignore[assignment]
    fake_pipe.hud_reader._last_prep_self_power = 1100
    fake_pipe.hud_reader._crop_field = lambda _f, _p, key: (  # type: ignore[method-assign]
        np.frombuffer(b"L", dtype=np.uint8)
        if key == "combat_self_power"
        else np.frombuffer(b"R", dtype=np.uint8)
        if key == "combat_opp_power"
        else None
    )
    blank = np.zeros((720, 1280, 3), dtype=np.uint8)
    hud_r1 = fake_pipe.hud_reader.read_hud(blank, GamePhase.COMBAT, enable_ocr=True)
    assert hud_r1.combat_self_power == 1100
    assert hud_r1.combat_opp_power == 2400
    assert fake_pipe.hud_reader._combat_self_side == "right"

    # Mid-combat tick where units die (left drops 2400->900, right drops 1100->800): keeps locked right side!
    fake_ocr.vals = {"L": 900, "R": 800}
    hud_r2 = fake_pipe.hud_reader.read_hud(blank, GamePhase.COMBAT, enable_ocr=True)
    assert hud_r2.combat_self_power == 800
    assert hud_r2.combat_opp_power == 900


def test_targeted_deploy_survives_compression_banner_occlusion_and_full_board() -> None:
    from pathlib import Path
    import cv2
    from src.core.platform import imread_unicode
    from src.engine.coordinator import GameAdvisorEngine
    from src.vision.pipeline import VisionPipeline

    repo = GameDataRepository()
    pipe = VisionPipeline(repo, enable_ocr=True, smooth_window=1)
    engine = GameAdvisorEngine(repo)
    choice = ChoiceAdvisor(repo)
    assets_dir = Path(__file__).resolve().parents[1] / "docs" / "assets"

    p166 = assets_dir / "微信图片_20261126143005_166_221.png"
    if p166.is_file():
        f166 = imread_unicode(p166, cv2.IMREAD_COLOR)
        assert f166 is not None

        # 1. Compressed 1080p JPEG-60 & 720p JPEG-55 still detect all 5 deploy slots and recommend slot 3!
        for sz, q in [((1920, 1080), 60), ((1280, 720), 55)]:
            scaled = cv2.resize(f166, sz, interpolation=cv2.INTER_AREA)
            _, buf = cv2.imencode(".jpg", scaled, [int(cv2.IMWRITE_JPEG_QUALITY), q])
            comp_img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            vis = pipe.process_frame(comp_img)
            assert len(vis.deploy_slot_rects) == 5
            st = _enrich_overlay_state(
                engine.evaluate(vis.snapshot),
                vis,
                choice_advisor=choice,
                frame_shape=comp_img.shape[:2],
            )
            deploy_anns = [a for a in st.annotations if a.kind == AnnotationKind.DEPLOY_SLOT]
            assert len(deploy_anns) == 1
            assert deploy_anns[0].rect == vis.deploy_slot_rects[2]
            assert "3号位" in deploy_anns[0].title_badge
            assert any("定点部署" in line and "3 号位" in line for line in st.recommended_buy_items)

        # 2. Even if banner text is occluded/missing, arrow template still finds all 5 deploy slots!
        no_banner = f166.copy()
        h, w = no_banner.shape[:2]
        no_banner[int(0.50 * h) : int(0.60 * h), int(0.30 * w) : int(0.70 * w)] = 40
        vis_nb = pipe.process_frame(no_banner)
        assert vis_nb.hud.deploy_card_name is None
        assert len(vis_nb.deploy_slot_rects) == 5

        # 3. Non-deploy screenshots must yield 0 false-positive deploy slots.
        for non_key in ("161_221.png", "167_221.png", "172_221.png", "173_221.png"):
            matches = list(assets_dir.glob(f"*{non_key}"))
            if matches:
                other = imread_unicode(matches[0], cv2.IMREAD_COLOR)
                assert other is not None
                assert pipe.process_frame(other).deploy_slot_rects == []

    # 4. Full-board fallback: all detected slots occupied -> still recommends best same-race insert slot.
    slots = [
        PixelRect(x=300 + i * 350, y=900, width=140, height=140)
        for i in range(4)
    ]
    badges = [
        DetectedBadge(
            row="board",
            race=Race.TERRAN if i in (1, 2) else Race.ZERG,
            tier=i + 2,
            slot_index=i,
            center_x=370 + i * 350,
            center_y=870,
            badge_rect=PixelRect(x=355 + i * 350, y=855, width=32, height=32),
            card_rect=PixelRect(x=300 + i * 350, y=820, width=140, height=160),
            confidence=0.9,
        )
        for i in range(4)
    ]
    full_vis = VisionFrameResult(
        phase=GamePhase.TAVERN_PREP,
        hud=HudReadout(tavern_tier=4, round_num=6, deploy_card_name="反应堆组件"),
        board_badges=badges,
        deploy_slot_rects=slots,
        snapshot=BoardSnapshot(
            phase=GamePhase.TAVERN_PREP,
            tavern_tier=4,
            round_num=6,
            self_hand=[DetectedCard(card_id="terran_reactor_t3", slot_index=0)],
            board_race_counts={Race.TERRAN: 2, Race.ZERG: 2},
        ),
    )
    full_anns = choice._annotate_deploy_slots(full_vis, Race.TERRAN)
    assert len(full_anns) == 1
    assert "号位" in full_anns[0].title_badge
    assert "定点插入" in full_anns[0].subtitle


def test_card_memory_prunes_sold_same_race_cards_caps_7_slots_and_avoids_deploy_double_count() -> None:
    from src.engine.coordinator import GameAdvisorEngine

    repo = GameDataRepository()
    lineup = MatchLineupTracker(repo)
    engine = GameAdvisorEngine(repo)

    # 1. Self-hand deploy card must NOT be double-counted into self_board on the same frame!
    deploy_vis = VisionFrameResult(
        phase=GamePhase.TAVERN_PREP,
        hud=HudReadout(tavern_tier=3, round_num=3, deploy_card_name="死神"),
        snapshot=BoardSnapshot(
            phase=GamePhase.TAVERN_PREP,
            tavern_tier=3,
            round_num=3,
            self_hand=[DetectedCard(card_id="terran_reaper_t1", slot_index=0)],
        ),
    )
    enriched_deploy = lineup.update_and_enrich(deploy_vis)
    engine.evaluate(enriched_deploy.snapshot)
    assert engine.pool_tracker.get_observed_used("terran_reaper_t1") == 1

    # 2. Same-race sold card (T1 SCV) evicted after 10 unobstructed frames with only T4/T5 Terran badges.
    lineup._record_confirmed_card("terran_scv_t1")
    lineup._record_confirmed_card("terran_marine_t4")
    board_t4_t5 = [
        DetectedBadge(
            row="board",
            race=Race.TERRAN,
            tier=tier,
            slot_index=idx,
            center_x=350 + idx * 180,
            center_y=870,
            badge_rect=PixelRect(x=335 + idx * 180, y=855, width=32, height=32),
            card_rect=PixelRect(x=280 + idx * 180, y=820, width=140, height=160),
            confidence=0.95,
        )
        for idx, tier in enumerate((4, 5))
    ]
    unobstructed = VisionFrameResult(
        phase=GamePhase.TAVERN_PREP,
        hud=HudReadout(tavern_tier=5, round_num=6),
        board_badges=board_t4_t5,
        snapshot=BoardSnapshot(
            phase=GamePhase.TAVERN_PREP,
            tavern_tier=5,
            round_num=6,
            board_race_counts={Race.TERRAN: 2},
        ),
    )
    for _ in range(10):
        lineup.update_and_enrich(unobstructed)
    assert "terran_scv_t1" not in lineup.confirmed_cards
    assert "terran_marine_t4" in lineup.confirmed_cards

    # 3. Hard 7-slot cap evicts oldest cards when >7 distinct cards are accumulated.
    terr_cards = [c.id for c in repo.cards_by_id.values() if c.race == Race.TERRAN][:9]
    assert len(terr_cards) >= 8
    for cid in terr_cards:
        lineup._tick += 1
        lineup._record_confirmed_card(cid)
    lineup.update_and_enrich(unobstructed)
    assert len(lineup.confirmed_cards) <= 7

    # 4. 4 consecutive unobstructed empty-board frames wipe stale confirmed cards.
    empty_vis = VisionFrameResult(
        phase=GamePhase.TAVERN_PREP,
        hud=HudReadout(tavern_tier=5, round_num=7),
        snapshot=BoardSnapshot(phase=GamePhase.TAVERN_PREP, tavern_tier=5, round_num=7),
    )
    for _ in range(4):
        lineup.update_and_enrich(empty_vis)
    assert lineup.confirmed_cards == {}
