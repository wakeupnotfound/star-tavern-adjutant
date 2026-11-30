"""Tests for Milestone 4 (Plan A: 190+ CN card catalog + pack-aware pool; Plan C: UnknownCardRecorder)."""

from __future__ import annotations

import json
import shutil
import threading
from pathlib import Path

from PySide6.QtWidgets import QApplication

from scripts.sync_tavern_catalog import merge_upstream_cards
from src.core.config import GameDataRepository
from src.core.models import (
    BoardSnapshot,
    DetectedCard,
    GamePhase,
    PixelRect,
    Race,
)
from src.detector.win_tracker import MockWindowTracker
from src.engine.pool_tracker import CardPoolTracker
from src.overlay.launcher_window import AssistantRuntime, LauncherWindow
from src.vision.models import (
    DetectedBadge,
    DetectedPanel,
    HudReadout,
    PanelKind,
    VisionFrameResult,
)
from src.vision.unknown_card_recorder import UnknownCardRecorder


def _get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_expanded_catalog_integrity_and_zero_choice_collisions() -> None:
    repo = GameDataRepository()
    assert len(repo.cards_by_id) >= 180

    # All 4 races and all 6 tavern tiers covered.
    races = {c.race for c in repo.cards_by_id.values()}
    tiers = {c.tier for c in repo.cards_by_id.values()}
    assert races == {Race.TERRAN, Race.PROTOSS, Race.ZERG, Race.NEUTRAL}
    assert tiers == {1, 2, 3, 4, 5, 6}

    # Verify newly added expansion/core cards resolve by Chinese name.
    assert repo.find_card_by_name("虫群先锋") is not None
    assert repo.find_card_by_name("暗影卫队") is not None
    assert repo.find_card_by_name("征兵令") is not None

    # Choices (upgrades / alliances) must not be shadowed by card names.
    choice_names = {
        nm.strip().lower()
        for grp in (repo.choice_catalog.upgrades, repo.choice_catalog.alliances)
        for item in grp
        for nm in [item.name_zh, *item.aliases]
        if nm.strip()
    }
    card_exact = {c.name_zh.strip().lower() for c in repo.cards_by_id.values()}
    assert not (card_exact & choice_names)


def test_merge_upstream_cards_normalization_and_dedup() -> None:
    existing = {
        "schema_version": "1.0.0",
        "server": "CN",
        "language": "zh-CN",
        "pool_size_by_tier": {"1": 16, "2": 15, "3": 13, "4": 11, "5": 9, "6": 7},
        "cards": [
            {
                "id": "existing_academy",
                "name_zh": "陆军学院",
                "name_en": "Academy",
                "aliases": ["军事学院"],
                "tier": 3,
                "race": "Terran",
            }
        ],
    }
    upstream = [
        {
            "name": "核心",
            "cards": [
                {"id": "测试星灵卡", "race": "Protess", "level": 2, "value": 800},
                {"id": "军事学院", "race": "Terran", "level": 4, "value": 1500},
                {"id": "护盾充能", "race": "Protess", "level": 3, "value": 900},
            ],
        },
        {
            "name": "同卵双狗",
            "cards": [
                {"id": "探机", "race": "Neutral", "level": 0, "value": 300},
                {"id": "测试星灵卡", "race": "Protess", "level": 5, "value": 999},
                {"id": "双狗测试卡", "race": "Zerg", "level": 3, "value": 1100},
            ],
        },
    ]
    merged, added = merge_upstream_cards(
        existing_catalog=existing,
        upstream_packs=upstream,
        tags_map={"cardTags": {"双狗测试卡": {"Zerg": 3, "单位": 2, "pack": "同卵双狗"}}},
        choice_names={"护盾充能"},
    )
    assert added == 2
    by_name = {c["name_zh"]: c for c in merged["cards"]}
    assert by_name["陆军学院"]["pack"] == "核心"
    assert "军事学院" not in by_name
    assert "探机" not in by_name
    assert "护盾充能" not in by_name
    assert by_name["测试星灵卡"]["race"] == "Protoss"
    assert by_name["测试星灵卡"]["tier"] == 2
    assert "单位" in by_name["双狗测试卡"]["tags"]


def test_pack_aware_pool_tracker_activates_observed_expansion() -> None:
    repo = GameDataRepository()
    tracker = CardPoolTracker(repo)

    exp_card = next((c for c in repo.cards_by_id.values() if c.pack != "核心"), None)
    assert exp_card is not None

    base_total = tracker.get_tier_pool_remaining(6)

    # Observing an expansion card activates its pack in the denominator.
    snap = BoardSnapshot(
        tavern_tier=6,
        self_board=[DetectedCard(card_id=exp_card.id, slot_index=0)],
    )
    tracker.update_from_snapshot(snap)
    active_total = tracker.get_tier_pool_remaining(6)
    assert active_total > base_total


def test_unknown_card_recorder_captures_filters_and_merges(tmp_path: Path) -> None:
    # Prepare an isolated copy of data/ so live cards_cn.json stays untouched.
    data_copy = tmp_path / "data"
    shutil.copytree(Path(__file__).resolve().parents[1] / "data", data_copy)
    repo = GameDataRepository(data_dir=data_copy)

    unknown_path = tmp_path / "unknown_cards.json"
    recorder = UnknownCardRecorder(unknown_path)

    vis = VisionFrameResult(
        phase=GamePhase.TAVERN_PREP,
        hud=HudReadout(
            tavern_tier=4,
            round_num=7,
            deploy_card_name="未知部署单位",
        ),
        shop_badges=[
            DetectedBadge(
                row="shop",
                race=Race.PROTOSS,
                tier=4,
                slot_index=0,
                center_x=400,
                center_y=280,
                badge_rect=PixelRect(x=384, y=266, width=32, height=28),
                card_rect=PixelRect(x=300, y=150, width=200, height=260),
                confidence=0.9,
            )
        ],
        panels=[
            # Unknown card near a T4 Protoss shop badge -> captured as Protoss T4
            DetectedPanel(
                kind=PanelKind.SHOP_DETAIL,
                rect=PixelRect(x=310, y=140, width=220, height=260),
                raw_title="星灵测试新卡",
                raw_desc="折跃并触发额外能量强度增益",
                confidence=0.9,
            ),
            # UI noise stopword -> filtered out
            DetectedPanel(
                kind=PanelKind.SHOP_DETAIL,
                rect=PixelRect(x=600, y=140, width=220, height=260),
                raw_title="选择卡牌",
                confidence=0.9,
            ),
            # Already known upgrade -> filtered out
            DetectedPanel(
                kind=PanelKind.TRIPLE_MODAL,
                rect=PixelRect(x=600, y=140, width=220, height=260),
                raw_title="力大砖飞",
                confidence=0.9,
            ),
        ],
        snapshot=BoardSnapshot(phase=GamePhase.TAVERN_PREP, tavern_tier=4, round_num=7),
    )

    newly = recorder.record_from_vision_result(vis, repo)
    assert set(newly) == {"星灵测试新卡", "未知部署单位"}
    assert unknown_path.is_file()

    pending = {e["name_zh"]: e for e in recorder.list_pending()}
    assert "选择卡牌" not in pending
    assert "力大砖飞" not in pending
    assert pending["星灵测试新卡"]["inferred_race"] == "Protoss"
    assert pending["星灵测试新卡"]["inferred_tier"] == 4

    # Thread-safe repeat sightings.
    errors: list[Exception] = []

    def _hit() -> None:
        try:
            for _ in range(10):
                recorder.record_from_vision_result(vis, repo)
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_hit) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert recorder.pending_count() == 2

    # Promote into temp catalog and reload repository.
    catalog_path = data_copy / "cards" / "cards_cn.json"
    promoted = recorder.merge_into_catalog(catalog_path, min_seen=1)
    assert promoted == 2
    assert recorder.pending_count() == 0

    reloaded_count = repo.reload_cards()
    assert reloaded_count >= 182
    found = repo.find_card_by_name("星灵测试新卡")
    assert found is not None
    assert found.race == Race.PROTOSS
    assert found.tier == 4
    assert found.pack == "自动收录"

    # Re-verify JSON persistence.
    saved = json.loads(catalog_path.read_text(encoding="utf-8"))
    assert any(c["name_zh"] == "未知部署单位" for c in saved["cards"])


def test_runtime_and_launcher_merge_unknown_cards(tmp_path: Path) -> None:
    _get_app()
    data_copy = tmp_path / "data"
    shutil.copytree(Path(__file__).resolve().parents[1] / "data", data_copy)
    repo = GameDataRepository(data_dir=data_copy)
    recorder = UnknownCardRecorder(tmp_path / "unknown_cards.json")

    rt = AssistantRuntime(
        repo=repo,
        tracker=MockWindowTracker(running=False),
        enable_hotkeys=False,
        unknown_recorder=recorder,
    )
    win = LauncherWindow(runtime=rt)
    try:
        assert hasattr(win, "merge_unknown_btn")
        assert rt.merge_unknown_cards() == 0
    finally:
        win._force_quit = True
        win.close()
        rt.shutdown()
