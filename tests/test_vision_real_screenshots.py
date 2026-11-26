"""Real-screenshot regression tests for the dual-engine vision pipeline (docs/assets/)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict

import cv2
import pytest

from src.core.config import GameDataRepository
from src.core.models import BoardSnapshot, DetectedCard, GamePhase, Race
from src.core.platform import imread_unicode
from src.vision.models import PanelKind
from src.vision.pipeline import VisionPipeline
from src.vision.smoother import TemporalSmoother

ASSETS_DIR = Path(__file__).resolve().parents[1] / "docs" / "assets"

SHOTS: Dict[str, str] = {
    "160": "微信图片_20261126143001_160_221.png",
    "161": "微信图片_20261126143002_161_221.png",
    "162": "微信图片_20261126143002_162_221.png",
    "163": "微信图片_20261126143003_163_221.png",
    "164": "微信图片_20261126143003_164_221.png",
    "165": "微信图片_20261126143004_165_221.png",
    "166": "微信图片_20261126143005_166_221.png",
    "167": "微信图片_20261126143005_167_221.png",
    "168": "微信图片_20261126143006_168_221.png",
    "169": "微信图片_20261126143007_169_221.png",
    "170": "微信图片_20261126143008_170_221.png",
    "171": "微信图片_20261126143008_171_221.png",
    "172": "微信图片_20261126143009_172_221.png",
    "173": "微信图片_20261126143010_173_221.png",
}


def _load_shot(key: str):
    path = ASSETS_DIR / SHOTS[key]
    if not path.is_file():
        pytest.skip(f"Real screenshot fixture missing: {path}")
    img = imread_unicode(path, cv2.IMREAD_COLOR)
    assert img is not None
    return img


@pytest.fixture(scope="module")
def repo() -> GameDataRepository:
    return GameDataRepository()


@pytest.fixture(scope="module")
def fast_pipeline(repo: GameDataRepository) -> VisionPipeline:
    return VisionPipeline(repo, enable_ocr=False, smooth_window=1)


@pytest.fixture(scope="module")
def ocr_pipeline(repo: GameDataRepository) -> VisionPipeline:
    return VisionPipeline(repo, enable_ocr=True, smooth_window=1)


def test_phase_and_tavern_tier_across_all_14_screenshots(fast_pipeline: VisionPipeline) -> None:
    if not ASSETS_DIR.is_dir() or not list(ASSETS_DIR.glob("*.png")):
        pytest.skip("docs/assets/ screenshots not present")

    expected_phases = {
        "160": GamePhase.HERO_SELECT,
        "161": GamePhase.TAVERN_PREP,
        "162": GamePhase.COMBAT,
        "163": GamePhase.COMBAT,
        **{str(k): GamePhase.TAVERN_PREP for k in range(164, 174)},
    }
    expected_tiers = {
        "161": 1,
        **{str(k): 5 for k in range(164, 172)},
        "172": 6,
        "173": 6,
    }

    latencies = []
    for key, exp_phase in expected_phases.items():
        img = _load_shot(key)
        res = fast_pipeline.process_frame(img)
        latencies.append(res.latency_ms)
        assert res.phase == exp_phase, f"Shot {key} phase mismatch: {res.phase}"
        if key in expected_tiers:
            assert res.hud.tavern_tier == expected_tiers[key], (
                f"Shot {key} tier mismatch: {res.hud.tavern_tier}"
            )

    avg_ms = sum(latencies) / len(latencies)
    max_avg_ms = 180.0 if os.environ.get("CI") else 60.0
    assert avg_ms < max_avg_ms, f"Fast-path average latency too high: {avg_ms:.2f}ms"


def test_dynamic_badge_detection_shop_and_board(fast_pipeline: VisionPipeline) -> None:
    if not ASSETS_DIR.is_dir() or not list(ASSETS_DIR.glob("*.png")):
        pytest.skip("docs/assets/ screenshots not present")

    # 161: 3 shop badges (Zerg T1, Neutral T1, Protoss T1)
    r161 = fast_pipeline.process_frame(_load_shot("161"))
    assert [(b.race, b.tier, b.is_golden) for b in r161.shop_badges] == [
        (Race.ZERG, 1, False),
        (Race.NEUTRAL, 1, False),
        (Race.PROTOSS, 1, False),
    ]

    # 164 (panned camera): 4 shop badges
    r164 = fast_pipeline.process_frame(_load_shot("164"))
    assert [(b.race, b.tier, b.is_golden) for b in r164.shop_badges] == [
        (Race.PROTOSS, 1, False),
        (Race.PROTOSS, 1, False),
        (Race.TERRAN, 1, False),
        (Race.PROTOSS, 3, False),
    ]

    # 165 (panned camera): 4 shop badges
    r165 = fast_pipeline.process_frame(_load_shot("165"))
    assert [(b.race, b.tier, b.is_golden) for b in r165.shop_badges] == [
        (Race.PROTOSS, 1, False),
        (Race.TERRAN, 1, False),
        (Race.PROTOSS, 3, False),
        (Race.PROTOSS, 4, False),
    ]

    # 172: shop + board badges including Protoss T6 on board
    r172 = fast_pipeline.process_frame(_load_shot("172"))
    assert len(r172.shop_badges) == 4
    assert any(b.race == Race.PROTOSS and b.tier == 6 for b in r172.board_badges)

    # 173: 4 blue shop badges + golden board badges (Protoss T5, Neutral T6, Protoss T6)
    r173 = fast_pipeline.process_frame(_load_shot("173"))
    assert [(b.race, b.tier, b.is_golden) for b in r173.shop_badges] == [
        (Race.TERRAN, 3, False),
        (Race.ZERG, 6, False),
        (Race.TERRAN, 5, False),
        (Race.TERRAN, 2, False),
    ]
    golden_board = [(b.race, b.tier) for b in r173.board_badges if b.is_golden]
    assert (Race.PROTOSS, 5) in golden_board
    assert (Race.NEUTRAL, 6) in golden_board
    assert (Race.PROTOSS, 6) in golden_board


def test_panels_ocr_and_hud_readouts(ocr_pipeline: VisionPipeline) -> None:
    if not ASSETS_DIR.is_dir() or not list(ASSETS_DIR.glob("*.png")):
        pytest.skip("docs/assets/ screenshots not present")

    assert ocr_pipeline.ocr.available is True

    # 160: Hero selection -> 飓风
    r160 = ocr_pipeline.process_frame(_load_shot("160"))
    assert r160.hud.hero_name and "飓风" in r160.hud.hero_name
    assert r160.snapshot.hero_id == "hero_cyclone"

    # 161: Minerals 3/3, Gas 0/6
    r161 = ocr_pipeline.process_frame(_load_shot("161"))
    assert r161.hud.minerals == 3
    assert r161.hud.gas == 0

    # 164: Minerals 9/3, Gas 6/6
    r164 = ocr_pipeline.process_frame(_load_shot("164"))
    assert r164.hud.minerals == 9
    assert r164.hud.gas == 6

    # 166: Deploy banner -> 艾尔之刃
    r166 = ocr_pipeline.process_frame(_load_shot("166"))
    assert r166.hud.deploy_card_name == "艾尔之刃"
    assert any(c.card_id == "tavern_protoss_blade_of_aiur_t1" for c in r166.snapshot.self_hand)

    # 167: Shop detail popup -> 发电站
    r167 = ocr_pipeline.process_frame(_load_shot("167"))
    assert len(r167.panels) == 1
    assert r167.panels[0].kind == PanelKind.SHOP_DETAIL
    assert r167.panels[0].card_id == "tavern_protoss_power_plant_t1"

    # 168: Triple modal -> 4 panels recognizing 沃菲尔德, 利维坦, 游骑兵
    r168 = ocr_pipeline.process_frame(_load_shot("168"))
    assert len(r168.panels) == 4
    assert r168.panels[0].kind == PanelKind.TRIPLE_MODAL
    ids_168 = {p.card_id for p in r168.panels}
    assert {
        "tavern_terran_warfield_t6",
        "tavern_zerg_leviathan_t6",
        "tavern_terran_raiders_t6",
    }.issubset(ids_168)

    # 169: Mutation modal -> 3 panels recognizing 死亡之握, 净化一切, 阿塔尼斯
    r169 = ocr_pipeline.process_frame(_load_shot("169"))
    assert len(r169.panels) == 3
    assert r169.panels[0].kind == PanelKind.MUTATION_MODAL
    assert {p.card_id for p in r169.panels} == {
        "tavern_neutral_death_grip_t6",
        "tavern_protoss_purify_all_t6",
        "tavern_protoss_artanis_t6",
    }

    # 170: Upgrade modal -> 4 panels
    r170 = ocr_pipeline.process_frame(_load_shot("170"))
    assert len(r170.panels) == 4
    assert r170.panels[0].kind == PanelKind.UPGRADE_MODAL

    # 171: Alliance modal -> 4 panels
    r171 = ocr_pipeline.process_frame(_load_shot("171"))
    assert len(r171.panels) == 4
    assert r171.panels[0].kind == PanelKind.ALLIANCE_MODAL

    # 172: Minerals 4/4, Gas 6/6
    r172 = ocr_pipeline.process_frame(_load_shot("172"))
    assert r172.hud.minerals == 4
    assert r172.hud.gas == 6

    # 173: Golden board popup -> 黄金舰队 + Minerals 1/4, Gas 6/6
    r173 = ocr_pipeline.process_frame(_load_shot("173"))
    assert r173.hud.minerals == 1
    assert r173.hud.gas == 6
    assert len(r173.panels) == 1
    assert r173.panels[0].kind == PanelKind.BOARD_DETAIL
    assert r173.panels[0].is_golden is True
    assert r173.panels[0].card_id == "tavern_protoss_golden_armada_t5"


def test_temporal_smoother_suppresses_single_frame_flicker() -> None:
    smoother = TemporalSmoother(window_size=2)
    prep_a = BoardSnapshot(
        phase=GamePhase.TAVERN_PREP,
        tavern_tier=3,
        shop_cards=[DetectedCard(card_id="terran_marine_t4", slot_index=0)],
    )
    prep_b = BoardSnapshot(
        phase=GamePhase.TAVERN_PREP,
        tavern_tier=3,
        shop_cards=[DetectedCard(card_id="terran_marine_t4", slot_index=0)],
    )
    flicker = BoardSnapshot(
        phase=GamePhase.COMBAT,
        tavern_tier=1,
        shop_cards=[],
    )

    smoother.push(prep_a)
    committed = smoother.push(prep_b)
    assert committed.phase == GamePhase.TAVERN_PREP
    assert committed.tavern_tier == 3
    assert len(committed.shop_cards) == 1

    # Single transient glitch frame should NOT overwrite committed state.
    after_flicker = smoother.push(flicker)
    assert after_flicker.phase == GamePhase.TAVERN_PREP
    assert after_flicker.tavern_tier == 3
    assert len(after_flicker.shop_cards) == 1

    # Two consecutive combat frames commit the transition.
    after_second = smoother.push(flicker)
    assert after_second.phase == GamePhase.COMBAT
    assert after_second.tavern_tier == 1
