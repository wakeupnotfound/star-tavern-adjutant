"""Tests for ChoiceAdvisor direct on-screen annotations and WYSIWYG overlay compositing."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict

import cv2
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from src.app import _enrich_overlay_state
from src.core.config import GameDataRepository
from src.core.models import (
    AnnotationKind,
    BoardSnapshot,
    DetectedCard,
    GamePhase,
    HighlightLevel,
    PixelRect,
    Race,
)
from src.core.platform import imread_unicode
from src.engine.choice_advisor import ChoiceAdvisor
from src.engine.coordinator import GameAdvisorEngine
from src.overlay.hud_window import OverlayWindow
from src.vision.models import DetectedPanel, HudReadout, PanelKind, VisionFrameResult
from src.vision.pipeline import VisionPipeline

ASSETS_DIR = Path(__file__).resolve().parents[1] / "docs" / "assets"

SHOTS: Dict[str, str] = {
    "160": "微信图片_20261126143001_160_221.png",
    "161": "微信图片_20261126143002_161_221.png",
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


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


@pytest.fixture(scope="module")
def repo() -> GameDataRepository:
    return GameDataRepository()


@pytest.fixture(scope="module")
def pipeline(repo: GameDataRepository) -> VisionPipeline:
    return VisionPipeline(repo, enable_ocr=True, smooth_window=1)


def _eval_shot(key: str, repo: GameDataRepository, pipeline: VisionPipeline):
    path = ASSETS_DIR / SHOTS[key]
    if not path.is_file():
        pytest.skip(f"Screenshot missing: {path}")
    frame = imread_unicode(path, cv2.IMREAD_COLOR)
    assert frame is not None
    vis = pipeline.process_frame(frame)
    engine = GameAdvisorEngine(repo)
    advisor = ChoiceAdvisor(repo)
    state = _enrich_overlay_state(engine.evaluate(vis.snapshot), vis, advisor, frame.shape[:2])
    return frame, vis, state


def test_direct_annotations_across_all_real_decision_scenes(
    repo: GameDataRepository,
    pipeline: VisionPipeline,
) -> None:
    if not ASSETS_DIR.is_dir() or not list(ASSETS_DIR.glob("*.png")):
        pytest.skip("docs/assets/ screenshots not present")

    # 160: HERO_SELECT -> HERO_PICK on slot 0 (飓风)
    _, vis160, st160 = _eval_shot("160", repo, pipeline)
    assert vis160.active_hero_slot_index == 0
    assert len(st160.annotations) == 1
    assert st160.annotations[0].kind == AnnotationKind.HERO_PICK
    assert st160.annotations[0].level == HighlightLevel.GOLD
    assert "T1" in st160.annotations[0].title_badge

    # 161: T1 shop -> starter SHOP_BADGE hint
    _, _, st161 = _eval_shot("161", repo, pipeline)
    assert any(a.kind == AnnotationKind.SHOP_BADGE for a in st161.annotations)

    # 164 & 165: Panned T5 shop -> Protoss SHOP_BADGE recommendations
    _, _, st164 = _eval_shot("164", repo, pipeline)
    _, _, st165 = _eval_shot("165", repo, pipeline)
    assert any(a.kind == AnnotationKind.SHOP_BADGE for a in st164.annotations)
    assert any(a.kind == AnnotationKind.SHOP_BADGE for a in st165.annotations)

    # 166: Deploy banner -> DEPLOY_SLOT pointing to empty slot 3 right next to Protoss board
    _, vis166, st166 = _eval_shot("166", repo, pipeline)
    deploy_anns = [a for a in st166.annotations if a.kind == AnnotationKind.DEPLOY_SLOT]
    assert len(deploy_anns) == 1
    assert deploy_anns[0].level == HighlightLevel.GOLD
    assert len(vis166.deploy_slot_rects) >= 3
    assert deploy_anns[0].rect == vis166.deploy_slot_rects[2]

    # 167: SHOP_DETAIL (发电站) -> Protoss comp #1 & SHOP_CARD highlight hugging 386x494 popup
    _, _, st167 = _eval_shot("167", repo, pipeline)
    assert st167.top_comps[0].race == Race.PROTOSS
    shop_card_anns = [a for a in st167.annotations if a.kind == AnnotationKind.SHOP_CARD]
    assert len(shop_card_anns) == 1
    assert shop_card_anns[0].level in {HighlightLevel.GOLD, HighlightLevel.GREEN}

    # 168: TRIPLE_MODAL on Protoss board -> 力大砖飞 Rank 1 GOLD
    _, vis168, st168 = _eval_shot("168", repo, pipeline)
    modal168 = [a for a in st168.annotations if a.kind == AnnotationKind.MODAL_CHOICE]
    assert len(modal168) >= 1
    assert modal168[0].level == HighlightLevel.GOLD
    assert modal168[0].rect == vis168.panels[3].rect

    # 169: MUTATION_MODAL on Protoss board -> 阿塔尼斯 Rank 1 GOLD, 净化一切 Rank 2 GREEN
    _, vis169, st169 = _eval_shot("169", repo, pipeline)
    modal169 = [a for a in st169.annotations if a.kind == AnnotationKind.MODAL_CHOICE]
    assert len(modal169) == 2
    assert modal169[0].level == HighlightLevel.GOLD
    assert modal169[0].rect == vis169.panels[2].rect
    assert modal169[1].level == HighlightLevel.GREEN
    assert modal169[1].rect == vis169.panels[1].rect

    # 170: UPGRADE_MODAL -> Rank 1 GOLD on 护盾充能 + warning on 虚空水晶
    _, vis170, st170 = _eval_shot("170", repo, pipeline)
    upg170 = [a for a in st170.annotations if a.kind == AnnotationKind.UPGRADE_CHOICE]
    assert any(a.level == HighlightLevel.GOLD and a.rect == vis170.panels[3].rect for a in upg170)
    assert any(a.is_warning and a.rect == vis170.panels[2].rect for a in upg170)

    # 171: ALLIANCE_MODAL -> ALLIANCE_ACTION GOLD on 加入联盟 button
    _, _, st171 = _eval_shot("171", repo, pipeline)
    ally171 = [a for a in st171.annotations if a.kind == AnnotationKind.ALLIANCE_ACTION]
    assert any(a.level == HighlightLevel.GOLD and "加入联盟" in a.title_badge for a in ally171)

    # 172: No Protoss in shop -> ACTION_HINT on refresh button
    _, _, st172 = _eval_shot("172", repo, pipeline)
    assert any(a.kind == AnnotationKind.ACTION_HINT and "刷新" in a.title_badge for a in st172.annotations)

    # 173: BOARD_DETAIL (黄金舰队) -> highlight on popup
    _, _, st173 = _eval_shot("173", repo, pipeline)
    assert any(a.kind == AnnotationKind.SHOP_CARD for a in st173.annotations)


def test_triple_modal_prefers_terran_on_terran_board(repo: GameDataRepository) -> None:
    advisor = ChoiceAdvisor(repo)
    engine = GameAdvisorEngine(repo)
    snap = BoardSnapshot(
        phase=GamePhase.TAVERN_PREP,
        tavern_tier=5,
        hero_id="hero_raynor",
        board_race_counts={Race.TERRAN: 5},
    )
    vis = VisionFrameResult(
        phase=GamePhase.TAVERN_PREP,
        hud=HudReadout(tavern_tier=5),
        panels=[
            DetectedPanel(
                kind=PanelKind.TRIPLE_MODAL,
                rect=PixelRect(x=475, y=484, width=386, height=494),
                raw_title="沃菲尔德",
                card_id="tavern_terran_warfield_t6",
                card_name="沃菲尔德",
            ),
            DetectedPanel(
                kind=PanelKind.TRIPLE_MODAL,
                rect=PixelRect(x=883, y=484, width=386, height=494),
                raw_title="利维坦",
                card_id="tavern_zerg_leviathan_t6",
                card_name="利维坦",
            ),
            DetectedPanel(
                kind=PanelKind.TRIPLE_MODAL,
                rect=PixelRect(x=1291, y=484, width=386, height=494),
                raw_title="力大砖飞",
                raw_desc="地面单位变为空中单位",
            ),
        ],
        snapshot=snap,
    )
    st = engine.evaluate(snap)
    anns = advisor.build_annotations(vis, st)
    assert anns[0].level == HighlightLevel.GOLD
    assert anns[0].rect.x == 475  # 沃菲尔德 on Terran board!


def test_render_on_frame_composites_visible_overlay_pixels(
    qapp: QApplication,
    repo: GameDataRepository,
    pipeline: VisionPipeline,
) -> None:
    if not (ASSETS_DIR / SHOTS["169"]).is_file():
        pytest.skip("169 screenshot not present")

    frame, vis, state = _eval_shot("169", repo, pipeline)
    composited = OverlayWindow.render_on_frame(frame, state, vision_result=vis, show_sidebar=True)
    assert composited.shape == frame.shape
    diff = np.abs(composited.astype(np.int16) - frame.astype(np.int16)).mean(axis=2)
    # Verify glow boxes + pills on modal cards and sidebar on right actually rendered pixels
    assert float(np.mean(diff > 15)) > 0.02
    assert float(diff[470:500, 1291:1677].max()) > 30.0  # 阿塔尼斯 GOLD border area
