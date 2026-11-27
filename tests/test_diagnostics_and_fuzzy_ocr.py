"""Tests for Milestone 2 (diagnostic exporter) and Milestone 3 (fuzzy OCR, multi-aspect panels, round smoothing)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from src.app import _enrich_overlay_state
from src.core.config import GameDataRepository
from src.core.models import BoardSnapshot, GamePhase, Race
from src.core.platform import ScreenCapturerBase, WindowGeometry, imread_unicode
from src.detector.win_tracker import MockWindowTracker
from src.engine.choice_advisor import ChoiceAdvisor
from src.engine.coordinator import GameAdvisorEngine
from src.overlay.launcher_window import AssistantRuntime, LauncherWindow
from src.overlay.widgets import TacticalSidebar
from src.vision.diagnostics import export_diagnostic_bundle
from src.vision.panel_detector import PanelDetector
from src.vision.pipeline import VisionPipeline
from src.vision.smoother import TemporalSmoother

ASSETS_DIR = Path(__file__).resolve().parents[1] / "docs" / "assets"


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_export_diagnostic_bundle_writes_raw_annotated_and_json(tmp_path: Path) -> None:
    repo = GameDataRepository()
    pipe = VisionPipeline(repo, enable_ocr=True, smooth_window=1)
    eng = GameAdvisorEngine(repo)
    adv = ChoiceAdvisor(repo)

    p169 = ASSETS_DIR / "微信图片_20261126143007_169_221.png"
    if p169.is_file():
        frame = imread_unicode(p169, cv2.IMREAD_COLOR)
        assert frame is not None
    else:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    vis = pipe.process_frame(frame)
    st = _enrich_overlay_state(eng.evaluate(vis.snapshot), vis, adv, frame.shape[:2])

    bundle = export_diagnostic_bundle(
        frame=frame,
        vision_result=vis,
        state=st,
        repo=repo,
        output_dir=tmp_path,
        prefix="test_shot",
    )
    assert bundle["raw"].is_file()
    assert bundle["annotated"].is_file()
    assert bundle["report"].is_file()

    ann_img = imread_unicode(bundle["annotated"], cv2.IMREAD_COLOR)
    assert ann_img is not None and ann_img.shape == frame.shape
    assert np.any(ann_img != frame)

    report = json.loads(bundle["report"].read_text(encoding="utf-8"))
    assert report["resolution"]["width"] == frame.shape[1]
    assert report["phase"] == vis.phase.value
    assert isinstance(report["panels"], list)


def test_fuzzy_ocr_corrects_compressed_screenshot_typos() -> None:
    repo = GameDataRepository()

    c1 = repo.find_card_by_name("孵化蟑娜家")
    assert c1 is not None and c1.id == "tavern_zerg_hatch_roach_t2"

    c2 = repo.find_card_by_name("挖宝奇兵#")
    assert c2 is not None and c2.id == "tavern_terran_treasure_raider_t2"

    c3 = repo.find_card_by_name("阿塔尼期")
    assert c3 is not None and c3.id == "tavern_protoss_artanis_t6"

    c4 = repo.find_card_by_name("折妖部署")
    assert c4 is not None and c4.id == "tavern_protoss_warp_deploy_t3"

    u1 = repo.find_upgrade_by_name("力大专飞")
    assert u1 is not None and u1.id == "upg_brute_force_flight"

    u2 = repo.find_upgrade_by_name("重构之売")
    assert u2 is not None and u2.id == "upg_reconstruct_shell"

    a1 = repo.find_alliance_by_name("1房信者，")
    assert a1 is not None and a1.id == "alliance_ancient_lore"

    # Upgrades/alliances must NOT falsely match any card in cards_cn.json
    assert repo.find_card_by_name("力大砖飞") is None
    assert repo.find_card_by_name("重构之壳") is None
    assert repo.find_card_by_name("虚空水晶") is None
    assert repo.find_card_by_name("护盾充能") is None


def test_panel_detector_survives_16_10_and_21_9_aspect_ratios() -> None:
    p169 = ASSETS_DIR / "微信图片_20261126143007_169_221.png"
    if not p169.is_file():
        pytest.skip("169 screenshot missing")
    frame = imread_unicode(p169, cv2.IMREAD_COLOR)
    assert frame is not None

    pd = PanelDetector(ocr=None)

    # Simulate 21:9 ultrawide (3440x1440) by adding 440px black side pillars
    ultrawide = cv2.copyMakeBorder(frame, 0, 0, 440, 440, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    panels_21_9 = pd.detect(ultrawide, enable_ocr=False)
    assert len(panels_21_9) == 3

    # Simulate 16:10 (2304x1440) by trimming 128px from left & right edges
    crop_16_10 = frame[:, 128:-128]
    panels_16_10 = pd.detect(crop_16_10, enable_ocr=False)
    assert len(panels_16_10) == 3


def test_temporal_smoother_stabilizes_round_num_glitch() -> None:
    smoother = TemporalSmoother(window_size=2)
    r5 = BoardSnapshot(phase=GamePhase.TAVERN_PREP, tavern_tier=4, round_num=5)
    glitch_r1 = BoardSnapshot(phase=GamePhase.TAVERN_PREP, tavern_tier=4, round_num=1)

    smoother.push(r5)
    committed = smoother.push(r5)
    assert committed.round_num == 5

    # Single-frame OCR glitch on round number should NOT reset round_num to 1
    after_glitch = smoother.push(glitch_r1)
    assert after_glitch.round_num == 5


class _FixedCapturer(ScreenCapturerBase):
    def __init__(self, frame: np.ndarray) -> None:
        self._frame = frame

    def capture_client_area(self, geom: WindowGeometry):
        return self._frame


def test_launcher_diag_button_and_sidebar_signal(qapp: QApplication, tmp_path: Path) -> None:
    p169 = ASSETS_DIR / "微信图片_20261126143007_169_221.png"
    frame = (
        imread_unicode(p169, cv2.IMREAD_COLOR)
        if p169.is_file()
        else np.zeros((720, 1280, 3), dtype=np.uint8)
    )
    assert frame is not None

    runtime = AssistantRuntime(
        tracker=MockWindowTracker(running=True, focused=True, width=frame.shape[1], height=frame.shape[0]),
        capturer=_FixedCapturer(frame),
        enable_hotkeys=False,
    )
    win = LauncherWindow(runtime=runtime)
    win.show()
    qapp.processEvents()

    assert "导出当前识别诊断图" in win.diag_btn.text()
    exported = runtime.export_diagnostic_snapshot(output_dir=tmp_path)
    assert exported is not None and exported.is_file()
    assert "诊断图已导出" in win.log_box.toPlainText()

    # Check sidebar diagnostic button signal
    hits = []
    sb = TacticalSidebar()
    sb.diagnosticExportRequested.connect(lambda: hits.append(True))
    sb.diag_export_btn.click()
    qapp.processEvents()
    assert hits == [True]
    sb.close()

    win._force_quit = True
    win.close()
