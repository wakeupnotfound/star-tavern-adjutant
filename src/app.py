"""Application entry point for StarTavern Adjutant (export-debug, replay, and live)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from src.capture.frame_diff import FrameChangeDetector
from src.capture.replay_capturer import ReplayImageCapturer
from src.capture.win_capturer import WindowsScreenCapturer
from src.core.config import GameDataRepository
from src.core.models import GamePhase, HighlightLevel, OverlayState, Race
from src.core.platform import (
    WindowGeometry,
    configure_utf8_stdio,
    imread_unicode,
    imwrite_unicode,
)

configure_utf8_stdio()
from src.detector.sc2_client_api import SC2ClientStatus
from src.detector.win_tracker import MockWindowTracker, Win32WindowTracker
from src.engine.choice_advisor import ChoiceAdvisor
from src.engine.coordinator import GameAdvisorEngine
from src.engine.lineup_tracker import MatchLineupTracker
from src.engine.opponent_tracker import OpponentIntelTracker
from src.vision.models import VisionFrameResult
from src.vision.pipeline import VisionPipeline


def _enrich_overlay_state(
    state: OverlayState,
    vision_result: VisionFrameResult,
    choice_advisor: Optional[ChoiceAdvisor] = None,
    frame_shape: Optional[tuple[int, int]] = None,
    lineup_summary: str = "",
    opponent_tracker: Optional[OpponentIntelTracker] = None,
    sc2_status: Optional[SC2ClientStatus] = None,
    preferred_race: Optional[Race] = None,
    unknown_cards_count: int = 0,
) -> OverlayState:
    highlight_rects = VisionPipeline.build_highlight_rects(vision_result)
    badges_summary: List[str] = []
    for badge in vision_result.shop_badges:
        tag = f"店{badge.slot_index + 1}:{badge.race.value[0]}·T{badge.tier}"
        if badge.is_golden:
            tag += "★"
        if badge.card_name:
            tag += f"({badge.card_name})"
        badges_summary.append(tag)
    for badge in vision_result.board_badges:
        tag = f"场{badge.slot_index + 1}:{badge.race.value[0]}·T{badge.tier}"
        if badge.is_golden:
            tag += "★"
        if badge.card_name:
            tag += f"({badge.card_name})"
        badges_summary.append(tag)

    active_title: Optional[str] = None
    active_modal: Optional[str] = None
    if vision_result.panels:
        titles = [p.card_name or p.raw_title for p in vision_result.panels if (p.card_name or p.raw_title)]
        active_title = " / ".join(titles) if titles else None
        active_modal = vision_result.panels[0].kind.value

    enriched = state.model_copy(
        update={
            "highlight_rects": highlight_rects,
            "detected_badges_summary": badges_summary,
            "current_lineup_summary": lineup_summary or state.current_lineup_summary,
            "preferred_race": preferred_race,
            "unknown_cards_count": unknown_cards_count,
            "upgrade_cost": vision_result.hud.upgrade_cost,
            "sc2_api_connected": bool(sc2_status.reachable) if sc2_status else (
                opponent_tracker.api_connected if opponent_tracker else state.sc2_api_connected
            ),
            "alive_players_count": (
                opponent_tracker.alive_players_count() if opponent_tracker else state.alive_players_count
            ),
            "scouting_opponent_id": (
                opponent_tracker.scouting_opponent_id if opponent_tracker else state.scouting_opponent_id
            ),
            "combat_matchup_summary": (
                opponent_tracker.last_combat_matchup if opponent_tracker else state.combat_matchup_summary
            ),
            "opponent_summaries": (
                opponent_tracker.build_summaries() if opponent_tracker else state.opponent_summaries
            ),
            "active_panel_title": active_title,
            "active_modal_kind": active_modal,
            "parse_latency_ms": vision_result.latency_ms,
            "minerals": vision_result.hud.minerals,
            "minerals_max": vision_result.hud.minerals_max,
            "gas": vision_result.hud.gas,
            "gas_max": vision_result.hud.gas_max,
            "round_num": vision_result.hud.round_num,
            "combat_power": vision_result.hud.combat_power,
        }
    )
    if choice_advisor is not None:
        should_upg, upg_msg, _ = choice_advisor.advise_tavern_upgrade(vision_result, enriched)
        annotations = choice_advisor.build_annotations(
            vision_result,
            enriched,
            frame_shape=frame_shape,
        )
        buy_recs = choice_advisor.build_buy_recommendations(vision_result, enriched)
        enriched = enriched.model_copy(
            update={
                "should_upgrade_now": should_upg,
                "upgrade_advice": upg_msg,
                "upgrade_cost": choice_advisor.resolve_upgrade_cost(vision_result),
                "annotations": annotations,
                "recommended_buy_items": buy_recs,
            }
        )
    return enriched


def _render_debug_image(
    frame: np.ndarray,
    vision_result: VisionFrameResult,
    state: OverlayState,
) -> np.ndarray:
    canvas = frame.copy()

    # Draw HUD banner at top-left
    hud = vision_result.hud
    banner = (
        f"Phase:{vision_result.phase.value} | T{hud.tavern_tier} | R{hud.round_num} | "
        f"M:{hud.minerals}/{hud.minerals_max} G:{hud.gas}/{hud.gas_max} | "
        f"Pwr:{hud.combat_power} | {vision_result.latency_ms:.1f}ms"
    )
    if hud.hero_name:
        banner += f" | Hero:{hud.hero_name}"
    if hud.deploy_card_name:
        banner += f" | Deploy:{hud.deploy_card_name}"

    cv2.rectangle(canvas, (12, 12), (min(canvas.shape[1] - 12, 1500), 54), (11, 18, 32), -1)
    cv2.putText(canvas, banner, (22, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (56, 189, 248), 2)

    # Draw shop & board badges
    for badge in (*vision_result.shop_badges, *vision_result.board_badges):
        color = (66, 197, 245) if badge.is_golden else (248, 189, 56)
        br = badge.badge_rect
        cv2.rectangle(canvas, (br.x, br.y), (br.x + br.width, br.y + br.height), color, 3)
        tag = f"{badge.row[0].upper()}{badge.slot_index}:{badge.race.value[0]}-T{badge.tier}"
        if badge.is_golden:
            tag += "*"
        cv2.putText(
            canvas,
            tag,
            (br.x, max(24, br.y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
        )

    # Draw detected 2D panels
    for idx, panel in enumerate(vision_result.panels):
        pr = panel.rect
        pcol = (0, 215, 255) if panel.is_golden else (80, 230, 120)
        cv2.rectangle(canvas, (pr.x, pr.y), (pr.x + pr.width, pr.y + pr.height), pcol, 3)
        label = f"{panel.kind.value}#{idx}"
        if panel.card_id:
            label += f" [{panel.card_id}]"
        cv2.putText(canvas, label, (pr.x + 8, max(28, pr.y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, pcol, 2)

    # Draw engine shop highlights
    hl_colors = {
        HighlightLevel.GOLD: (66, 197, 245),
        HighlightLevel.GREEN: (113, 204, 46),
        HighlightLevel.BLUE: (248, 189, 56),
    }
    for hl in state.shop_highlights:
        if hl.level == HighlightLevel.NONE:
            continue
        rect = state.highlight_rects.get(hl.slot_index)
        if rect is None:
            continue
        col = hl_colors.get(hl.level, (255, 255, 255))
        cv2.rectangle(canvas, (rect.x, rect.y), (rect.x + rect.width, rect.y + rect.height), col, 4)

    for ann in state.annotations:
        col = (133, 113, 251) if ann.is_warning else hl_colors.get(ann.level, (248, 189, 56))
        r = ann.rect
        cv2.rectangle(canvas, (r.x, r.y), (r.x + r.width, r.y + r.height), col, 4)

    return canvas


def run_export_debug(input_dir: Path, output_dir: Path, enable_ocr: bool = True) -> int:
    repo = GameDataRepository()
    pipeline = VisionPipeline(repo, enable_ocr=enable_ocr, smooth_window=1)
    lineup_tracker = MatchLineupTracker(repo)
    engine = GameAdvisorEngine(repo)
    choice_advisor = ChoiceAdvisor(repo)

    image_paths = sorted(input_dir.glob("*.png"))
    if not image_paths:
        print(f"[WARN] No PNG images found in {input_dir}")
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    latencies: List[float] = []

    print(
        f"{'File':<36} | {'Phase':<12} | {'T':<2} | {'R':<2} | {'Min/Gas':<11} | "
        f"{'Shop/Board':<10} | {'Ann':<3} | {'Panels':<24} | {'ms':>7}"
    )
    print("-" * 132)

    for path in image_paths:
        frame = imread_unicode(path, cv2.IMREAD_COLOR)
        if frame is None:
            continue
        vis = lineup_tracker.update_and_enrich(pipeline.process_frame(frame))
        raw_state = engine.evaluate(vis.snapshot, top_k=6)
        state = _enrich_overlay_state(
            raw_state,
            vis,
            choice_advisor,
            frame.shape[:2],
            lineup_summary=lineup_tracker.format_summary(),
        )

        annotated = _render_debug_image(frame, vis, state)
        out_path = output_dir / f"debug_{path.name}"
        imwrite_unicode(out_path, annotated)

        latencies.append(vis.latency_ms)
        panel_desc = (
            f"{vis.panels[0].kind.value}({len(vis.panels)})"
            if vis.panels
            else "-"
        )
        res_txt = f"{vis.hud.minerals}/{vis.hud.minerals_max},{vis.hud.gas}/{vis.hud.gas_max}"
        sb_txt = f"{len(vis.shop_badges)}/{len(vis.board_badges)}"
        print(
            f"{path.name:<36} | {vis.phase.value:<12} | {vis.hud.tavern_tier:<2} | "
            f"{vis.hud.round_num:<2} | {res_txt:<11} | {sb_txt:<10} | "
            f"{len(state.annotations):<3} | {panel_desc:<24} | {vis.latency_ms:>7.1f}"
        )

    if latencies:
        print("-" * 132)
        print(
            f"[DONE] Processed {len(latencies)} frames -> {output_dir} | "
            f"avg={sum(latencies)/len(latencies):.2f}ms"
        )
    return 0


def run_export_overlay(input_dir: Path, output_dir: Path, enable_ocr: bool = True) -> int:
    from src.overlay.hud_window import OverlayWindow

    repo = GameDataRepository()
    pipeline = VisionPipeline(repo, enable_ocr=enable_ocr, smooth_window=1)
    lineup_tracker = MatchLineupTracker(repo)
    engine = GameAdvisorEngine(repo)
    choice_advisor = ChoiceAdvisor(repo)

    image_paths = sorted(input_dir.glob("*.png"))
    if not image_paths:
        print(f"[WARN] No PNG images found in {input_dir}")
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    for path in image_paths:
        frame = imread_unicode(path, cv2.IMREAD_COLOR)
        if frame is None:
            continue
        vis = lineup_tracker.update_and_enrich(pipeline.process_frame(frame))
        raw_state = engine.evaluate(vis.snapshot, top_k=6)
        state = _enrich_overlay_state(
            raw_state,
            vis,
            choice_advisor,
            frame.shape[:2],
            lineup_summary=lineup_tracker.format_summary(),
        )

        composited = OverlayWindow.render_on_frame(
            frame,
            state,
            vision_result=vis,
            show_sidebar=True,
            show_passive_badges=False,
        )
        out_path = output_dir / f"overlay_{path.name}"
        imwrite_unicode(out_path, composited)
        ann_summary = ", ".join(
            f"[{a.kind.value}:{a.title_badge}]" for a in state.annotations
        )
        print(f"{path.name:<36} | {vis.phase.value:<11} | anns={len(state.annotations)} | {ann_summary}")

    print(f"[DONE] Exported {len(image_paths)} WYSIWYG overlay previews -> {output_dir}")
    return 0


def create_replay_viewer_window(input_dir: Path):
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QImage, QPixmap
    from PySide6.QtWidgets import (
        QCheckBox,
        QHBoxLayout,
        QLabel,
        QMainWindow,
        QPushButton,
        QVBoxLayout,
        QWidget,
    )

    from src.overlay.hud_window import OverlayWindow

    image_paths = sorted(input_dir.glob("*.png"))
    if not image_paths:
        raise FileNotFoundError(f"No PNG images found in {input_dir}")

    repo = GameDataRepository()
    pipeline = VisionPipeline(repo, enable_ocr=True, smooth_window=1)
    lineup_tracker = MatchLineupTracker(repo)
    engine = GameAdvisorEngine(repo)
    choice_advisor = ChoiceAdvisor(repo)
    _ = ReplayImageCapturer(image_paths, loop=True), MockWindowTracker(width=1280, height=720)

    win = QMainWindow()
    win.setWindowTitle("StarTavern Adjutant — 离线截图回放调试")
    win.resize(1320, 800)
    win.setStyleSheet(
        """
        QMainWindow, QWidget {
            background-color: #09090B;
            color: #FAFAFA;
        }
        QPushButton {
            background-color: #18181B;
            color: #E4E4E7;
            border: 1px solid rgba(255, 255, 255, 28);
            border-radius: 7px;
            padding: 5px 12px;
            font-size: 12px;
            font-weight: bold;
        }
        QPushButton:hover {
            background-color: #27272A;
            border-color: rgba(56, 189, 248, 120);
        }
        QCheckBox {
            color: #A1A1AA;
            font-size: 12px;
        }
        QLabel {
            color: #D4D4D8;
        }
        """
    )

    central = QWidget()
    layout = QVBoxLayout(central)
    controls = QHBoxLayout()

    idx_holder = {"index": 0}
    bg_label = QLabel()
    bg_label.setAlignment(Qt.AlignCenter)
    bg_label.setMinimumSize(1280, 720)

    overlay = OverlayWindow(bg_label)
    overlay.setWindowFlags(Qt.Widget)
    overlay.setAttribute(Qt.WA_TranslucentBackground, True)

    info_lbl = QLabel("")
    debug_chk = QCheckBox("显示调试徽记")
    debug_chk.setChecked(False)

    def _on_lock(comp_id: str) -> None:
        engine.lock_comp(None if engine.locked_comp_id == comp_id else comp_id)
        _show_frame(idx_holder["index"])

    def _on_pool(card_id: str, delta: int) -> None:
        engine.manual_adjust_pool(card_id, delta)
        _show_frame(idx_holder["index"])

    def _on_reset() -> None:
        lineup_tracker.reset()
        engine.reset_match()
        _show_frame(idx_holder["index"])

    overlay.compLockRequested.connect(_on_lock)
    overlay.poolAdjustRequested.connect(_on_pool)
    overlay.matchResetRequested.connect(_on_reset)

    def _show_frame(idx: int) -> None:
        idx = idx % len(image_paths)
        idx_holder["index"] = idx
        path = image_paths[idx]
        frame = imread_unicode(path, cv2.IMREAD_COLOR)
        if frame is None:
            return
        vis = lineup_tracker.update_and_enrich(pipeline.process_frame(frame))
        state = _enrich_overlay_state(
            engine.evaluate(vis.snapshot, top_k=6),
            vis,
            choice_advisor,
            frame.shape[:2],
            lineup_summary=lineup_tracker.format_summary(),
        )

        disp = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888)
        bg_label.setPixmap(QPixmap.fromImage(qimg))

        geom = WindowGeometry(left=0, top=0, width=frame.shape[1], height=frame.shape[0], dpi_scale=1.0)
        overlay._last_geom = geom
        overlay.setGeometry(0, 0, 1280, 720)
        overlay.update_state(state, vision_result=vis, show_passive_badges=debug_chk.isChecked())
        overlay.show()
        info_lbl.setText(
            f"[{idx + 1}/{len(image_paths)}] {path.name} | {vis.phase.value} | "
            f"图层推荐:{len(state.annotations)} | {vis.latency_ms:.1f}ms"
        )

    def _export_current_diag() -> None:
        from src.vision.diagnostics import export_diagnostic_bundle

        path = image_paths[idx_holder["index"]]
        frame = imread_unicode(path, cv2.IMREAD_COLOR)
        if frame is None:
            return
        vis = lineup_tracker.update_and_enrich(pipeline.process_frame(frame))
        state = _enrich_overlay_state(
            engine.evaluate(vis.snapshot, top_k=6),
            vis,
            choice_advisor,
            frame.shape[:2],
            lineup_summary=lineup_tracker.format_summary(),
        )
        bundle = export_diagnostic_bundle(frame, vis, state, repo)
        info_lbl.setText(f"已导出诊断图: {bundle['annotated']}")

    prev_btn = QPushButton("上一张")
    next_btn = QPushButton("下一张")
    inter_btn = QPushButton("切换交互/穿透模式")
    diag_btn = QPushButton("导出诊断图")
    prev_btn.clicked.connect(lambda: _show_frame(idx_holder["index"] - 1))
    next_btn.clicked.connect(lambda: _show_frame(idx_holder["index"] + 1))
    inter_btn.clicked.connect(lambda: overlay.toggle_interactive_mode())
    diag_btn.clicked.connect(_export_current_diag)
    debug_chk.toggled.connect(lambda _checked: _show_frame(idx_holder["index"]))

    controls.addWidget(prev_btn)
    controls.addWidget(next_btn)
    controls.addWidget(inter_btn)
    controls.addWidget(diag_btn)
    controls.addWidget(debug_chk)
    controls.addWidget(info_lbl, 1)
    layout.addLayout(controls)
    layout.addWidget(bg_label, 1)

    win.setCentralWidget(central)
    _show_frame(0)
    return win


def run_replay_gui(input_dir: Path) -> int:
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(sys.argv)
    try:
        win = create_replay_viewer_window(input_dir)
    except FileNotFoundError as exc:
        print(f"[ERR] {exc}")
        return 1
    win.show()
    return app.exec()


def run_launcher(input_dir: Optional[Path] = None) -> int:
    from PySide6.QtWidgets import QApplication

    from src.overlay.launcher_window import LauncherWindow

    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("StarTavern Adjutant")

    replay_windows = []

    def _open_replay(target_dir: Path) -> None:
        viewer = create_replay_viewer_window(target_dir)
        replay_windows.append(viewer)
        viewer.show()
        viewer.raise_()

    default_dir = input_dir if (input_dir and input_dir.is_dir()) else (Path(__file__).resolve().parents[1] / "docs" / "assets")
    launcher = LauncherWindow(
        replay_opener=_open_replay,
        default_assets_dir=default_dir,
    )
    launcher.show()
    return app.exec()


def run_live() -> int:
    from PySide6.QtWidgets import QApplication

    from src.overlay.launcher_window import AssistantRuntime

    app = QApplication.instance() or QApplication(sys.argv)
    runtime = AssistantRuntime()
    runtime.start()
    try:
        return app.exec()
    finally:
        runtime.shutdown()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="StarTavern Adjutant Runtime")
    parser.add_argument(
        "--mode",
        choices=["launcher", "live", "replay", "export-overlay", "export-debug"],
        default="launcher",
        help="Execution mode",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("docs/assets"),
        help="Input screenshot directory for replay / export-overlay / export-debug",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("debug_previews"),
        help="Output directory for export-debug / export-overlay",
    )
    parser.add_argument(
        "--no-ocr",
        action="store_true",
        help="Disable RapidOCR in export-debug / export-overlay mode",
    )
    args = parser.parse_args(argv)

    if args.mode == "launcher":
        return run_launcher(args.input)
    if args.mode == "export-debug":
        return run_export_debug(args.input, args.output, enable_ocr=not args.no_ocr)
    if args.mode == "export-overlay":
        return run_export_overlay(args.input, args.output, enable_ocr=not args.no_ocr)
    if args.mode == "replay":
        return run_replay_gui(args.input)
    return run_live()


if __name__ == "__main__":
    raise SystemExit(main())
