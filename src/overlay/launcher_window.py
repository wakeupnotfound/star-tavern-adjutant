"""Desktop Launcher GUI with prominent Start/Stop button, tray icon, and live runtime."""

from __future__ import annotations

import os
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtGui import QAction, QIcon, QPixmap
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from src.capture.frame_diff import FrameChangeDetector
from src.capture.win_capturer import WindowsScreenCapturer
from src.core.config import GameDataRepository
from src.core.models import GamePhase, OverlayState, Race
from src.core.platform import ScreenCapturerBase, WindowGeometry, WindowTrackerBase
from src.detector.sc2_client_api import SC2ClientStatus, SC2LocalApiClient
from src.detector.win_tracker import MockWindowTracker, Win32WindowTracker
from src.engine.choice_advisor import ChoiceAdvisor
from src.engine.coordinator import GameAdvisorEngine
from src.engine.lineup_tracker import MatchLineupTracker
from src.engine.opponent_tracker import OpponentIntelTracker
from src.overlay.hud_window import OverlayWindow
from src.overlay.theme import (
    SLIM_SCROLLBAR_QSS,
    BorderBeamFrame,
    KbdPill,
    ObsidianCanvas,
    mono_font,
)
from src.overlay.widgets import _ui_font
from src.overlay.win32_overlay import GlobalHotkeyManager
from src.vision.models import VisionFrameResult
from src.vision.pipeline import VisionPipeline
from src.vision.unknown_card_recorder import UnknownCardRecorder


def _resolve_icon_path() -> Optional[Path]:
    candidates = []
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.append(exe_dir / "installer" / "app_icon.png")
        candidates.append(exe_dir / "_internal" / "installer" / "app_icon.png")
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.append(Path(meipass) / "installer" / "app_icon.png")
    repo_root = Path(__file__).resolve().parents[2]
    candidates.append(repo_root / "installer" / "app_icon.png")
    for path in candidates:
        if path.is_file():
            return path
    return None


class _VisionWorker(QThread):
    """Background capture + vision + recommendation worker so GUI thread stays zero-lag."""

    frameProcessed = Signal(object, object, object)  # (WindowGeometry, Optional[OverlayState], Optional[VisionFrameResult])
    unknownCardsDiscovered = Signal(list)

    def __init__(
        self,
        tracker: WindowTrackerBase,
        capturer: ScreenCapturerBase,
        pipeline: VisionPipeline,
        lineup_tracker: MatchLineupTracker,
        opponent_tracker: OpponentIntelTracker,
        sc2_api: SC2LocalApiClient,
        engine: GameAdvisorEngine,
        choice_advisor: ChoiceAdvisor,
        state_lock: threading.Lock,
        unknown_recorder: Optional[UnknownCardRecorder] = None,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self.tracker = tracker
        self.capturer = capturer
        self.pipeline = pipeline
        self.lineup_tracker = lineup_tracker
        self.opponent_tracker = opponent_tracker
        self.sc2_api = sc2_api
        self.engine = engine
        self.choice_advisor = choice_advisor
        self._state_lock = state_lock
        self.unknown_recorder = unknown_recorder
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._rescan_event = threading.Event()
        self._last_frame: Optional[object] = None
        self._last_result: Optional[VisionFrameResult] = None
        self._last_enriched_vis: Optional[VisionFrameResult] = None
        self._last_enriched: Optional[OverlayState] = None
        self._last_shape: Optional[tuple[int, int]] = None
        self._last_api_status = SC2ClientStatus()

    def wake(self) -> None:
        self._wake_event.set()

    def request_rescan(self) -> None:
        self._rescan_event.set()
        self._wake_event.set()

    def stop_worker(self) -> None:
        self._stop_event.set()
        self._wake_event.set()

    def _assemble_locked(
        self,
        raw_vis: VisionFrameResult,
        frame_shape: Optional[tuple[int, int]],
        api_status: SC2ClientStatus,
    ) -> tuple[VisionFrameResult, OverlayState]:
        from src.app import _enrich_overlay_state

        if raw_vis.phase == GamePhase.COMBAT:
            self.opponent_tracker.record_combat_readout(raw_vis.hud)

        if self.opponent_tracker.scouting_opponent_id:
            self.opponent_tracker.record_scout_frame(raw_vis)
            vis = self.lineup_tracker.build_preserved_snapshot(raw_vis)
        else:
            vis = self.lineup_tracker.update_and_enrich(raw_vis)

        opp_snaps = self.opponent_tracker.build_opponent_snapshots()
        if opp_snaps:
            vis = vis.model_copy(
                update={"snapshot": vis.snapshot.model_copy(update={"opponents": opp_snaps})}
            )

        if self.unknown_recorder is not None:
            newly_found = self.unknown_recorder.record_from_vision_result(
                raw_vis,
                self.engine.repo,
            )
            if newly_found:
                self.unknownCardsDiscovered.emit(newly_found)
            unknown_count = self.unknown_recorder.pending_count()
        else:
            unknown_count = 0

        raw_state = self.engine.evaluate(
            vis.snapshot,
            top_k=6,
            preferred_race=self.lineup_tracker.preferred_race,
        )
        enriched = _enrich_overlay_state(
            raw_state,
            vis,
            choice_advisor=self.choice_advisor,
            frame_shape=frame_shape,
            lineup_summary=self.lineup_tracker.format_summary(),
            opponent_tracker=self.opponent_tracker,
            sc2_status=api_status,
            preferred_race=self.lineup_tracker.preferred_race,
            unknown_cards_count=unknown_count,
        )
        return vis, enriched

    def reevaluate_last(self) -> None:
        """Re-score last frame immediately after user locks comp, scouts, or resets match."""
        geom = self.tracker.get_window_geometry()
        with self._state_lock:
            if self._last_result is None:
                return
            vis, enriched = self._assemble_locked(
                self._last_result,
                self._last_shape,
                self._last_api_status,
            )
            self._last_enriched_vis = vis
            self._last_enriched = enriched
        self.frameProcessed.emit(geom, enriched, vis)

    def run(self) -> None:
        while not self._stop_event.is_set():
            try:
                if self._rescan_event.is_set():
                    self._rescan_event.clear()
                    with self._state_lock:
                        self.pipeline.smoother.reset()
                    self.pipeline.ocr.clear_cache()

                api_status = self.sc2_api.poll()
                if self.sc2_api.detect_new_match_transition(api_status):
                    with self._state_lock:
                        self.lineup_tracker.reset()
                        self.opponent_tracker.reset()
                        self.engine.reset_match()
                    self.pipeline.hud_reader.reset_match_context()
                    self.pipeline.ocr.clear_cache()

                geom = self.tracker.get_window_geometry()
                if not geom.is_valid or geom.is_minimized:
                    self.frameProcessed.emit(geom, None, None)
                    self._wake_event.wait(0.75)
                    self._wake_event.clear()
                    continue

                frame = self.capturer.capture_client_area(geom)
                if frame is None:
                    self.frameProcessed.emit(geom, None, None)
                    self._wake_event.wait(0.25)
                    self._wake_event.clear()
                    continue

                with self._state_lock:
                    is_scouting = bool(self.opponent_tracker.scouting_opponent_id)
                raw_vis = self.pipeline.process_frame(
                    frame,
                    capture_self_context=not is_scouting,
                )
                with self._state_lock:
                    self._last_frame = frame.copy()
                    self._last_result = raw_vis
                    self._last_shape = frame.shape[:2]
                    self._last_api_status = api_status
                    self.opponent_tracker.sync_from_sc2_api(api_status)
                    vis, enriched = self._assemble_locked(
                        raw_vis,
                        self._last_shape,
                        api_status,
                    )
                    self._last_enriched_vis = vis
                    self._last_enriched = enriched

                self.frameProcessed.emit(geom, enriched, vis)

                interval = (
                    0.18
                    if vis.phase in {GamePhase.TAVERN_PREP, GamePhase.HERO_SELECT}
                    else 0.45
                )
                self._wake_event.wait(interval)
                self._wake_event.clear()
            except Exception:
                # Never let a transient frame/OCR error silently terminate the worker thread.
                self._wake_event.wait(0.30)
                self._wake_event.clear()


class AssistantRuntime(QObject):
    """Owns the capture -> vision -> engine -> overlay loop with Start/Stop lifecycle."""

    runningChanged = Signal(bool)
    statusUpdated = Signal(str)
    logMessage = Signal(str)
    _hkToggleVisible = Signal()
    _hkToggleInteractive = Signal()
    _hkForceRecalibrate = Signal()

    def __init__(
        self,
        repo: Optional[GameDataRepository] = None,
        tracker: Optional[WindowTrackerBase] = None,
        capturer: Optional[ScreenCapturerBase] = None,
        enable_hotkeys: Optional[bool] = None,
        unknown_recorder: Optional[UnknownCardRecorder] = None,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self.repo = repo or GameDataRepository()
        self.tracker: WindowTrackerBase = tracker or (
            Win32WindowTracker()
            if sys.platform == "win32"
            else MockWindowTracker(running=False)
        )
        self.capturer: ScreenCapturerBase = capturer or WindowsScreenCapturer()
        self.diff = FrameChangeDetector(threshold=4)
        self.pipeline = VisionPipeline(self.repo, enable_ocr=True, smooth_window=2)
        self.lineup_tracker = MatchLineupTracker(self.repo)
        self.sc2_api = SC2LocalApiClient()
        self.opponent_tracker = OpponentIntelTracker(self.repo)
        self.engine = GameAdvisorEngine(self.repo)
        self.choice_advisor = ChoiceAdvisor(self.repo)
        self.unknown_recorder = unknown_recorder or UnknownCardRecorder()
        self.overlay = OverlayWindow()
        self._state_lock = threading.Lock()
        self._worker: Optional[_VisionWorker] = None

        self.overlay.compLockRequested.connect(self._on_comp_lock_requested)
        self.overlay.poolAdjustRequested.connect(self._on_pool_adjust_requested)
        self.overlay.matchResetRequested.connect(self._on_match_reset_requested)
        self.overlay.diagnosticExportRequested.connect(lambda: self.export_diagnostic_snapshot())
        self.overlay.scoutTargetChanged.connect(self._on_scout_target_changed)
        self.overlay.opponentEliminated.connect(self._on_opponent_eliminated)
        self.overlay.preferredRaceChanged.connect(self._on_preferred_race_changed)

        # Marshal pynput background hotkey callbacks safely onto the Qt GUI thread.
        self._hkToggleVisible.connect(self.toggle_overlay_visible, Qt.QueuedConnection)
        self._hkToggleInteractive.connect(self.toggle_interactive_mode, Qt.QueuedConnection)
        self._hkForceRecalibrate.connect(self.force_rescan, Qt.QueuedConnection)

        if enable_hotkeys is None:
            enable_hotkeys = os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen"
        self._enable_hotkeys = enable_hotkeys
        self._hotkeys = GlobalHotkeyManager(
            callbacks={
                "toggle_visible": self._hkToggleVisible.emit,
                "toggle_interactive": self._hkToggleInteractive.emit,
                "force_recalibrate": self._hkForceRecalibrate.emit,
            }
        )
        self._running = False
        self._last_phase: Optional[GamePhase] = None

    @property
    def is_running(self) -> bool:
        return self._running

    def _on_comp_lock_requested(self, comp_id: str) -> None:
        with self._state_lock:
            self.engine.lock_comp(None if self.engine.locked_comp_id == comp_id else comp_id)
        if self._worker is not None:
            self._worker.reevaluate_last()

    def _on_pool_adjust_requested(self, card_id: str, delta: int) -> None:
        with self._state_lock:
            self.engine.manual_adjust_pool(card_id, delta)
        if self._worker is not None:
            self._worker.reevaluate_last()

    def _on_match_reset_requested(self) -> None:
        with self._state_lock:
            self.lineup_tracker.reset()
            self.opponent_tracker.reset()
            self.engine.reset_match()
        self.pipeline.hud_reader.reset_match_context()
        self.pipeline.ocr.clear_cache()
        self.logMessage.emit("已开启新对局记忆：清空已识别阵容、对手情报与锁定状态")
        if self._worker is not None:
            self._worker.reevaluate_last()

    def _on_scout_target_changed(self, target_id: object) -> None:
        oid = str(target_id) if target_id else None
        with self._state_lock:
            chosen = self.opponent_tracker.set_scouting_target(oid)
        if chosen:
            self.logMessage.emit(f"切换侦查视角 -> {chosen}（当前画面不污染己方阵容）")
        else:
            self.logMessage.emit("切回己方视角监控")
        if self._worker is not None:
            self._worker.reevaluate_last()

    def _on_opponent_eliminated(self, opponent_id: str) -> None:
        with self._state_lock:
            self.opponent_tracker.mark_eliminated(opponent_id)
        self.logMessage.emit(f"标记对手 {opponent_id} 淘汰 · 其占用的卡牌已返还牌库")
        if self._worker is not None:
            self._worker.reevaluate_last()

    def _on_preferred_race_changed(self, race_obj: object) -> None:
        race = race_obj if isinstance(race_obj, Race) else None
        with self._state_lock:
            self.lineup_tracker.set_preferred_race(race)
        label = {"Protoss": "神族", "Terran": "人族", "Zerg": "虫族"}.get(race.value, race.value) if race else "自动识别"
        self.logMessage.emit(f"切换阵容主种族偏好 -> {label}")
        if self._worker is not None:
            self._worker.reevaluate_last()

    def _on_unknown_cards_discovered(self, names: list) -> None:
        joined = "、".join(str(x) for x in names if x)
        if joined:
            self.logMessage.emit(f"自动收录未识别新卡：{joined}（已暂存至 unknown_cards.json）")

    def merge_unknown_cards(self, min_seen: int = 1) -> int:
        catalog_path = self.repo.data_dir / "cards" / "cards_cn.json"
        with self._state_lock:
            merged = self.unknown_recorder.merge_into_catalog(
                catalog_path=catalog_path,
                min_seen=min_seen,
            )
            if merged > 0:
                total = self.repo.reload_cards()
                self.pipeline.ocr.clear_cache()
            else:
                total = len(self.repo.cards_by_id)
        if merged > 0:
            self.logMessage.emit(f"已合并 {merged} 张对局新卡到卡池（当前共 {total} 张）")
            if self._worker is not None:
                self._worker.reevaluate_last()
        else:
            self.logMessage.emit(f"暂无待合并的新卡记录（{self.unknown_recorder.path.name}）")
        return merged

    def start(self) -> bool:
        if self._running:
            return True

        self._running = True
        self._last_phase = None
        self.diff.reset()
        self.pipeline.smoother.reset()
        if self._enable_hotkeys:
            self._hotkeys.start()
        self.runningChanged.emit(True)

        if isinstance(self.tracker, MockWindowTracker) and not self.tracker.is_game_running():
            self.statusUpdated.emit("已启动（等待《星际争霸2》/ 离线预览可用）")
            self.logMessage.emit("已启动副官（可点击「离线截图预览」体验实机覆盖效果）")
            return True

        worker = _VisionWorker(
            tracker=self.tracker,
            capturer=self.capturer,
            pipeline=self.pipeline,
            lineup_tracker=self.lineup_tracker,
            opponent_tracker=self.opponent_tracker,
            sc2_api=self.sc2_api,
            engine=self.engine,
            choice_advisor=self.choice_advisor,
            state_lock=self._state_lock,
            unknown_recorder=self.unknown_recorder,
        )
        worker.frameProcessed.connect(self._on_worker_frame, Qt.QueuedConnection)
        worker.unknownCardsDiscovered.connect(self._on_unknown_cards_discovered, Qt.QueuedConnection)
        self._worker = worker
        worker.start()

        self.statusUpdated.emit("运行中 — 正在秒级监测《星际争霸2》窗口…")
        self.logMessage.emit("已启动后台高速识别线程，正在监测《星际争霸2》画面")
        return True

    def stop(self) -> None:
        if not self._running:
            return
        if self._worker is not None:
            self._worker.stop_worker()
            self._worker.wait(2000)
            self._worker.deleteLater()
            self._worker = None
        self._hotkeys.stop()
        if self.overlay.isVisible():
            self.overlay.hide()
        self._running = False
        self._last_phase = None
        self.runningChanged.emit(False)
        self.statusUpdated.emit("待机中 — 点击下方按钮启动")
        self.logMessage.emit("已停止副官")

    def toggle(self) -> bool:
        if self._running:
            self.stop()
            return False
        return self.start()

    def toggle_overlay_visible(self) -> bool:
        visible = self.overlay.toggle_visible()
        self.logMessage.emit("悬浮层已显示" if visible else "悬浮层已隐藏")
        return visible

    def toggle_interactive_mode(self) -> bool:
        interactive = self.overlay.toggle_interactive_mode()
        self.logMessage.emit("侧栏已解锁为可点击状态" if interactive else "侧栏已切换为鼠标穿透锁定")
        return interactive

    def force_rescan(self) -> None:
        self.diff.reset()
        self.pipeline.ocr.clear_cache()
        self.overlay.ensure_visible()
        self.overlay.reset_sidebar_position()
        self.logMessage.emit("已触发强制重识别与侧栏复位校准")
        if self._worker is not None:
            self._worker.request_rescan()
            self._worker.reevaluate_last()

    def export_diagnostic_snapshot(self, output_dir: Optional[Path] = None) -> Optional[Path]:
        """Export raw capture + ROI-annotated PNG + structured OCR/recommendation JSON."""
        from src.app import _enrich_overlay_state
        from src.vision.diagnostics import export_diagnostic_bundle

        frame = None
        vis = None
        state = None

        with self._state_lock:
            if self._worker is not None and self._worker._last_frame is not None:
                frame = self._worker._last_frame.copy()  # type: ignore[union-attr]
                vis = self._worker._last_enriched_vis or self._worker._last_result
                state = self._worker._last_enriched

        if frame is None:
            geom = self.tracker.get_window_geometry()
            if geom.is_valid and not geom.is_minimized:
                live = self.capturer.capture_client_area(geom)
                if live is not None:
                    frame = live
                    raw_vis = self.pipeline.process_frame(live)
                    with self._state_lock:
                        vis = self.lineup_tracker.update_and_enrich(raw_vis)
                        raw_state = self.engine.evaluate(
                            vis.snapshot,
                            top_k=6,
                            preferred_race=self.lineup_tracker.preferred_race,
                        )
                        state = _enrich_overlay_state(
                            raw_state,
                            vis,
                            choice_advisor=self.choice_advisor,
                            frame_shape=live.shape[:2],
                            lineup_summary=self.lineup_tracker.format_summary(),
                            opponent_tracker=self.opponent_tracker,
                            sc2_status=self.sc2_api.poll(),
                            preferred_race=self.lineup_tracker.preferred_race,
                        )

        if frame is None or vis is None or state is None:
            self.logMessage.emit("尚未捕获到游戏画面：请先切入《星际争霸2》并启动副官后再导出诊断图")
            return None

        bundle = export_diagnostic_bundle(
            frame=frame,
            vision_result=vis,
            state=state,
            repo=self.repo,
            output_dir=output_dir,
        )
        self.logMessage.emit(
            f"诊断图已导出：{bundle['annotated'].name}（目录：{bundle['dir']}）"
        )
        return bundle["annotated"]

    def _on_worker_frame(
        self,
        geom: WindowGeometry,
        enriched: Optional[OverlayState],
        vis: Optional[VisionFrameResult],
    ) -> None:
        if not self._running:
            return
        self.overlay.sync_geometry(geom)
        if not geom.is_valid or geom.is_minimized:
            self.statusUpdated.emit("运行中 — 等待《星际争霸2》进入前台…")
            return
        if enriched is None or vis is None:
            return

        self.overlay.update_state(enriched, vision_result=vis)

        if vis.phase != self._last_phase:
            self._last_phase = vis.phase
            self.statusUpdated.emit(
                f"已连接游戏 · {vis.phase.value} · T{vis.hud.tavern_tier} ({vis.latency_ms:.0f}ms)"
            )
            self.logMessage.emit(
                f"阶段切换 -> {vis.phase.value} (T{vis.hud.tavern_tier}, {vis.latency_ms:.0f}ms, 推荐 {len(enriched.annotations)} 处)"
            )

    def shutdown(self) -> None:
        self.stop()
        self.overlay.close()


class LauncherWindow(QMainWindow):
    """Compact StarCraft-themed desktop launcher with a primary Start/Stop button."""

    def __init__(
        self,
        runtime: Optional[AssistantRuntime] = None,
        replay_opener: Optional[Callable[[Path], None]] = None,
        default_assets_dir: Optional[Path] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.runtime = runtime or AssistantRuntime()
        self._replay_opener = replay_opener
        self._default_assets_dir = default_assets_dir
        self._force_quit = False
        self._tray: Optional[QSystemTrayIcon] = None

        self.setWindowTitle("星际酒馆副官 · StarTavern Adjutant")
        self.setFixedSize(540, 660)
        icon_path = _resolve_icon_path()
        if icon_path is not None:
            self.setWindowIcon(QIcon(str(icon_path)))

        self._apply_theme()
        self._build_ui()
        self._setup_tray(icon_path)

        self.runtime.runningChanged.connect(self._on_running_changed)
        self.runtime.statusUpdated.connect(self._on_status_updated)
        self.runtime.logMessage.connect(self.append_log)

        self.append_log("程序就绪，点击「启动副官」开始检测《星际争霸2》画面。")

    def _apply_theme(self) -> None:
        self.setStyleSheet(
            f"""
            QMainWindow {{
                background-color: #09090B;
                color: #FAFAFA;
            }}
            QFrame#PanelCard {{
                background-color: rgba(17, 18, 23, 235);
                border: 1px solid rgba(255, 255, 255, 24);
                border-radius: 12px;
            }}
            QFrame#TerminalCard {{
                background-color: #0C0D12;
                border: 1px solid rgba(255, 255, 255, 22);
                border-radius: 12px;
            }}
            QLabel {{
                color: #E4E4E7;
                background: transparent;
            }}
            QLabel#MutedText {{
                color: #71717A;
                font-size: 11px;
            }}
            QPushButton#BentoBtn {{
                background-color: rgba(24, 24, 30, 225);
                color: #E4E4E7;
                border: 1px solid rgba(255, 255, 255, 24);
                border-radius: 10px;
                padding: 10px 12px;
                font-size: 12px;
                font-weight: bold;
                text-align: left;
            }}
            QPushButton#BentoBtn:hover {{
                background-color: rgba(32, 34, 44, 245);
                border-color: rgba(56, 189, 248, 130);
                color: #FAFAFA;
            }}
            QPushButton#GhostBtn {{
                background-color: rgba(24, 24, 29, 200);
                color: #A1A1AA;
                border: 1px solid rgba(255, 255, 255, 24);
                border-radius: 8px;
                padding: 6px 12px;
                font-size: 11px;
                font-weight: bold;
            }}
            QPushButton#GhostBtn:hover {{
                background-color: rgba(39, 39, 42, 235);
                color: #FAFAFA;
                border-color: rgba(255, 255, 255, 55);
            }}
            QPlainTextEdit#LogBox {{
                background-color: transparent;
                color: #D4D4D8;
                border: none;
                padding: 2px;
                font-size: 11px;
            }}
            {SLIM_SCROLLBAR_QSS}
            """
        )

    def _build_ui(self) -> None:
        central = ObsidianCanvas(self)
        root = QVBoxLayout(central)
        root.setContentsMargins(20, 18, 20, 16)
        root.setSpacing(12)

        # Header
        header = QHBoxLayout()
        header.setSpacing(12)

        icon_box = QFrame()
        icon_box.setFixedSize(46, 46)
        icon_box.setStyleSheet(
            "background-color: #14151B; border: 1px solid rgba(255, 255, 255, 32); border-radius: 12px;"
        )
        icon_lay = QVBoxLayout(icon_box)
        icon_lay.setContentsMargins(3, 3, 3, 3)
        self.logo_label = QLabel()
        self.logo_label.setAlignment(Qt.AlignCenter)
        icon_path = _resolve_icon_path()
        if icon_path is not None:
            pix = QPixmap(str(icon_path)).scaled(
                38, 38, Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
            self.logo_label.setPixmap(pix)
        icon_lay.addWidget(self.logo_label)
        header.addWidget(icon_box)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title_row = QHBoxLayout()
        title_row.setSpacing(6)
        title_lbl = QLabel("星际酒馆副官")
        title_lbl.setFont(_ui_font(16, bold=True))
        title_lbl.setStyleSheet("color: #FAFAFA;")
        ver_pill = QLabel("v0.1.0")
        ver_pill.setFont(mono_font(9, bold=True))
        ver_pill.setStyleSheet(
            "padding: 1px 6px; border-radius: 5px; "
            "background-color: rgba(56, 189, 248, 26); color: #38BDF8; "
            "border: 1px solid rgba(56, 189, 248, 80);"
        )
        title_row.addWidget(title_lbl)
        title_row.addWidget(ver_pill)
        title_row.addStretch(1)
        title_col.addLayout(title_row)

        sub_lbl = QLabel("StarTavern Adjutant · 《星际酒馆》桌面战棋智能副官")
        sub_lbl.setObjectName("MutedText")
        title_col.addWidget(sub_lbl)
        header.addLayout(title_col, 1)

        safe_badge = QLabel("● 零侵入 · 只读画面")
        safe_badge.setFont(_ui_font(10, bold=True))
        safe_badge.setStyleSheet(
            "padding: 4px 10px; border-radius: 12px; "
            "background-color: rgba(52, 211, 153, 24); color: #34D399; "
            "border: 1px solid rgba(52, 211, 153, 85);"
        )
        header.addWidget(safe_badge)
        root.addLayout(header)

        # Hero Status Card with 21st.dev BorderBeam
        self.status_card = BorderBeamFrame(radius=12, beam_active=False)
        st_lay = QVBoxLayout(self.status_card)
        st_lay.setContentsMargins(14, 12, 14, 12)
        st_lay.setSpacing(8)

        st_row = QHBoxLayout()
        st_row.setSpacing(8)
        self.status_dot = QLabel("●")
        self.status_dot.setStyleSheet("color: #71717A; font-size: 13px;")
        self.status_label = QLabel("待机中 — 点击下方按钮启动")
        self.status_label.setFont(_ui_font(12, bold=True))
        self.status_label.setStyleSheet("color: #FAFAFA;")
        st_row.addWidget(self.status_dot)
        st_row.addWidget(self.status_label, 1)
        st_lay.addLayout(st_row)

        pills_row = QHBoxLayout()
        pills_row.setSpacing(6)
        for txt, col in (
            ("⚡ <100ms 秒解析", "#38BDF8"),
            ("❖ 16套热门流派", "#818CF8"),
            ("◈ 整局阵容记忆", "#FBBF24"),
        ):
            p = QLabel(txt)
            p.setFont(_ui_font(9, bold=True))
            p.setStyleSheet(
                f"padding: 2px 8px; border-radius: 6px; color: {col}; "
                "background-color: rgba(255, 255, 255, 10); "
                "border: 1px solid rgba(255, 255, 255, 20);"
            )
            pills_row.addWidget(p)
        pills_row.addStretch(1)
        st_lay.addLayout(pills_row)

        tip_lbl = QLabel("提示：请将《星际争霸2》画面设为「无边框窗口化」或「窗口模式」，以获得最佳悬浮层体验。")
        tip_lbl.setWordWrap(True)
        tip_lbl.setObjectName("MutedText")
        st_lay.addWidget(tip_lbl)
        root.addWidget(self.status_card)

        # Primary Start/Stop CTA
        self.start_btn = QPushButton("▶  启动副官")
        self.start_btn.setObjectName("StartButton")
        self.start_btn.setFont(_ui_font(14, bold=True))
        self.start_btn.setFixedHeight(52)
        self.start_btn.setCursor(Qt.PointingHandCursor)
        self.start_btn.clicked.connect(self.runtime.toggle)
        self._style_start_button(running=False)
        root.addWidget(self.start_btn)

        # 2x2 Bento Quick Action Grid
        actions_card = QFrame()
        actions_card.setObjectName("PanelCard")
        grid = QGridLayout(actions_card)
        grid.setContentsMargins(10, 10, 10, 10)
        grid.setSpacing(8)

        self.toggle_vis_btn = QPushButton("◉  显示 / 隐藏悬浮层")
        self.toggle_vis_btn.setObjectName("BentoBtn")
        self.toggle_vis_btn.setCursor(Qt.PointingHandCursor)
        self.toggle_vis_btn.clicked.connect(self.runtime.toggle_overlay_visible)

        self.toggle_int_btn = QPushButton("⊞  锁定 / 解锁侧栏点击")
        self.toggle_int_btn.setObjectName("BentoBtn")
        self.toggle_int_btn.setCursor(Qt.PointingHandCursor)
        self.toggle_int_btn.clicked.connect(self.runtime.toggle_interactive_mode)

        self.rescan_btn = QPushButton("↻  强制重识别校准")
        self.rescan_btn.setObjectName("BentoBtn")
        self.rescan_btn.setCursor(Qt.PointingHandCursor)
        self.rescan_btn.clicked.connect(self.runtime.force_rescan)

        self.replay_btn = QPushButton("◫  离线截图预览")
        self.replay_btn.setObjectName("BentoBtn")
        self.replay_btn.setCursor(Qt.PointingHandCursor)
        self.replay_btn.clicked.connect(self._on_open_replay)

        self.diag_btn = QPushButton("◎  导出当前识别诊断图（保存原图 + ROI标注 + OCR报告）")
        self.diag_btn.setObjectName("BentoBtn")
        self.diag_btn.setCursor(Qt.PointingHandCursor)
        self.diag_btn.clicked.connect(lambda: self.runtime.export_diagnostic_snapshot())

        self.merge_unknown_btn = QPushButton("＋  合并对局新卡（unknown_cards.json → 卡池）")
        self.merge_unknown_btn.setObjectName("BentoBtn")
        self.merge_unknown_btn.setCursor(Qt.PointingHandCursor)
        self.merge_unknown_btn.clicked.connect(lambda: self.runtime.merge_unknown_cards())

        grid.addWidget(self.toggle_vis_btn, 0, 0)
        grid.addWidget(self.toggle_int_btn, 0, 1)
        grid.addWidget(self.rescan_btn, 1, 0)
        grid.addWidget(self.replay_btn, 1, 1)
        grid.addWidget(self.diag_btn, 2, 0, 1, 2)
        grid.addWidget(self.merge_unknown_btn, 3, 0, 1, 2)
        root.addWidget(actions_card)

        # Terminal-style Live Log Card
        term_card = QFrame()
        term_card.setObjectName("TerminalCard")
        term_lay = QVBoxLayout(term_card)
        term_lay.setContentsMargins(12, 9, 12, 9)
        term_lay.setSpacing(6)

        log_hdr = QHBoxLayout()
        log_lbl = QLabel("运行日志")
        log_lbl.setFont(_ui_font(11, bold=True))
        log_lbl.setStyleSheet("color: #D4D4D8;")
        live_tag = QLabel("CONSOLE")
        live_tag.setFont(mono_font(8, bold=True))
        live_tag.setStyleSheet(
            "padding: 1px 6px; border-radius: 4px; color: #A1A1AA; "
            "background-color: rgba(255, 255, 255, 12); border: 1px solid rgba(255, 255, 255, 20);"
        )
        log_hdr.addWidget(log_lbl)
        log_hdr.addStretch(1)
        log_hdr.addWidget(live_tag)
        term_lay.addLayout(log_hdr)

        self.log_box = QPlainTextEdit()
        self.log_box.setObjectName("LogBox")
        self.log_box.setFont(mono_font(10))
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumBlockCount(80)
        term_lay.addWidget(self.log_box, 1)
        root.addWidget(term_card, 1)

        # Footer with Kbd keycaps
        footer = QHBoxLayout()
        footer.setSpacing(5)
        hk_pre = QLabel("热键")
        hk_pre.setObjectName("MutedText")
        footer.addWidget(hk_pre)
        footer.addWidget(KbdPill("Ctrl+Shift+H"))
        lbl_h = QLabel("显隐")
        lbl_h.setObjectName("MutedText")
        footer.addWidget(lbl_h)
        footer.addWidget(KbdPill("I"))
        lbl_i = QLabel("交互")
        lbl_i.setObjectName("MutedText")
        footer.addWidget(lbl_i)
        footer.addWidget(KbdPill("Ctrl+Alt+K"))
        lbl_r = QLabel("校准")
        lbl_r.setObjectName("MutedText")
        footer.addWidget(lbl_r)
        footer.addStretch(1)

        self.tray_btn = QPushButton("隐藏到托盘")
        self.tray_btn.setObjectName("GhostBtn")
        self.tray_btn.setCursor(Qt.PointingHandCursor)
        self.tray_btn.clicked.connect(self._hide_to_tray)
        footer.addWidget(self.tray_btn)
        root.addLayout(footer)

        self.setCentralWidget(central)

    def _style_start_button(self, running: bool) -> None:
        if running:
            self.start_btn.setText("■  停止副官")
            self.start_btn.setStyleSheet(
                """
                QPushButton#StartButton {
                    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                        stop:0 #D97706, stop:1 #E11D48);
                    color: #FAFAFA;
                    border: 1px solid rgba(251, 191, 36, 175);
                    border-top: 1px solid rgba(255, 255, 255, 95);
                    border-radius: 12px;
                }
                QPushButton#StartButton:hover {
                    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                        stop:0 #F59E0B, stop:1 #F43F5E);
                }
                """
            )
        else:
            self.start_btn.setText("▶  启动副官")
            self.start_btn.setStyleSheet(
                """
                QPushButton#StartButton {
                    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                        stop:0 #0284C7, stop:0.55 #4F46E5, stop:1 #10B981);
                    color: #FAFAFA;
                    border: 1px solid rgba(56, 189, 248, 165);
                    border-top: 1px solid rgba(255, 255, 255, 100);
                    border-radius: 12px;
                }
                QPushButton#StartButton:hover {
                    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                        stop:0 #0EA5E9, stop:0.55 #6366F1, stop:1 #34D399);
                }
                """
            )

    def _setup_tray(self, icon_path: Optional[Path]) -> None:
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return
        tray = QSystemTrayIcon(self)
        if icon_path is not None:
            tray.setIcon(QIcon(str(icon_path)))
        tray.setToolTip("星际酒馆副官 (StarTavern Adjutant)")

        menu = QMenu(self)
        act_show = QAction("打开主界面", self)
        act_show.triggered.connect(self._restore_from_tray)
        act_toggle = QAction("启动 / 停止副官", self)
        act_toggle.triggered.connect(self.runtime.toggle)
        act_overlay = QAction("显示 / 隐藏悬浮层", self)
        act_overlay.triggered.connect(self.runtime.toggle_overlay_visible)
        act_quit = QAction("退出程序", self)
        act_quit.triggered.connect(self._quit_app)

        menu.addAction(act_show)
        menu.addAction(act_toggle)
        menu.addAction(act_overlay)
        menu.addSeparator()
        menu.addAction(act_quit)
        tray.setContextMenu(menu)
        tray.activated.connect(
            lambda reason: self._restore_from_tray()
            if reason == QSystemTrayIcon.DoubleClick
            else None
        )
        tray.show()
        self._tray = tray

    def _restore_from_tray(self) -> None:
        self.showNormal()
        self.activateWindow()

    def _hide_to_tray(self) -> None:
        if self._tray is not None and self._tray.isVisible():
            self.hide()
            self._tray.showMessage(
                "星际酒馆副官",
                "程序已最小化到系统托盘，可在后台继续监测游戏。",
                QSystemTrayIcon.Information,
                2000,
            )
        else:
            self.showMinimized()

    def _quit_app(self) -> None:
        self._force_quit = True
        self.runtime.shutdown()
        if self._tray is not None:
            self._tray.hide()
        self.close()

    def _on_running_changed(self, running: bool) -> None:
        self._style_start_button(running)
        self.status_card.set_beam_active(running)
        self.status_dot.setStyleSheet(
            f"color: {'#34D399' if running else '#71717A'}; font-size: 13px;"
        )

    def _on_status_updated(self, text: str) -> None:
        self.status_label.setText(text)

    def append_log(self, message: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_box.appendPlainText(f"[{ts}] {message}")

    def _on_open_replay(self) -> None:
        target = self._default_assets_dir
        if target is None or not target.is_dir() or not list(target.glob("*.png")):
            chosen = QFileDialog.getExistingDirectory(self, "选择包含游戏截图的目录")
            if not chosen:
                return
            target = Path(chosen)
        if not list(target.glob("*.png")):
            QMessageBox.information(self, "未找到截图", f"目录中未检测到 PNG 截图：{target}")
            return
        if self._replay_opener is not None:
            self._replay_opener(target)

    def closeEvent(self, event) -> None:  # type: ignore[override]
        if not self._force_quit and self._tray is not None and self._tray.isVisible():
            event.ignore()
            self._hide_to_tray()
            return
        self.runtime.shutdown()
        super().closeEvent(event)
