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
from src.core.models import GamePhase, OverlayState
from src.core.platform import ScreenCapturerBase, WindowGeometry, WindowTrackerBase
from src.detector.win_tracker import MockWindowTracker, Win32WindowTracker
from src.engine.choice_advisor import ChoiceAdvisor
from src.engine.coordinator import GameAdvisorEngine
from src.engine.lineup_tracker import MatchLineupTracker
from src.overlay.hud_window import OverlayWindow
from src.overlay.widgets import _ui_font
from src.overlay.win32_overlay import GlobalHotkeyManager
from src.vision.models import VisionFrameResult
from src.vision.pipeline import VisionPipeline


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

    def __init__(
        self,
        tracker: WindowTrackerBase,
        capturer: ScreenCapturerBase,
        pipeline: VisionPipeline,
        lineup_tracker: MatchLineupTracker,
        engine: GameAdvisorEngine,
        choice_advisor: ChoiceAdvisor,
        state_lock: threading.Lock,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self.tracker = tracker
        self.capturer = capturer
        self.pipeline = pipeline
        self.lineup_tracker = lineup_tracker
        self.engine = engine
        self.choice_advisor = choice_advisor
        self._state_lock = state_lock
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._last_result: Optional[VisionFrameResult] = None
        self._last_shape: Optional[tuple[int, int]] = None

    def wake(self) -> None:
        self._wake_event.set()

    def stop_worker(self) -> None:
        self._stop_event.set()
        self._wake_event.set()

    def reevaluate_last(self) -> None:
        """Re-score last frame immediately after user locks comp, adjusts pool, or resets match."""
        geom = self.tracker.get_window_geometry()
        with self._state_lock:
            if self._last_result is None:
                return
            enriched_vis = self.lineup_tracker.update_and_enrich(self._last_result)
            raw_state = self.engine.evaluate(enriched_vis.snapshot, top_k=6)
            annotations = self.choice_advisor.build_annotations(
                enriched_vis,
                raw_state,
                frame_shape=self._last_shape,
            )
            from src.app import _enrich_overlay_state

            enriched = _enrich_overlay_state(
                raw_state,
                enriched_vis,
                choice_advisor=None,
                frame_shape=self._last_shape,
                lineup_summary=self.lineup_tracker.format_summary(),
            ).model_copy(update={"annotations": annotations})
        self.frameProcessed.emit(geom, enriched, enriched_vis)

    def run(self) -> None:
        from src.app import _enrich_overlay_state

        while not self._stop_event.is_set():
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

            raw_vis = self.pipeline.process_frame(frame)
            with self._state_lock:
                self._last_result = raw_vis
                self._last_shape = frame.shape[:2]
                vis = self.lineup_tracker.update_and_enrich(raw_vis)
                raw_state = self.engine.evaluate(vis.snapshot, top_k=6)
                annotations = self.choice_advisor.build_annotations(
                    vis,
                    raw_state,
                    frame_shape=self._last_shape,
                )
                enriched = _enrich_overlay_state(
                    raw_state,
                    vis,
                    choice_advisor=None,
                    frame_shape=self._last_shape,
                    lineup_summary=self.lineup_tracker.format_summary(),
                ).model_copy(update={"annotations": annotations})

            self.frameProcessed.emit(geom, enriched, vis)

            interval = (
                0.18
                if vis.phase in {GamePhase.TAVERN_PREP, GamePhase.HERO_SELECT}
                else 0.45
            )
            self._wake_event.wait(interval)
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
        self.engine = GameAdvisorEngine(self.repo)
        self.choice_advisor = ChoiceAdvisor(self.repo)
        self.overlay = OverlayWindow()
        self._state_lock = threading.Lock()
        self._worker: Optional[_VisionWorker] = None

        self.overlay.compLockRequested.connect(self._on_comp_lock_requested)
        self.overlay.poolAdjustRequested.connect(self._on_pool_adjust_requested)
        self.overlay.matchResetRequested.connect(self._on_match_reset_requested)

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
            self.engine.reset_match()
        self.pipeline.ocr.clear_cache()
        self.logMessage.emit("已开启新对局记忆：清空已识别阵容与锁定状态")
        if self._worker is not None:
            self._worker.reevaluate_last()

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
            engine=self.engine,
            choice_advisor=self.choice_advisor,
            state_lock=self._state_lock,
        )
        worker.frameProcessed.connect(self._on_worker_frame, Qt.QueuedConnection)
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
        self.pipeline.smoother.reset()
        self.pipeline.ocr.clear_cache()
        self.overlay.reset_sidebar_position()
        self.logMessage.emit("已触发强制重识别与侧栏复位校准")
        if self._worker is not None:
            self._worker.wake()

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
        self.setFixedSize(520, 580)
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
            """
            QMainWindow {
                background-color: #0B1220;
                color: #E2E8F0;
            }
            QFrame#PanelCard {
                background-color: #111C33;
                border: 1px solid #243B61;
                border-radius: 10px;
            }
            QLabel {
                color: #E2E8F0;
                background: transparent;
            }
            QLabel#MutedText {
                color: #94A3B8;
                font-size: 11px;
            }
            QPushButton#SecondaryBtn {
                background-color: #162544;
                color: #E2E8F0;
                border: 1px solid #2F558D;
                border-radius: 8px;
                padding: 8px 10px;
                font-size: 12px;
                font-weight: bold;
            }
            QPushButton#SecondaryBtn:hover {
                background-color: #1E335C;
                border-color: #38BDF8;
            }
            QPlainTextEdit#LogBox {
                background-color: #080E1A;
                color: #CBD5E1;
                border: 1px solid #1E293B;
                border-radius: 8px;
                padding: 6px;
                font-size: 11px;
            }
            """
        )

    def _build_ui(self) -> None:
        central = QWidget(self)
        root = QVBoxLayout(central)
        root.setContentsMargins(18, 16, 18, 14)
        root.setSpacing(12)

        # Header
        header = QHBoxLayout()
        header.setSpacing(10)
        self.logo_label = QLabel()
        self.logo_label.setFixedSize(44, 44)
        self.logo_label.setAlignment(Qt.AlignCenter)
        icon_path = _resolve_icon_path()
        if icon_path is not None:
            pix = QPixmap(str(icon_path)).scaled(
                44, 44, Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
            self.logo_label.setPixmap(pix)
        header.addWidget(self.logo_label)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title_lbl = QLabel("星际酒馆副官")
        title_lbl.setFont(_ui_font(17, bold=True))
        title_lbl.setStyleSheet("color: #38BDF8;")
        sub_lbl = QLabel("StarTavern Adjutant v0.1.0 · 《星际酒馆》桌面战棋辅助")
        sub_lbl.setObjectName("MutedText")
        title_col.addWidget(title_lbl)
        title_col.addWidget(sub_lbl)
        header.addLayout(title_col, 1)

        safe_badge = QLabel("零侵入 · 只读画面")
        safe_badge.setFont(_ui_font(10, bold=True))
        safe_badge.setStyleSheet(
            "padding: 4px 8px; border-radius: 6px; "
            "background-color: rgba(46, 204, 113, 35); color: #2ECC71; border: 1px solid #2ECC71;"
        )
        header.addWidget(safe_badge)
        root.addLayout(header)

        # Status card
        status_card = QFrame()
        status_card.setObjectName("PanelCard")
        st_lay = QVBoxLayout(status_card)
        st_lay.setContentsMargins(14, 12, 14, 12)
        st_lay.setSpacing(6)

        st_row = QHBoxLayout()
        self.status_dot = QLabel("●")
        self.status_dot.setStyleSheet("color: #94A3B8; font-size: 14px;")
        self.status_label = QLabel("待机中 — 点击下方按钮启动")
        self.status_label.setFont(_ui_font(12, bold=True))
        st_row.addWidget(self.status_dot)
        st_row.addWidget(self.status_label, 1)
        st_lay.addLayout(st_row)

        tip_lbl = QLabel("提示：请将《星际争霸2》画面设为「无边框窗口化」或「窗口模式」，以保证悬浮层正常叠加。")
        tip_lbl.setWordWrap(True)
        tip_lbl.setObjectName("MutedText")
        st_lay.addWidget(tip_lbl)
        root.addWidget(status_card)

        # Primary Start/Stop button
        self.start_btn = QPushButton("▶  启动副官")
        self.start_btn.setObjectName("StartButton")
        self.start_btn.setFont(_ui_font(15, bold=True))
        self.start_btn.setFixedHeight(54)
        self.start_btn.setCursor(Qt.PointingHandCursor)
        self.start_btn.clicked.connect(self.runtime.toggle)
        self._style_start_button(running=False)
        root.addWidget(self.start_btn)

        # Quick action grid
        actions_card = QFrame()
        actions_card.setObjectName("PanelCard")
        grid = QGridLayout(actions_card)
        grid.setContentsMargins(12, 10, 12, 10)
        grid.setSpacing(8)

        self.toggle_vis_btn = QPushButton("显示 / 隐藏悬浮层")
        self.toggle_vis_btn.setObjectName("SecondaryBtn")
        self.toggle_vis_btn.clicked.connect(self.runtime.toggle_overlay_visible)

        self.toggle_int_btn = QPushButton("锁定 / 解锁侧栏点击")
        self.toggle_int_btn.setObjectName("SecondaryBtn")
        self.toggle_int_btn.clicked.connect(self.runtime.toggle_interactive_mode)

        self.rescan_btn = QPushButton("强制重识别校准")
        self.rescan_btn.setObjectName("SecondaryBtn")
        self.rescan_btn.clicked.connect(self.runtime.force_rescan)

        self.replay_btn = QPushButton("离线截图预览")
        self.replay_btn.setObjectName("SecondaryBtn")
        self.replay_btn.clicked.connect(self._on_open_replay)

        grid.addWidget(self.toggle_vis_btn, 0, 0)
        grid.addWidget(self.toggle_int_btn, 0, 1)
        grid.addWidget(self.rescan_btn, 1, 0)
        grid.addWidget(self.replay_btn, 1, 1)
        root.addWidget(actions_card)

        # Live log box
        log_lbl = QLabel("运行日志")
        log_lbl.setFont(_ui_font(11, bold=True))
        log_lbl.setStyleSheet("color: #38BDF8;")
        root.addWidget(log_lbl)

        self.log_box = QPlainTextEdit()
        self.log_box.setObjectName("LogBox")
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumBlockCount(80)
        root.addWidget(self.log_box, 1)

        # Footer
        footer = QHBoxLayout()
        hk_lbl = QLabel("热键：Ctrl+Shift+H 显隐 · I 交互 · R 校准")
        hk_lbl.setObjectName("MutedText")
        footer.addWidget(hk_lbl, 1)

        self.tray_btn = QPushButton("隐藏到托盘")
        self.tray_btn.setObjectName("SecondaryBtn")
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
                        stop:0 #D97706, stop:1 #DC2626);
                    color: #FFFFFF;
                    border: 1px solid #F59E0B;
                    border-radius: 10px;
                }
                QPushButton#StartButton:hover {
                    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                        stop:0 #F59E0B, stop:1 #EF4444);
                }
                """
            )
        else:
            self.start_btn.setText("▶  启动副官")
            self.start_btn.setStyleSheet(
                """
                QPushButton#StartButton {
                    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                        stop:0 #0284C7, stop:1 #10B981);
                    color: #FFFFFF;
                    border: 1px solid #38BDF8;
                    border-radius: 10px;
                }
                QPushButton#StartButton:hover {
                    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                        stop:0 #0EA5E9, stop:1 #34D399);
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
        self.status_dot.setStyleSheet(
            f"color: {'#2ECC71' if running else '#94A3B8'}; font-size: 14px;"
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
