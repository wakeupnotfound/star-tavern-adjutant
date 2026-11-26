"""Tests for LauncherWindow (Start/Stop button), frozen data resolution, and packaging assets."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

from src.core.config import resolve_data_dir
from src.detector.win_tracker import MockWindowTracker
from src.overlay.launcher_window import AssistantRuntime, LauncherWindow

ROOT_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_launcher_window_start_stop_button_and_actions(qapp: QApplication) -> None:
    runtime = AssistantRuntime(
        tracker=MockWindowTracker(running=False),
        enable_hotkeys=False,
    )
    win = LauncherWindow(runtime=runtime)
    win.show()
    qapp.processEvents()

    assert runtime.is_running is False
    assert "启动副官" in win.start_btn.text()

    # Click Start button -> starts runtime & toggles button to Stop
    win.start_btn.click()
    qapp.processEvents()
    assert runtime.is_running is True
    assert "停止副官" in win.start_btn.text()
    assert "已启动副官" in win.log_box.toPlainText()

    # Quick controls work cleanly without raising errors
    win.toggle_vis_btn.click()
    win.toggle_int_btn.click()
    win.rescan_btn.click()
    qapp.processEvents()

    # Click Stop button -> stops runtime & restores Start label
    win.start_btn.click()
    qapp.processEvents()
    assert runtime.is_running is False
    assert "启动副官" in win.start_btn.text()
    assert "已停止副官" in win.log_box.toPlainText()

    win._force_quit = True
    win.close()


def test_resolve_data_dir_supports_frozen_exe_and_internal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("STARTAVERN_DATA_DIR", raising=False)
    monkeypatch.delenv("APPDATA", raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)

    # Case 1: external data/ folder next to StarTavernAdjutant.exe
    dist_dir = tmp_path / "dist_case1"
    exe_path = dist_dir / "StarTavernAdjutant.exe"
    ext_data = dist_dir / "data"
    ext_data.mkdir(parents=True)
    (ext_data / "roi_profiles.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(sys, "executable", str(exe_path))
    monkeypatch.setattr(sys, "_MEIPASS", str(dist_dir / "_internal"), raising=False)

    assert resolve_data_dir() == ext_data

    # Case 2: bundled _internal/data when external data/ is absent
    dist_dir2 = tmp_path / "dist_case2"
    exe_path2 = dist_dir2 / "StarTavernAdjutant.exe"
    internal_data = dist_dir2 / "_internal" / "data"
    internal_data.mkdir(parents=True)
    (internal_data / "roi_profiles.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(sys, "executable", str(exe_path2))
    monkeypatch.setattr(sys, "_MEIPASS", str(dist_dir2 / "_internal"), raising=False)

    assert resolve_data_dir() == internal_data


def test_windows_packaging_artifacts_exist() -> None:
    expected = [
        ROOT_DIR / "installer" / "app_icon.png",
        ROOT_DIR / "installer" / "app_icon.ico",
        ROOT_DIR / "installer" / "launcher_entry.py",
        ROOT_DIR / "installer" / "build.spec",
        ROOT_DIR / "installer" / "setup.iss",
        ROOT_DIR / "installer" / "build_windows.bat",
        ROOT_DIR / ".github" / "workflows" / "build-windows.yml",
    ]
    for path in expected:
        assert path.is_file(), f"Missing packaging artifact: {path}"
        assert path.stat().st_size > 0

    bat_text = (ROOT_DIR / "installer" / "build_windows.bat").read_text(encoding="utf-8")
    assert "UV_PYTHON_INSTALL_DIR" in bat_text
    assert "uv-x86_64-pc-windows-msvc.zip" in bat_text


def test_validate_data_survives_cp1252_console() -> None:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "cp1252"
    proc = subprocess.run(
        [sys.executable, str(ROOT_DIR / "scripts" / "validate_data.py")],
        env=env,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
