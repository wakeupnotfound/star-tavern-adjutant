"""StarCraft II window detection and client-area geometry tracking."""

from __future__ import annotations

import os
import sys
from typing import Optional, Set

import psutil

from src.core.platform import WindowGeometry, WindowTrackerBase


class MockWindowTracker(WindowTrackerBase):
    """Cross-platform mock tracker for macOS development and offline replay tests."""

    def __init__(
        self,
        width: int = 2560,
        height: int = 1440,
        left: int = 0,
        top: int = 0,
        dpi_scale: float = 1.0,
        running: bool = True,
        focused: bool = True,
        minimized: bool = False,
    ) -> None:
        self.width = width
        self.height = height
        self.left = left
        self.top = top
        self.dpi_scale = dpi_scale
        self.running = running
        self.focused = focused
        self.minimized = minimized

    def is_game_running(self) -> bool:
        return self.running

    def get_window_geometry(self) -> WindowGeometry:
        if not self.running or self.minimized or self.width <= 0 or self.height <= 0:
            return WindowGeometry(
                left=self.left,
                top=self.top,
                width=max(0, self.width),
                height=max(0, self.height),
                dpi_scale=self.dpi_scale,
                is_focused=self.focused,
                is_minimized=self.minimized,
                is_valid=False,
            )
        return WindowGeometry(
            left=self.left,
            top=self.top,
            width=self.width,
            height=self.height,
            dpi_scale=self.dpi_scale,
            is_focused=self.focused,
            is_minimized=self.minimized,
            is_valid=True,
        )


class Win32WindowTracker(WindowTrackerBase):
    """Windows API tracker for SC2_x64.exe / SC2.exe client rectangle and DPI."""

    TARGET_EXECUTABLES = {"sc2_x64.exe", "sc2.exe"}

    def __init__(self) -> None:
        self._is_windows = sys.platform == "win32"

    def _find_sc2_pids(self) -> Set[int]:
        pids: Set[int] = set()
        for proc in psutil.process_iter(["pid", "name"]):
            try:
                name = (proc.info.get("name") or "").lower()
                if name in self.TARGET_EXECUTABLES:
                    pids.add(int(proc.info["pid"]))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return pids

    def is_game_running(self) -> bool:
        if not self._is_windows:
            return False
        return bool(self._find_sc2_pids())

    def get_window_geometry(self) -> WindowGeometry:
        invalid = WindowGeometry(
            left=0,
            top=0,
            width=0,
            height=0,
            dpi_scale=1.0,
            is_focused=False,
            is_minimized=False,
            is_valid=False,
        )
        if not self._is_windows:
            return invalid

        pids = self._find_sc2_pids()
        if not pids:
            return invalid

        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        found_hwnd: Optional[int] = None

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def _enum_cb(hwnd: int, _lparam: int) -> bool:
            nonlocal found_hwnd
            if not user32.IsWindowVisible(hwnd):
                return True
            pid = wintypes.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            if pid.value not in pids:
                return True
            rect = wintypes.RECT()
            if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
                return True
            if (rect.right - rect.left) >= 640 and (rect.bottom - rect.top) >= 360:
                found_hwnd = hwnd
                return False
            return True

        user32.EnumWindows(_enum_cb, 0)
        if found_hwnd is None:
            return invalid

        is_minimized = bool(user32.IsIconic(found_hwnd))
        if is_minimized:
            return invalid.model_copy(update={"is_minimized": True})

        rect = wintypes.RECT()
        if not user32.GetClientRect(found_hwnd, ctypes.byref(rect)):
            return invalid

        pt = wintypes.POINT(0, 0)
        if not user32.ClientToScreen(found_hwnd, ctypes.byref(pt)):
            return invalid

        width = int(rect.right - rect.left)
        height = int(rect.bottom - rect.top)
        if width <= 0 or height <= 0:
            return invalid

        dpi_scale = 1.0
        try:
            dpi = user32.GetDpiForWindow(found_hwnd)
            if dpi > 0:
                dpi_scale = round(dpi / 96.0, 3)
        except AttributeError:
            dpi_scale = 1.0

        fg_hwnd = user32.GetForegroundWindow()
        fg_pid = wintypes.DWORD()
        if fg_hwnd:
            user32.GetWindowThreadProcessId(fg_hwnd, ctypes.byref(fg_pid))
        is_focused = (fg_hwnd == found_hwnd) or (fg_pid.value == os.getpid())

        return WindowGeometry(
            left=int(pt.x),
            top=int(pt.y),
            width=width,
            height=height,
            dpi_scale=dpi_scale,
            is_focused=is_focused,
            is_minimized=False,
            is_valid=True,
        )
