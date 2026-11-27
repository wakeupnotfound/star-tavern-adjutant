"""Windows click-through styles and conflict-free global hotkey management."""

from __future__ import annotations

import logging
import os
import sys
from typing import Callable, Dict, Optional

logger = logging.getLogger(__name__)

# Avoid StarCraft Tavern's in-game F5/F7/F8, SC2's F10/F11/F12, and common Ctrl+Shift+R shortcuts.
DEFAULT_HOTKEYS: Dict[str, str] = {
    "toggle_visible": "Ctrl+Shift+H",
    "toggle_interactive": "Ctrl+Shift+I",
    "force_recalibrate": "Ctrl+Alt+K",
}


def apply_win32_click_through(hwnd: int, click_through: bool) -> bool:
    """Apply or remove WS_EX_TRANSPARENT on a Win32 HWND. Returns False off Windows or offscreen."""
    if (
        sys.platform != "win32"
        or not hwnd
        or os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen"
    ):
        return False

    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        hwnd_arg = wintypes.HWND(hwnd)
        user32.IsWindow.argtypes = [wintypes.HWND]
        user32.IsWindow.restype = wintypes.BOOL
        if not user32.IsWindow(hwnd_arg):
            return False

        gwl_exstyle = -20
        ws_ex_layered = 0x00080000
        ws_ex_transparent = 0x00000020
        ws_ex_noactivate = 0x08000000
        swp_nomove = 0x0002
        swp_nosize = 0x0001
        swp_nozorder = 0x0004
        swp_framechanged = 0x0020

        get_style = getattr(user32, "GetWindowLongPtrW", user32.GetWindowLongW)
        set_style = getattr(user32, "SetWindowLongPtrW", user32.SetWindowLongW)
        get_style.argtypes = [wintypes.HWND, ctypes.c_int]
        get_style.restype = ctypes.c_ssize_t
        set_style.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
        set_style.restype = ctypes.c_ssize_t

        user32.SetWindowPos.argtypes = [
            wintypes.HWND,
            wintypes.HWND,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            wintypes.UINT,
        ]
        user32.SetWindowPos.restype = wintypes.BOOL

        style = int(get_style(hwnd_arg, gwl_exstyle))
        style |= ws_ex_layered | ws_ex_noactivate
        if click_through:
            style |= ws_ex_transparent
        else:
            style &= ~ws_ex_transparent

        set_style(hwnd_arg, gwl_exstyle, style)
        user32.SetWindowPos(
            hwnd_arg,
            None,
            0,
            0,
            0,
            0,
            swp_nomove | swp_nosize | swp_nozorder | swp_framechanged,
        )
        return True
    except Exception as exc:
        logger.debug("apply_win32_click_through failed: %s", exc)
        return False


def apply_win32_exclude_from_capture(hwnd: int, exclude: bool = True) -> bool:
    """Hide our overlay HWND from screen capture (WDA_EXCLUDEFROMCAPTURE) while keeping it visible to the user."""
    if (
        sys.platform != "win32"
        or not hwnd
        or os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen"
    ):
        return False

    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        hwnd_arg = wintypes.HWND(hwnd)
        user32.IsWindow.argtypes = [wintypes.HWND]
        user32.IsWindow.restype = wintypes.BOOL
        if not user32.IsWindow(hwnd_arg):
            return False

        wda_exclude_from_capture = 0x00000011
        wda_none = 0x00000000
        user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
        user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
        ok = bool(
            user32.SetWindowDisplayAffinity(
                hwnd_arg,
                wintypes.DWORD(wda_exclude_from_capture if exclude else wda_none),
            )
        )
        return ok
    except Exception as exc:
        logger.debug("apply_win32_exclude_from_capture failed: %s", exc)
        return False


def _to_pynput_combo(human_combo: str) -> str:
    parts = [part.strip().lower() for part in human_combo.split("+") if part.strip()]
    mapped = []
    for part in parts:
        if part in {"ctrl", "control"}:
            mapped.append("<ctrl>")
        elif part == "shift":
            mapped.append("<shift>")
        elif part == "alt":
            mapped.append("<alt>")
        elif len(part) > 1:
            mapped.append(f"<{part}>")
        else:
            mapped.append(part)
    return "+".join(mapped)


class GlobalHotkeyManager:
    """Optional background global hotkey listener using pynput."""

    def __init__(
        self,
        callbacks: Dict[str, Callable[[], None]],
        hotkeys: Optional[Dict[str, str]] = None,
    ) -> None:
        self.callbacks = callbacks
        self.hotkeys = hotkeys or dict(DEFAULT_HOTKEYS)
        self._listener = None
        self.active = False

    def start(self) -> bool:
        if self._listener is not None:
            return True
        try:
            from pynput import keyboard  # type: ignore

            mapping = {}
            for action, cb in self.callbacks.items():
                combo = self.hotkeys.get(action)
                if combo:
                    mapping[_to_pynput_combo(combo)] = cb
            if not mapping:
                return False
            self._listener = keyboard.GlobalHotKeys(mapping)
            self._listener.start()
            self.active = True
            return True
        except Exception as exc:
            logger.debug("GlobalHotkeyManager unavailable: %s", exc)
            self._listener = None
            self.active = False
            return False

    def stop(self) -> None:
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None
        self.active = False
