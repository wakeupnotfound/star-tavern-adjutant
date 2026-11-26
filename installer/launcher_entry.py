"""PyInstaller frozen entry point for StarTavern Adjutant (Windows GUI)."""

from __future__ import annotations

import sys


def _enable_windows_dpi_awareness() -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes

        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            import ctypes

            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def main() -> int:
    _enable_windows_dpi_awareness()
    from src.app import main as app_main

    argv = sys.argv[1:] if len(sys.argv) > 1 else ["--mode", "launcher"]
    return app_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
