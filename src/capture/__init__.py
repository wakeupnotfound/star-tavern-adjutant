"""Screen capture implementations and frame-difference gating."""

from src.capture.frame_diff import FrameChangeDetector
from src.capture.replay_capturer import ReplayImageCapturer
from src.capture.win_capturer import WindowsScreenCapturer

__all__ = [
    "FrameChangeDetector",
    "ReplayImageCapturer",
    "WindowsScreenCapturer",
]
