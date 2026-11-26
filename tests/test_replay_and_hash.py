"""Tests for ReplayImageCapturer, FrameChangeDetector, and MockWindowTracker."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.capture.frame_diff import FrameChangeDetector
from src.capture.replay_capturer import ReplayImageCapturer
from src.detector.win_tracker import MockWindowTracker


def test_replay_capturer_and_dhash_gating(tmp_path: Path) -> None:
    img_a = np.zeros((360, 640, 3), dtype=np.uint8)
    cv2.rectangle(img_a, (40, 40), (200, 200), (255, 255, 255), -1)

    img_b = np.zeros((360, 640, 3), dtype=np.uint8)
    cv2.circle(img_b, (480, 220), 90, (0, 255, 0), -1)

    path_a = tmp_path / "frame_a.png"
    path_b = tmp_path / "frame_b.png"
    cv2.imwrite(str(path_a), img_a)
    cv2.imwrite(str(path_b), img_b)

    tracker = MockWindowTracker(width=2560, height=1440)
    geom = tracker.get_window_geometry()
    assert tracker.is_game_running() is True
    assert geom.is_valid is True
    assert (geom.width, geom.height) == (2560, 1440)

    capturer = ReplayImageCapturer([path_a, path_a, path_b], loop=False)
    diff = FrameChangeDetector(threshold=4)

    f1 = capturer.capture_client_area(geom)
    f2 = capturer.capture_client_area(geom)
    f3 = capturer.capture_client_area(geom)
    f4 = capturer.capture_client_area(geom)

    assert f1 is not None and f1.shape == (1440, 2560, 3)
    assert f2 is not None
    assert f3 is not None
    assert f4 is None

    assert diff.has_changed(f1) is True
    assert diff.has_changed(f2) is False  # Identical frame skipped.
    assert diff.has_changed(f3) is True   # Distinct frame processed.
