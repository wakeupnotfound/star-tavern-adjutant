"""Dual-engine computer vision pipeline for StarCraft Tavern."""

from src.vision.badge_detector import BadgeDetector
from src.vision.hud_reader import HudReader
from src.vision.models import (
    DetectedBadge,
    DetectedPanel,
    HudReadout,
    PanelKind,
    VisionFrameResult,
)
from src.vision.ocr_engine import LocalOcrEngine
from src.vision.panel_detector import PanelDetector
from src.vision.phase_detector import PhaseDetector
from src.vision.pipeline import VisionPipeline
from src.vision.smoother import TemporalSmoother

__all__ = [
    "BadgeDetector",
    "DetectedBadge",
    "DetectedPanel",
    "HudReader",
    "HudReadout",
    "LocalOcrEngine",
    "PanelDetector",
    "PanelKind",
    "PhaseDetector",
    "TemporalSmoother",
    "VisionFrameResult",
    "VisionPipeline",
]
