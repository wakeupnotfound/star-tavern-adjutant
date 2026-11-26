"""Data models for the dual-engine computer vision pipeline."""

from __future__ import annotations

from enum import Enum
from typing import List, Literal, Optional

from pydantic import BaseModel, Field

from src.core.models import BoardSnapshot, GamePhase, PixelRect, Race


class PanelKind(str, Enum):
    SHOP_DETAIL = "SHOP_DETAIL"
    BOARD_DETAIL = "BOARD_DETAIL"
    TRIPLE_MODAL = "TRIPLE_MODAL"
    MUTATION_MODAL = "MUTATION_MODAL"
    UPGRADE_MODAL = "UPGRADE_MODAL"
    ALLIANCE_MODAL = "ALLIANCE_MODAL"
    UNKNOWN = "UNKNOWN"


class DetectedBadge(BaseModel):
    row: Literal["shop", "board"]
    slot_index: int = Field(ge=0)
    center_x: int
    center_y: int
    badge_rect: PixelRect
    card_rect: PixelRect
    race: Race
    tier: int = Field(ge=1, le=6)
    is_golden: bool = False
    confidence: float = Field(ge=0.0, le=1.0)
    card_id: Optional[str] = None
    card_name: Optional[str] = None


class DetectedPanel(BaseModel):
    kind: PanelKind = PanelKind.UNKNOWN
    rect: PixelRect
    is_golden: bool = False
    raw_title: str = ""
    raw_desc: str = ""
    card_id: Optional[str] = None
    card_name: Optional[str] = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class HudReadout(BaseModel):
    tavern_tier: int = Field(default=1, ge=1, le=6)
    upgrade_cost: Optional[int] = None
    round_num: int = Field(default=1, ge=1)
    minerals: int = Field(default=0, ge=0)
    minerals_max: int = Field(default=0, ge=0)
    gas: int = Field(default=0, ge=0)
    gas_max: int = Field(default=0, ge=0)
    combat_power: int = Field(default=0, ge=0)
    combat_self_power: int = Field(default=0, ge=0)
    combat_opp_power: int = Field(default=0, ge=0)
    timer_text: str = ""
    hero_name: Optional[str] = None
    deploy_card_name: Optional[str] = None


class VisionFrameResult(BaseModel):
    phase: GamePhase
    hud: HudReadout
    shop_badges: List[DetectedBadge] = Field(default_factory=list)
    board_badges: List[DetectedBadge] = Field(default_factory=list)
    panels: List[DetectedPanel] = Field(default_factory=list)
    active_hero_slot_index: Optional[int] = None
    active_hero_rect: Optional[PixelRect] = None
    deploy_slot_rects: List[PixelRect] = Field(default_factory=list)
    latency_ms: float = 0.0
    snapshot: BoardSnapshot
