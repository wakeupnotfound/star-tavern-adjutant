"""Pydantic data models for static game data and runtime advisor state."""

from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel, Field, model_validator


class Race(str, Enum):
    TERRAN = "Terran"
    PROTOSS = "Protoss"
    ZERG = "Zerg"
    NEUTRAL = "Neutral"


class GamePhase(str, Enum):
    UNKNOWN = "UNKNOWN"
    LOBBY = "LOBBY"
    HERO_SELECT = "HERO_SELECT"
    TAVERN_PREP = "TAVERN_PREP"
    COMBAT = "COMBAT"
    GAME_OVER = "GAME_OVER"


class HighlightLevel(str, Enum):
    NONE = "NONE"
    BLUE = "BLUE"
    GREEN = "GREEN"
    GOLD = "GOLD"


class AnnotationKind(str, Enum):
    SHOP_CARD = "SHOP_CARD"
    SHOP_BADGE = "SHOP_BADGE"
    MODAL_CHOICE = "MODAL_CHOICE"
    UPGRADE_CHOICE = "UPGRADE_CHOICE"
    ALLIANCE_ACTION = "ALLIANCE_ACTION"
    HERO_PICK = "HERO_PICK"
    DEPLOY_SLOT = "DEPLOY_SLOT"
    ACTION_HINT = "ACTION_HINT"


class Card(BaseModel):
    id: str
    name_zh: str
    name_en: str
    aliases: List[str] = Field(default_factory=list)
    tier: int = Field(ge=1, le=6)
    race: Race
    pack: str = "核心"
    pool_count: Optional[int] = Field(default=None, ge=1)
    tags: List[str] = Field(default_factory=list)
    mechanic_hint: str = ""
    template_path: str = ""


class CardCatalog(BaseModel):
    schema_version: str = "1.0.0"
    server: str = "CN"
    language: str = "zh-CN"
    map_version: str = ""
    pool_size_by_tier: Dict[str, int]
    cards: List[Card]


class Hero(BaseModel):
    id: str
    name_zh: str
    power_desc: str = ""
    comp_affinities: Dict[str, float] = Field(default_factory=dict)
    template_path: str = ""


class HeroCatalog(BaseModel):
    schema_version: str = "1.0.0"
    server: str = "CN"
    language: str = "zh-CN"
    heroes: List[Hero]


class CompCoreCard(BaseModel):
    card_id: str
    min_count: int = Field(default=1, ge=1)
    priority: int = Field(default=5, ge=1, le=10)


class EntryOrderStep(BaseModel):
    slot: int = Field(ge=1)
    role: str
    reason: str


class Comp(BaseModel):
    id: str
    name: str
    race: Race
    difficulty: str = "中"
    power_spike_tier: int = Field(default=4, ge=1, le=6)
    synergy_tags: List[str] = Field(default_factory=list)
    core_cards: List[CompCoreCard]
    transition_cards: List[str] = Field(default_factory=list)
    flex_cards: List[str] = Field(default_factory=list)
    entry_order_advice: List[EntryOrderStep] = Field(default_factory=list)
    tips: str = ""


class CompCatalog(BaseModel):
    schema_version: str = "1.0.0"
    server: str = "CN"
    language: str = "zh-CN"
    comps: List[Comp]


class NormalizedRect(BaseModel):
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    w: float = Field(gt=0.0, le=1.0)
    h: float = Field(gt=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> "NormalizedRect":
        if self.x + self.w > 1.001:
            raise ValueError(f"NormalizedRect x+w exceeds 1.0: {self.x} + {self.w}")
        if self.y + self.h > 1.001:
            raise ValueError(f"NormalizedRect y+h exceeds 1.0: {self.y} + {self.h}")
        return self


class RoiProfile(BaseModel):
    name: str
    aspect_ratio: str = "16:9"
    reference_resolution: Tuple[int, int] = (2560, 1440)
    offset_x: int = 0
    offset_y: int = 0
    anchors: Dict[str, NormalizedRect] = Field(default_factory=dict)
    hud_fields: Dict[str, NormalizedRect] = Field(default_factory=dict)
    shop_slots: List[NormalizedRect] = Field(default_factory=list)
    player_board_slots: List[NormalizedRect] = Field(default_factory=list)
    player_hand_slots: List[NormalizedRect] = Field(default_factory=list)
    opponent_board_slots: List[NormalizedRect] = Field(default_factory=list)


class ResolutionPreset(BaseModel):
    base_profile: str = "16_9_base"
    offset_x: int = 0
    offset_y: int = 0


class RoiProfileBundle(BaseModel):
    schema_version: str = "1.0.0"
    calibrated: bool = False
    calibration_note: str = ""
    default_profile: str = "16_9_base"
    profiles: Dict[str, RoiProfile]
    resolution_presets: Dict[str, ResolutionPreset] = Field(default_factory=dict)


class PixelRect(BaseModel):
    x: int
    y: int
    width: int = Field(gt=0)
    height: int = Field(gt=0)


class DetectedCard(BaseModel):
    card_id: str
    is_golden: bool = False
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    slot_index: int = Field(default=0, ge=0)


class OpponentSnapshot(BaseModel):
    opponent_id: str
    alive: bool = True
    board_cards: List[DetectedCard] = Field(default_factory=list)


class BoardSnapshot(BaseModel):
    phase: GamePhase = GamePhase.TAVERN_PREP
    round_num: int = Field(default=1, ge=1)
    tavern_tier: int = Field(default=1, ge=1, le=6)
    minerals: int = Field(default=0, ge=0)
    gas: int = Field(default=0, ge=0)
    hero_id: Optional[str] = None
    shop_cards: List[DetectedCard] = Field(default_factory=list)
    self_board: List[DetectedCard] = Field(default_factory=list)
    self_hand: List[DetectedCard] = Field(default_factory=list)
    opponents: List[OpponentSnapshot] = Field(default_factory=list)
    board_race_counts: Dict[Race, int] = Field(default_factory=dict)


class CardPoolStatus(BaseModel):
    card_id: str
    card_name: str
    tier: int
    total_count: int
    observed_used: int
    remaining_estimate: int
    single_roll_prob: float = Field(ge=0.0, le=1.0)


class CompRecommendation(BaseModel):
    comp_id: str
    comp_name: str
    race: Race
    match_score: float = Field(ge=0.0, le=100.0)
    is_locked: bool = False
    owned_core: List[str] = Field(default_factory=list)
    missing_core: List[str] = Field(default_factory=list)
    recommended_transitions: List[str] = Field(default_factory=list)
    entry_order_advice: List[EntryOrderStep] = Field(default_factory=list)
    tips: str = ""


class ShopHighlight(BaseModel):
    slot_index: int
    card_id: str
    card_name: str
    level: HighlightLevel
    badge_text: str = ""
    score: float = 0.0
    reason: str = ""


class OverlayAnnotation(BaseModel):
    kind: AnnotationKind
    rect: PixelRect
    level: HighlightLevel
    title_badge: str
    subtitle: str = ""
    rank: Optional[int] = None
    score: float = 0.0
    is_warning: bool = False


class ChoiceItem(BaseModel):
    id: str
    name_zh: str
    aliases: List[str] = Field(default_factory=list)
    keywords: List[str] = Field(default_factory=list)
    base_score: float = 70.0
    race_bonuses: Dict[str, float] = Field(default_factory=dict)
    tags: List[str] = Field(default_factory=list)
    summary: str = ""
    warning_races: List[str] = Field(default_factory=list)


class ChoiceCatalog(BaseModel):
    schema_version: str = "1.0.0"
    server: str = "CN"
    language: str = "zh-CN"
    upgrades: List[ChoiceItem] = Field(default_factory=list)
    alliances: List[ChoiceItem] = Field(default_factory=list)
    hero_tiers: Dict[str, Dict[str, str]] = Field(default_factory=dict)


class OpponentIntelSummary(BaseModel):
    opponent_id: str
    name: str
    alive: bool = True
    dominant_race: Optional[Race] = None
    known_cards: List[str] = Field(default_factory=list)
    last_power: int = 0


class OverlayState(BaseModel):
    phase: GamePhase
    tavern_tier: int
    hero_id: Optional[str] = None
    locked_comp_id: Optional[str] = None
    top_comps: List[CompRecommendation] = Field(default_factory=list)
    all_comps: List[CompRecommendation] = Field(default_factory=list)
    pool_watchlist: List[CardPoolStatus] = Field(default_factory=list)
    shop_highlights: List[ShopHighlight] = Field(default_factory=list)
    annotations: List[OverlayAnnotation] = Field(default_factory=list)
    highlight_rects: Dict[int, PixelRect] = Field(default_factory=dict)
    detected_badges_summary: List[str] = Field(default_factory=list)
    current_lineup_summary: str = ""
    upgrade_cost: Optional[int] = None
    should_upgrade_now: bool = False
    upgrade_advice: str = ""
    recommended_buy_items: List[str] = Field(default_factory=list)
    preferred_race: Optional[Race] = None
    unknown_cards_count: int = 0
    sc2_api_connected: bool = False
    alive_players_count: int = 0
    scouting_opponent_id: Optional[str] = None
    combat_matchup_summary: str = ""
    opponent_summaries: List[OpponentIntelSummary] = Field(default_factory=list)
    active_panel_title: Optional[str] = None
    active_modal_kind: Optional[str] = None
    parse_latency_ms: float = 0.0
    minerals: int = 0
    minerals_max: int = 0
    gas: int = 0
    gas_max: int = 0
    round_num: int = 1
    combat_power: int = 0
