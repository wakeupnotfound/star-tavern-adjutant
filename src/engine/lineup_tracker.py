"""Match-persistent lineup tracker retaining hero, board races, and confirmed cards across occlusions."""

from __future__ import annotations

from typing import Dict, List, Optional

from src.core.config import GameDataRepository
from src.core.models import BoardSnapshot, DetectedCard, GamePhase, Race
from src.vision.models import PanelKind, VisionFrameResult

_RACE_ZH: Dict[Race, str] = {
    Race.PROTOSS: "神族",
    Race.TERRAN: "人族",
    Race.ZERG: "虫族",
    Race.NEUTRAL: "中立",
}

_OCCLUDING_MODALS = {
    PanelKind.TRIPLE_MODAL,
    PanelKind.MUTATION_MODAL,
    PanelKind.UPGRADE_MODAL,
    PanelKind.ALLIANCE_MODAL,
}


_MODE_TEXT_STOPWORDS = ("作战", "模式", "沙盒", "单人", "自定义", "兵种", "选择", "娱乐")


def _looks_like_hero_name(text: str) -> bool:
    cleaned = text.strip()
    if not cleaned or len(cleaned) > 6:
        return False
    return not any(tok in cleaned for tok in _MODE_TEXT_STOPWORDS)


class MatchLineupTracker:
    """Remembers the player's current match lineup even when 2D choice modals obscure the board."""

    def __init__(self, repo: GameDataRepository) -> None:
        self.repo = repo
        self.hero_id: Optional[str] = None
        self.hero_name: Optional[str] = None
        self.preferred_race: Optional[Race] = None
        self.confirmed_cards: Dict[str, DetectedCard] = {}
        self.board_race_counts: Dict[Race, int] = {}
        self.board_badge_total: int = 0
        self.golden_badge_total: int = 0
        self.max_round_seen: int = 0
        self._tick: int = 0
        self._card_last_seen: Dict[str, int] = {}
        self._absent_card_streak: Dict[str, int] = {}
        self._empty_board_streak: int = 0
        self._absent_race_streak: Dict[Race, int] = {}
        self._last_phase: GamePhase = GamePhase.UNKNOWN

    def set_preferred_race(self, race: Optional[Race]) -> None:
        self.preferred_race = race

    def reset(self) -> None:
        self.hero_id = None
        self.hero_name = None
        self.preferred_race = None
        self.confirmed_cards.clear()
        self.board_race_counts.clear()
        self.board_badge_total = 0
        self.golden_badge_total = 0
        self.max_round_seen = 0
        self._tick = 0
        self._card_last_seen.clear()
        self._absent_card_streak.clear()
        self._empty_board_streak = 0
        self._absent_race_streak.clear()
        self._last_phase = GamePhase.UNKNOWN

    def _record_confirmed_card(self, card_id: str, is_golden: bool = False, confidence: float = 0.9) -> None:
        if card_id not in self.repo.cards_by_id:
            return
        self._card_last_seen[card_id] = self._tick
        self._absent_card_streak[card_id] = 0
        existing = self.confirmed_cards.get(card_id)
        if existing is None:
            self.confirmed_cards[card_id] = DetectedCard(
                card_id=card_id,
                is_golden=is_golden,
                confidence=confidence,
                slot_index=len(self.confirmed_cards),
            )
        else:
            self.confirmed_cards[card_id] = existing.model_copy(
                update={
                    "is_golden": existing.is_golden or is_golden,
                    "confidence": max(existing.confidence, confidence),
                }
            )

    def update_and_enrich(self, result: VisionFrameResult) -> VisionFrameResult:
        phase = result.phase
        snap = result.snapshot

        # Detect new match transitions automatically.
        if phase == GamePhase.GAME_OVER:
            self.reset()
            self._last_phase = phase
            return result
        if phase == GamePhase.HERO_SELECT and self.max_round_seen >= 2:
            self.reset()
        elif (
            phase == GamePhase.TAVERN_PREP
            and snap.round_num == 1
            and self.max_round_seen >= 3
        ):
            self.reset()

        self._last_phase = phase

        if phase == GamePhase.HERO_SELECT:
            if snap.hero_id:
                self.hero_id = snap.hero_id
                hero = self.repo.heroes_by_id.get(snap.hero_id)
                self.hero_name = hero.name_zh if hero else result.hud.hero_name
            elif result.hud.hero_name and not self.hero_name and _looks_like_hero_name(result.hud.hero_name):
                self.hero_name = result.hud.hero_name
            enriched_snap = snap.model_copy(
                update={
                    "hero_id": snap.hero_id or self.hero_id,
                }
            )
            return result.model_copy(update={"snapshot": enriched_snap})

        if phase != GamePhase.TAVERN_PREP:
            if self.hero_id or self.confirmed_cards or self.board_race_counts:
                merged_races = dict(self.board_race_counts)
                for r, cnt in snap.board_race_counts.items():
                    merged_races[r] = max(merged_races.get(r, 0), cnt)
                enriched_snap = snap.model_copy(
                    update={
                        "hero_id": snap.hero_id or self.hero_id,
                        "self_board": list(snap.self_board) or list(self.confirmed_cards.values()),
                        "board_race_counts": merged_races,
                    }
                )
                return result.model_copy(update={"snapshot": enriched_snap})
            return result

        self.max_round_seen = max(self.max_round_seen, snap.round_num)
        if snap.hero_id:
            self.hero_id = snap.hero_id
            hero = self.repo.heroes_by_id.get(snap.hero_id)
            if hero:
                self.hero_name = hero.name_zh

        # Learn confirmed player cards from BOARD_DETAIL hover popups and deploy banners.
        for panel in result.panels:
            if panel.kind == PanelKind.BOARD_DETAIL and panel.card_id:
                self._record_confirmed_card(
                    panel.card_id,
                    is_golden=panel.is_golden,
                    confidence=max(0.75, panel.confidence),
                )
        for item in snap.self_board:
            self._record_confirmed_card(item.card_id, is_golden=item.is_golden, confidence=item.confidence)
        for item in snap.self_hand:
            # Card in deploy banner was just bought for player's board.
            self._record_confirmed_card(item.card_id, is_golden=item.is_golden, confidence=item.confidence)

        is_occluded = bool(result.panels and result.panels[0].kind in _OCCLUDING_MODALS)

        if not is_occluded:
            self._tick += 1
            # Refresh live board races when view is unobstructed.
            if result.board_badges or snap.board_race_counts:
                self._empty_board_streak = 0
                updated_races: Dict[Race, int] = {}
                for r, cnt in snap.board_race_counts.items():
                    if cnt > 0:
                        updated_races[r] = cnt
                self.board_race_counts = updated_races
                self.board_badge_total = len(result.board_badges)
                self.golden_badge_total = sum(1 for b in result.board_badges if b.is_golden)

                # Prune confirmed cards whose race is consistently absent from live unobstructed board badges.
                if result.board_badges:
                    present_races = {
                        c_card.race
                        for cid in self.confirmed_cards
                        if (c_card := self.repo.cards_by_id.get(cid)) is not None
                    }
                    for r in present_races:
                        if r == Race.NEUTRAL:
                            continue
                        if updated_races.get(r, 0) == 0:
                            self._absent_race_streak[r] = self._absent_race_streak.get(r, 0) + 1
                            if self._absent_race_streak[r] >= 3:
                                to_drop = [
                                    cid
                                    for cid in self.confirmed_cards
                                    if (cd := self.repo.cards_by_id.get(cid)) is not None
                                    and cd.race == r
                                ]
                                for cid in to_drop:
                                    self.confirmed_cards.pop(cid, None)
                                    self._absent_card_streak.pop(cid, None)
                                    self._card_last_seen.pop(cid, None)
                                self._absent_race_streak[r] = 0
                        else:
                            self._absent_race_streak[r] = 0

                    # Per-card (race, tier) eviction when unobstructed & no popup covers board badges.
                    if not result.panels:
                        live_sigs = {(b.race, b.tier) for b in result.board_badges}
                        for cid in list(self.confirmed_cards.keys()):
                            card = self.repo.cards_by_id.get(cid)
                            if card is None:
                                continue
                            if (card.race, card.tier) in live_sigs:
                                self._absent_card_streak[cid] = 0
                                self._card_last_seen[cid] = self._tick
                            else:
                                streak = self._absent_card_streak.get(cid, 0) + 1
                                self._absent_card_streak[cid] = streak
                                if streak >= 10:
                                    self.confirmed_cards.pop(cid, None)
                                    self._absent_card_streak.pop(cid, None)
                                    self._card_last_seen.pop(cid, None)
            elif not result.panels and not result.deploy_slot_rects:
                self._empty_board_streak += 1
                if self._empty_board_streak >= 4:
                    self.confirmed_cards.clear()
                    self.board_race_counts.clear()
                    self._absent_race_streak.clear()
                    self._absent_card_streak.clear()
                    self._card_last_seen.clear()
                    self.board_badge_total = 0
                    self.golden_badge_total = 0
            else:
                self._empty_board_streak = 0
        else:
            # Under an occluding choice modal, keep remembered unoccluded counts and merge any visible side badges.
            for r, cnt in snap.board_race_counts.items():
                if cnt > self.board_race_counts.get(r, 0):
                    self.board_race_counts[r] = cnt

        # Enforce 7-slot hard cap so sold units cannot accumulate indefinitely.
        while len(self.confirmed_cards) > 7:
            drop_cid = max(
                self.confirmed_cards.keys(),
                key=lambda cid: (
                    self._absent_card_streak.get(cid, 0),
                    -self._card_last_seen.get(cid, 0),
                    -(self.repo.cards_by_id[cid].tier if cid in self.repo.cards_by_id else 6),
                ),
            )
            self.confirmed_cards.pop(drop_cid, None)
            self._absent_card_streak.pop(drop_cid, None)
            self._card_last_seen.pop(drop_cid, None)

        # Merge confirmed cards' races as floor ONLY when modal-occluded or no live board badges detected,
        # so sold stale cards cannot inflate an absent race above the player's live board race.
        confirmed_race_floor: Dict[Race, int] = {}
        for c in self.confirmed_cards.values():
            card = self.repo.cards_by_id.get(c.card_id)
            if card is not None:
                confirmed_race_floor[card.race] = confirmed_race_floor.get(card.race, 0) + (
                    3 if c.is_golden else 1
                )

        merged_races = dict(self.board_race_counts)
        for r, cnt in snap.board_race_counts.items():
            merged_races[r] = max(merged_races.get(r, 0), cnt)
        allow_floor = is_occluded or not result.board_badges
        for r, cnt in confirmed_race_floor.items():
            if allow_floor or merged_races.get(r, 0) > 0:
                merged_races[r] = max(merged_races.get(r, 0), cnt)

        # Merge self_board cleanly without losing current frame's items or double-counting self_hand.
        merged_board: List[DetectedCard] = list(snap.self_board)
        present_ids = {c.card_id for c in merged_board} | {c.card_id for c in snap.self_hand}
        for cid, cached_card in self.confirmed_cards.items():
            if cid not in present_ids:
                merged_board.append(
                    cached_card.model_copy(update={"slot_index": len(merged_board)})
                )

        enriched_snap = snap.model_copy(
            update={
                "hero_id": snap.hero_id or self.hero_id,
                "self_board": merged_board,
                "board_race_counts": merged_races,
            }
        )
        return result.model_copy(update={"snapshot": enriched_snap})

    def build_preserved_snapshot(self, result: VisionFrameResult) -> VisionFrameResult:
        """Preserve the player's own board/races untouched while scouting an opponent's camera."""
        snap = result.snapshot
        merged_races = dict(self.board_race_counts)
        for c in self.confirmed_cards.values():
            card = self.repo.cards_by_id.get(c.card_id)
            if card is not None:
                merged_races[card.race] = max(
                    merged_races.get(card.race, 0),
                    3 if c.is_golden else 1,
                )
        enriched_snap = snap.model_copy(
            update={
                "hero_id": self.hero_id or snap.hero_id,
                "self_board": list(self.confirmed_cards.values()),
                "board_race_counts": merged_races,
            }
        )
        return result.model_copy(update={"snapshot": enriched_snap})

    def format_summary(self) -> str:
        parts: List[str] = []
        if self.hero_id and self.hero_id in self.repo.heroes_by_id:
            parts.append(f"指挥官：{self.repo.heroes_by_id[self.hero_id].name_zh}")
        elif self.hero_name:
            parts.append(f"指挥官：{self.hero_name}")

        race_items = [
            (r, cnt)
            for r, cnt in self.board_race_counts.items()
            if cnt > 0 and r != Race.NEUTRAL
        ]
        if not race_items:
            race_items = [(r, cnt) for r, cnt in self.board_race_counts.items() if cnt > 0]
        race_items.sort(key=lambda kv: kv[1], reverse=True)

        if race_items:
            race_desc = " / ".join(f"{_RACE_ZH.get(r, r.value)}×{cnt}" for r, cnt in race_items[:2])
            if self.golden_badge_total > 0:
                race_desc += f" ({self.golden_badge_total}金)"
            parts.append(f"主力：{race_desc}")

        if self.confirmed_cards:
            names: List[str] = []
            for item in list(self.confirmed_cards.values())[:7]:
                card = self.repo.cards_by_id.get(item.card_id)
                if card:
                    names.append(f"{card.name_zh}{'★' if item.is_golden else ''}")
            if names:
                suffix = "…" if len(self.confirmed_cards) > 7 else ""
                parts.append(f"已记卡牌：{'、'.join(names)}{suffix}")
        elif race_items:
            parts.append("悬停己方棋子可记住具体卡名")

        if self.preferred_race is not None:
            parts.append(f"锁定种族：{_RACE_ZH.get(self.preferred_race, self.preferred_race.value)}")

        if not parts:
            return "空场开局 · 买牌部署后自动记忆当前阵容"
        return " · ".join(parts)
