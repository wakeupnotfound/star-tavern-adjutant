"""Tracks opponent rosters, scouting views, combat matchups, and eliminated pool returns."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from src.core.config import GameDataRepository
from src.core.models import DetectedCard, OpponentIntelSummary, OpponentSnapshot, Race
from src.detector.sc2_client_api import SC2ClientStatus
from src.vision.models import HudReadout, PanelKind, VisionFrameResult


@dataclass
class _OpponentRecord:
    opponent_id: str
    name: str
    alive: bool = True
    race_counts: Dict[Race, int] = field(default_factory=dict)
    confirmed_cards: Dict[str, DetectedCard] = field(default_factory=dict)
    last_power: int = 0


class OpponentIntelTracker:
    """Keeps per-opponent intel isolated from self lineup and feeds alive boards to CardPoolTracker."""

    def __init__(self, repo: GameDataRepository) -> None:
        self.repo = repo
        self._records: Dict[str, _OpponentRecord] = {}
        self.scouting_opponent_id: Optional[str] = None
        self.last_combat_matchup: str = ""
        self.api_connected: bool = False

    def reset(self) -> None:
        self._records.clear()
        self.scouting_opponent_id = None
        self.last_combat_matchup = ""

    def _ensure_default_opponents(self) -> None:
        if self._records:
            return
        for idx in range(1, 4):
            oid = f"opp_{idx}"
            self._records[oid] = _OpponentRecord(opponent_id=oid, name=f"对手 {idx}")

    def sync_from_sc2_api(
        self,
        status: SC2ClientStatus,
        self_player_name: Optional[str] = None,
    ) -> None:
        self.api_connected = bool(status.reachable)
        if not status.reachable or not status.players:
            return

        self_idx: Optional[int] = None
        if self_player_name:
            target = self_player_name.strip().lower()
            for idx, p in enumerate(status.players):
                if p.name.strip().lower() == target:
                    self_idx = idx
                    break
        if self_idx is None:
            for idx, p in enumerate(status.players):
                if p.type.strip().lower() == "user":
                    self_idx = idx
                    break
        if self_idx is None:
            self_idx = 0

        # If placeholder opp_* slots existed prior to connecting 6119, replace them once real roster arrives.
        real_players = [p for idx, p in enumerate(status.players) if idx != self_idx]
        if real_players and all(k.startswith("opp_") for k in self._records):
            self._records.clear()
            if self.scouting_opponent_id and self.scouting_opponent_id.startswith("opp_"):
                self.scouting_opponent_id = None

        for p in real_players:
            oid = f"p{p.id}_{p.name}"
            rec = self._records.get(oid)
            if rec is None:
                self._records[oid] = _OpponentRecord(
                    opponent_id=oid,
                    name=p.name,
                    alive=p.alive,
                )
            else:
                rec.name = p.name
                rec.alive = p.alive

        if self.scouting_opponent_id:
            active = self._records.get(self.scouting_opponent_id)
            if active is None or not active.alive:
                self.scouting_opponent_id = None

    def set_scouting_target(self, opponent_id: Optional[str]) -> Optional[str]:
        if opponent_id is None:
            self.scouting_opponent_id = None
            return None
        self._ensure_default_opponents()
        rec = self._records.get(opponent_id)
        if rec is None or not rec.alive:
            self.scouting_opponent_id = None
            return None
        self.scouting_opponent_id = opponent_id
        return opponent_id

    def cycle_scout_target(self) -> Optional[str]:
        self._ensure_default_opponents()
        alive_ids = [oid for oid, r in self._records.items() if r.alive]
        if not alive_ids:
            self.scouting_opponent_id = None
            return None
        if self.scouting_opponent_id is None:
            self.scouting_opponent_id = alive_ids[0]
            return self.scouting_opponent_id
        if self.scouting_opponent_id not in alive_ids:
            self.scouting_opponent_id = alive_ids[0]
            return self.scouting_opponent_id
        idx = alive_ids.index(self.scouting_opponent_id)
        if idx + 1 >= len(alive_ids):
            self.scouting_opponent_id = None
        else:
            self.scouting_opponent_id = alive_ids[idx + 1]
        return self.scouting_opponent_id

    def mark_eliminated(self, opponent_id: str) -> None:
        rec = self._records.get(opponent_id)
        if rec is None:
            return
        rec.alive = False
        if self.scouting_opponent_id == opponent_id:
            self.scouting_opponent_id = None

    def record_scout_frame(self, result: VisionFrameResult) -> None:
        """Record observed board badges & hovered panels into the currently scouted opponent only."""
        if not self.scouting_opponent_id:
            return
        rec = self._records.get(self.scouting_opponent_id)
        if rec is None or not rec.alive:
            return

        if result.hud.combat_power > 0:
            rec.last_power = result.hud.combat_power

        if result.board_badges:
            counts: Dict[Race, int] = {}
            for b in result.board_badges:
                counts[b.race] = counts.get(b.race, 0) + (3 if b.is_golden else 1)
            rec.race_counts = counts

        for panel in result.panels:
            if panel.kind in {PanelKind.BOARD_DETAIL, PanelKind.SHOP_DETAIL} and panel.card_id:
                if panel.card_id not in self.repo.cards_by_id:
                    continue
                prev = rec.confirmed_cards.get(panel.card_id)
                if prev is None:
                    rec.confirmed_cards[panel.card_id] = DetectedCard(
                        card_id=panel.card_id,
                        is_golden=panel.is_golden,
                        confidence=max(0.75, panel.confidence),
                        slot_index=len(rec.confirmed_cards),
                    )
                else:
                    rec.confirmed_cards[panel.card_id] = prev.model_copy(
                        update={
                            "is_golden": prev.is_golden or panel.is_golden,
                            "confidence": max(prev.confidence, panel.confidence),
                        }
                    )

    def record_combat_readout(self, hud: HudReadout) -> None:
        self_p = hud.combat_self_power
        opp_p = hud.combat_opp_power
        if self_p <= 0 and opp_p <= 0:
            return
        if self_p > opp_p * 1.15:
            verdict = "优势明显"
        elif opp_p > self_p * 1.15:
            verdict = "战力偏弱 · 下回合注意补强"
        else:
            verdict = "势均力敌"
        self.last_combat_matchup = f"战斗对比：己方 {self_p} vs 对手 {opp_p}（{verdict}）"

    def alive_players_count(self) -> int:
        if not self._records:
            return 0
        return sum(1 for r in self._records.values() if r.alive) + 1

    def build_opponent_snapshots(self) -> List[OpponentSnapshot]:
        snaps: List[OpponentSnapshot] = []
        for rec in self._records.values():
            snaps.append(
                OpponentSnapshot(
                    opponent_id=rec.opponent_id,
                    alive=rec.alive,
                    board_cards=list(rec.confirmed_cards.values()),
                )
            )
        return snaps

    def build_summaries(self) -> List[OpponentIntelSummary]:
        out: List[OpponentIntelSummary] = []
        for rec in self._records.values():
            dom_race: Optional[Race] = None
            non_neutral = [(r, c) for r, c in rec.race_counts.items() if c > 0 and r != Race.NEUTRAL]
            if non_neutral:
                dom_race = max(non_neutral, key=lambda kv: kv[1])[0]
            elif rec.race_counts:
                pos = [(r, c) for r, c in rec.race_counts.items() if c > 0]
                if pos:
                    dom_race = max(pos, key=lambda kv: kv[1])[0]

            card_names: List[str] = []
            for item in list(rec.confirmed_cards.values())[:4]:
                card = self.repo.cards_by_id.get(item.card_id)
                if card:
                    card_names.append(f"{card.name_zh}{'★' if item.is_golden else ''}")

            out.append(
                OpponentIntelSummary(
                    opponent_id=rec.opponent_id,
                    name=rec.name,
                    alive=rec.alive,
                    dominant_race=dom_race,
                    known_cards=card_names,
                    last_power=rec.last_power,
                )
            )
        return out
