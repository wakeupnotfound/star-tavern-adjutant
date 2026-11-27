"""Unified advisor engine coordinating pool tracking, comp advice, and shop picks."""

from __future__ import annotations

from collections import Counter
from typing import List, Optional

from src.core.config import GameDataRepository
from src.core.models import BoardSnapshot, OverlayState
from src.engine.comp_advisor import CompAdvisor
from src.engine.pick_scorer import PickScorer
from src.engine.pool_tracker import CardPoolTracker


class GameAdvisorEngine:
    """Single facade consuming BoardSnapshot and producing OverlayState."""

    def __init__(self, repo: GameDataRepository) -> None:
        self.repo = repo
        self.pool_tracker = CardPoolTracker(repo)
        self.comp_advisor = CompAdvisor(repo)
        self.pick_scorer = PickScorer(repo)
        self.locked_comp_id: Optional[str] = None

    def lock_comp(self, comp_id: Optional[str]) -> None:
        if comp_id is not None and comp_id not in self.repo.comps_by_id:
            raise KeyError(f"Unknown comp_id: {comp_id}")
        self.locked_comp_id = comp_id

    def manual_adjust_pool(self, card_id: str, delta: int) -> None:
        self.pool_tracker.adjust_manual(card_id, delta)

    def reset_match(self) -> None:
        self.locked_comp_id = None
        self.pool_tracker.reset_match()

    def evaluate(
        self,
        snapshot: BoardSnapshot,
        top_k: int = 3,
        preferred_race: Optional[Race] = None,
    ) -> OverlayState:
        self.pool_tracker.update_from_snapshot(snapshot)
        total_comps = max(top_k, len(self.repo.comp_catalog.comps))
        all_comps = self.comp_advisor.recommend(
            snapshot,
            locked_comp_id=self.locked_comp_id,
            top_k=total_comps,
            preferred_race=preferred_race,
        )
        top_comps = all_comps[: max(1, top_k)]
        shop_highlights = self.pick_scorer.score_shop(
            snapshot,
            top_comps=top_comps,
            locked_comp_id=self.locked_comp_id,
        )

        watchlist_ids: List[str] = []
        primary_comp_id = self.locked_comp_id or (top_comps[0].comp_id if top_comps else None)
        if primary_comp_id and primary_comp_id in self.repo.comps_by_id:
            watchlist_ids.extend(
                c.card_id for c in self.repo.comps_by_id[primary_comp_id].core_cards
            )

        # Include any non-golden pairs the player currently holds so triple odds stay visible.
        pair_counts: Counter[str] = Counter()
        for item in (*snapshot.self_board, *snapshot.self_hand):
            if not item.is_golden:
                pair_counts[item.card_id] += 1
        for cid, count in pair_counts.items():
            if count >= 2:
                watchlist_ids.append(cid)

        tier_default_slots = {1: 3, 2: 4, 3: 4, 4: 5, 5: 5, 6: 6}.get(snapshot.tavern_tier, 5)
        slot_count = max(tier_default_slots, len(snapshot.shop_cards))
        slot_count = max(3, min(6, slot_count))
        pool_watchlist = self.pool_tracker.get_watchlist_statuses(
            watchlist_ids,
            current_tavern_tier=snapshot.tavern_tier,
            shop_slot_count=slot_count,
        )

        return OverlayState(
            phase=snapshot.phase,
            tavern_tier=snapshot.tavern_tier,
            hero_id=snapshot.hero_id,
            locked_comp_id=self.locked_comp_id,
            top_comps=top_comps,
            all_comps=all_comps,
            pool_watchlist=pool_watchlist,
            shop_highlights=shop_highlights,
        )
