"""Dynamic public card pool tracker with hypergeometric single-roll probability."""

from __future__ import annotations

from collections import Counter
from typing import Dict, Iterable, List

from src.core.config import GameDataRepository
from src.core.models import BoardSnapshot, CardPoolStatus, DetectedCard


def _card_units(card: DetectedCard) -> int:
    return 3 if card.is_golden else 1


def _accumulate_cards(target: Counter[str], cards: Iterable[DetectedCard]) -> None:
    for item in cards:
        target[item.card_id] += _card_units(item)


class CardPoolTracker:
    """Tracks observed card usage across self, shop, and alive opponents."""

    def __init__(self, repo: GameDataRepository) -> None:
        self.repo = repo
        self._self_counts: Counter[str] = Counter()
        self._shop_counts: Counter[str] = Counter()
        self._opponent_counts: Dict[str, Counter[str]] = {}
        self._manual_adjustments: Counter[str] = Counter()

    def reset_match(self) -> None:
        self._self_counts.clear()
        self._shop_counts.clear()
        self._opponent_counts.clear()
        self._manual_adjustments.clear()

    def update_from_snapshot(self, snapshot: BoardSnapshot) -> None:
        self._self_counts.clear()
        _accumulate_cards(self._self_counts, snapshot.self_board)
        _accumulate_cards(self._self_counts, snapshot.self_hand)

        # Shop contents replace the previous refresh so unbought cards return to the pool.
        self._shop_counts.clear()
        _accumulate_cards(self._shop_counts, snapshot.shop_cards)

        for opp in snapshot.opponents:
            if not opp.alive:
                self._opponent_counts.pop(opp.opponent_id, None)
                continue
            opp_counter: Counter[str] = Counter()
            _accumulate_cards(opp_counter, opp.board_cards)
            self._opponent_counts[opp.opponent_id] = opp_counter

    def adjust_manual(self, card_id: str, delta: int) -> None:
        if card_id not in self.repo.cards_by_id:
            raise KeyError(f"Unknown card_id: {card_id}")
        self._manual_adjustments[card_id] += delta

    def get_observed_used(self, card_id: str) -> int:
        opp_total = sum(c.get(card_id, 0) for c in self._opponent_counts.values())
        raw = (
            self._self_counts.get(card_id, 0)
            + self._shop_counts.get(card_id, 0)
            + opp_total
            + self._manual_adjustments.get(card_id, 0)
        )
        return max(0, raw)

    def get_remaining_estimate(self, card_id: str) -> int:
        total = self.repo.get_card_pool_total(card_id)
        used = self.get_observed_used(card_id)
        return max(0, total - used)

    # Approximate total distinct cards per tier in StarCraft Tavern (including uncataloged cards)
    # so single-roll probability isn't inflated by tracking only the subset in our catalog.
    _ESTIMATED_CARD_TYPES_BY_TIER: Dict[int, int] = {
        1: 18,
        2: 20,
        3: 20,
        4: 18,
        5: 16,
        6: 14,
    }
    _INACTIVE_PACK_WEIGHT: float = 0.25

    def get_tier_pool_remaining(self, max_tavern_tier: int) -> int:
        active_packs = {
            c.pack
            for c in self.repo.card_catalog.cards
            if c.pack != "核心" and self.get_observed_used(c.id) > 0
        }
        remaining_sum = 0
        for tier in range(1, max(1, min(6, max_tavern_tier)) + 1):
            cards = self.repo.cards_by_tier.get(tier, [])
            core_and_active = [c for c in cards if c.pack == "核心" or c.pack in active_packs]
            inactive_exp = [c for c in cards if c.pack != "核心" and c.pack not in active_packs]

            for card in core_and_active:
                remaining_sum += self.get_remaining_estimate(card.id)

            inactive_sum = sum(self.get_remaining_estimate(c.id) for c in inactive_exp)
            if inactive_sum > 0:
                remaining_sum += int(round(inactive_sum * self._INACTIVE_PACK_WEIGHT))

            est_types = self._ESTIMATED_CARD_TYPES_BY_TIER.get(tier, len(cards))
            effective_types = len(core_and_active) + int(
                round(len(inactive_exp) * self._INACTIVE_PACK_WEIGHT)
            )
            uncataloged = max(0, est_types - effective_types)
            if uncataloged > 0:
                tier_pool = int(self.repo.card_catalog.pool_size_by_tier.get(str(tier), 9))
                remaining_sum += uncataloged * max(1, int(round(tier_pool * 0.85)))
        return remaining_sum

    def get_card_status(
        self,
        card_id: str,
        current_tavern_tier: int,
        shop_slot_count: int = 5,
    ) -> CardPoolStatus:
        card = self.repo.cards_by_id[card_id]
        total = self.repo.get_card_pool_total(card_id)
        used = self.get_observed_used(card_id)
        remaining = max(0, total - used)

        if card.tier > current_tavern_tier or remaining <= 0 or shop_slot_count <= 0:
            prob = 0.0
        else:
            total_available = self.get_tier_pool_remaining(current_tavern_tier)
            if total_available <= 0:
                prob = 0.0
            else:
                draws = min(shop_slot_count, total_available)
                miss_prob = 1.0
                for i in range(draws):
                    denom = total_available - i
                    if denom <= 0:
                        break
                    hit_ratio = min(1.0, remaining / denom)
                    miss_prob *= max(0.0, 1.0 - hit_ratio)
                prob = max(0.0, min(1.0, 1.0 - miss_prob))

        return CardPoolStatus(
            card_id=card.id,
            card_name=card.name_zh,
            tier=card.tier,
            total_count=total,
            observed_used=used,
            remaining_estimate=remaining,
            single_roll_prob=round(prob, 4),
        )

    def get_watchlist_statuses(
        self,
        card_ids: List[str],
        current_tavern_tier: int,
        shop_slot_count: int = 5,
    ) -> List[CardPoolStatus]:
        seen = set()
        results: List[CardPoolStatus] = []
        for cid in card_ids:
            if cid in seen or cid not in self.repo.cards_by_id:
                continue
            seen.add(cid)
            results.append(
                self.get_card_status(
                    cid,
                    current_tavern_tier=current_tavern_tier,
                    shop_slot_count=shop_slot_count,
                )
            )
        return results
