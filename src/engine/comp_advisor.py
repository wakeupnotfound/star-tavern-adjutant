"""Team composition advisor with hero affinity and entry-order guidance."""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional

from src.core.config import GameDataRepository
from src.core.models import BoardSnapshot, Comp, CompRecommendation, Race


class CompAdvisor:
    """Scores and ranks target compositions against the player's board, hand, and hero."""

    def __init__(self, repo: GameDataRepository) -> None:
        self.repo = repo

    def recommend(
        self,
        snapshot: BoardSnapshot,
        locked_comp_id: Optional[str] = None,
        top_k: int = 3,
        preferred_race: Optional[Race] = None,
    ) -> List[CompRecommendation]:
        owned_units: Counter[str] = Counter()
        race_counts: Counter[Race] = Counter()

        for item in (*snapshot.self_board, *snapshot.self_hand):
            units = 3 if item.is_golden else 1
            owned_units[item.card_id] += units
            card = self.repo.cards_by_id.get(item.card_id)
            if card is not None:
                race_counts[card.race] += units

        for race, count in snapshot.board_race_counts.items():
            if count > race_counts.get(race, 0):
                race_counts[race] = count

        hero = self.repo.heroes_by_id.get(snapshot.hero_id) if snapshot.hero_id else None

        scored: List[CompRecommendation] = []
        for comp in self.repo.comp_catalog.comps:
            rec = self._score_comp(
                comp,
                owned_units,
                race_counts,
                hero_affinities=hero.comp_affinities if hero else {},
                preferred_race=preferred_race,
                tavern_tier=snapshot.tavern_tier,
            )
            if locked_comp_id and comp.id == locked_comp_id:
                rec = rec.model_copy(update={"is_locked": True})
            scored.append(rec)

        scored.sort(
            key=lambda r: (
                1 if (locked_comp_id and r.comp_id == locked_comp_id) else 0,
                1 if (preferred_race is not None and r.race == preferred_race) else 0,
                r.match_score,
            ),
            reverse=True,
        )
        return scored[: max(1, top_k)]

    def _score_comp(
        self,
        comp: Comp,
        owned_units: Counter[str],
        race_counts: Counter[Race],
        hero_affinities: Dict[str, float],
        preferred_race: Optional[Race] = None,
        tavern_tier: int = 1,
    ) -> CompRecommendation:
        total_core_weight = sum(core.priority * core.min_count for core in comp.core_cards)
        matched_core_weight = 0.0
        owned_core: List[str] = []
        missing_core: List[str] = []
        comp_listed_ids = (
            {c.card_id for c in comp.core_cards}
            | set(comp.transition_cards)
            | set(comp.flex_cards)
        )

        for core in comp.core_cards:
            card = self.repo.cards_by_id.get(core.card_id)
            label = card.name_zh if card else core.card_id
            have = owned_units.get(core.card_id, 0)
            if have > 0:
                ratio = min(1.0, have / core.min_count)
                matched_core_weight += core.priority * core.min_count * ratio
                owned_core.append(label)
                if have < core.min_count:
                    missing_core.append(f"{label} x{core.min_count - have}")
            else:
                missing_core.append(label)

        core_score = (matched_core_weight / total_core_weight * 60.0) if total_core_weight > 0 else 0.0

        transition_hits = sum(1 for cid in comp.transition_cards if owned_units.get(cid, 0) > 0)
        flex_hits = sum(1 for cid in comp.flex_cards if owned_units.get(cid, 0) > 0)
        support_score = min(18.0, transition_hits * 7.0 + flex_hits * 5.0)

        # Synergy-tag score for any owned card (across the 193-card catalog) matching this comp's theme.
        comp_keywords: set[str] = set(comp.synergy_tags)
        for core in comp.core_cards:
            c_obj = self.repo.cards_by_id.get(core.card_id)
            if c_obj is not None:
                comp_keywords.update(c_obj.tags)
        tag_hits = 0
        for cid, count in owned_units.items():
            if count <= 0 or cid in comp_listed_ids:
                continue
            card_obj = self.repo.cards_by_id.get(cid)
            if card_obj is None:
                continue
            if comp.race != Race.NEUTRAL and card_obj.race not in (comp.race, Race.NEUTRAL):
                continue
            card_text = " ".join([*card_obj.tags, card_obj.mechanic_hint])
            if any(kw and kw in card_text for kw in comp_keywords):
                tag_hits += 1
        tag_score = min(14.0, tag_hits * 4.0)

        race_units = race_counts.get(comp.race, 0)
        race_score = min(18.0, race_units * 4.5)

        raw_score = core_score + support_score + tag_score + race_score

        non_neutral = {r: c for r, c in race_counts.items() if r != Race.NEUTRAL and c > 0}
        if non_neutral:
            dom_race, dom_units = max(non_neutral.items(), key=lambda kv: kv[1])
            if dom_units >= 3 and comp.race != Race.NEUTRAL:
                if comp.race == dom_race:
                    raw_score += 6.0
                elif race_units == 0:
                    raw_score *= 0.35

        affinity = hero_affinities.get(comp.id, 1.0)
        has_signal = (
            race_units > 0
            or core_score > 0
            or support_score > 0
            or tag_score > 0
            or preferred_race == comp.race
            or affinity > 1.0
        )
        tier_readiness = 0.0
        if has_signal:
            effective_tier = max(1, tavern_tier)
            gap = max(0, comp.power_spike_tier - effective_tier)
            tier_bonus = max(0.0, 5.0 - gap * 1.5)
            buyable_ratio = sum(
                1
                for core in comp.core_cards
                if (cd := self.repo.cards_by_id.get(core.card_id)) is not None
                and cd.tier <= effective_tier + 1
            ) / max(1, len(comp.core_cards))
            tier_readiness = tier_bonus + buyable_ratio * 3.0

        raw_score += tier_readiness

        if raw_score < 5.0 and affinity > 1.0:
            raw_score = 12.0 * affinity
        else:
            raw_score *= affinity

        if preferred_race is not None:
            if comp.race == preferred_race:
                if race_units > 0:
                    raw_score += 4.0
            elif comp.race == Race.NEUTRAL:
                raw_score *= 0.75
            else:
                raw_score *= 0.35

        final_score = round(max(0.0, min(100.0, raw_score)), 1)

        rec_transitions = [
            self.repo.cards_by_id[cid].name_zh
            for cid in comp.transition_cards
            if cid in self.repo.cards_by_id and owned_units.get(cid, 0) == 0
        ]

        return CompRecommendation(
            comp_id=comp.id,
            comp_name=comp.name,
            race=comp.race,
            match_score=final_score,
            is_locked=False,
            owned_core=owned_core,
            missing_core=missing_core,
            recommended_transitions=rec_transitions,
            entry_order_advice=comp.entry_order_advice,
            tips=comp.tips,
        )
