"""Shop candidate scorer producing Gold/Green/Blue highlight badges."""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional

from src.core.config import GameDataRepository
from src.core.models import (
    BoardSnapshot,
    Comp,
    CompRecommendation,
    HighlightLevel,
    Race,
    ShopHighlight,
)


class PickScorer:
    """Evaluates shop offerings into prioritized, low-noise highlight instructions."""

    def __init__(self, repo: GameDataRepository) -> None:
        self.repo = repo

    def score_shop(
        self,
        snapshot: BoardSnapshot,
        top_comps: List[CompRecommendation],
        locked_comp_id: Optional[str] = None,
    ) -> List[ShopHighlight]:
        target_comp: Optional[Comp] = None
        if locked_comp_id and locked_comp_id in self.repo.comps_by_id:
            target_comp = self.repo.comps_by_id[locked_comp_id]
        elif top_comps:
            target_comp = self.repo.comps_by_id.get(top_comps[0].comp_id)

        non_golden_owned: Counter[str] = Counter()
        board_race_counts: Counter[Race] = Counter()
        for item in (*snapshot.self_board, *snapshot.self_hand):
            if not item.is_golden:
                non_golden_owned[item.card_id] += 1
            card = self.repo.cards_by_id.get(item.card_id)
            if card is not None and card.race != Race.NEUTRAL:
                board_race_counts[card.race] += 3 if item.is_golden else 1

        dominant_race: Optional[Race] = (
            board_race_counts.most_common(1)[0][0] if board_race_counts else None
        )
        if target_comp is not None and locked_comp_id:
            dominant_race = target_comp.race

        core_map: Dict[str, int] = (
            {c.card_id: c.priority for c in target_comp.core_cards}
            if target_comp is not None
            else {}
        )
        transition_set = set(target_comp.transition_cards) if target_comp else set()
        flex_set = set(target_comp.flex_cards) if target_comp else set()

        highlights: List[ShopHighlight] = []
        for shop_item in snapshot.shop_cards:
            card = self.repo.cards_by_id.get(shop_item.card_id)
            if card is None:
                continue

            owned_copies = non_golden_owned.get(card.id, 0)
            is_core = card.id in core_map
            is_support = card.id in transition_set or card.id in flex_set

            level = HighlightLevel.NONE
            badge = ""
            reason = ""
            score = 0.0

            if owned_copies >= 2:
                level = HighlightLevel.GOLD
                badge = "凑三连！"
                reason = f"已有2张{card.name_zh}，购买即合金色"
                score = 100.0
            elif owned_copies == 1 and (is_core or card.tier >= 4):
                level = HighlightLevel.GOLD
                badge = "对子听牌"
                reason = f"已有1张{card.name_zh}，可先拿听三连"
                score = 88.0
            elif is_core:
                level = HighlightLevel.GREEN
                badge = "核心必拿"
                comp_name = target_comp.name if target_comp else "目标阵容"
                reason = f"命中{comp_name}核心组件"
                score = 70.0 + core_map[card.id] * 1.5
            else:
                synergy_badge = self._check_mechanic_synergy(card.tags, dominant_race)
                if synergy_badge:
                    level = HighlightLevel.BLUE
                    badge = synergy_badge
                    reason = f"触发{dominant_race.value if dominant_race else ''}特色机制联动"
                    score = 52.0
                elif is_support and snapshot.tavern_tier <= 4:
                    level = HighlightLevel.BLUE
                    badge = "强力过渡"
                    reason = "契合当前体系过渡组件"
                    score = 45.0

            highlights.append(
                ShopHighlight(
                    slot_index=shop_item.slot_index,
                    card_id=card.id,
                    card_name=card.name_zh,
                    level=level,
                    badge_text=badge,
                    score=round(score, 1),
                    reason=reason,
                )
            )

        return highlights

    @staticmethod
    def _check_mechanic_synergy(tags: List[str], dominant_race: Optional[Race]) -> str:
        if dominant_race is None:
            return ""
        tag_set = set(tags)
        if dominant_race == Race.PROTOSS and ({"能量塔", "场强"} & tag_set):
            return "补场强"
        if dominant_race == Race.ZERG and ({"注卵", "孵化"} & tag_set):
            return "注卵联动"
        if dominant_race == Race.TERRAN and ({"反应堆", "科技实验室", "挂件"} & tag_set):
            return "挂件联动"
        return ""
