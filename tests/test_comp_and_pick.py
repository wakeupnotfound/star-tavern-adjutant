"""Tests for CompAdvisor, PickScorer, and GameAdvisorEngine coordination."""

from __future__ import annotations

from src.core.config import GameDataRepository
from src.core.models import BoardSnapshot, DetectedCard, HighlightLevel
from src.engine.coordinator import GameAdvisorEngine


def test_comp_recommendation_with_hero_and_entry_order() -> None:
    repo = GameDataRepository()
    engine = GameAdvisorEngine(repo)

    snapshot = BoardSnapshot(
        tavern_tier=4,
        hero_id="hero_artanis",
        self_board=[
            DetectedCard(card_id="protoss_power_center_t2", slot_index=0),
            DetectedCard(card_id="protoss_colossus_t5", slot_index=1),
        ],
    )
    state = engine.evaluate(snapshot)
    assert len(state.top_comps) == 3
    assert state.top_comps[0].comp_id == "comp_protoss_colossus"
    assert len(state.top_comps[0].entry_order_advice) >= 3
    assert len(state.pool_watchlist) >= 2


def test_locked_comp_overrides_top_slot() -> None:
    repo = GameDataRepository()
    engine = GameAdvisorEngine(repo)
    engine.lock_comp("comp_zerg_egg_swarm")

    snapshot = BoardSnapshot(
        tavern_tier=3,
        hero_id="hero_raynor",
        self_board=[DetectedCard(card_id="terran_marine_t4", slot_index=0)],
    )
    state = engine.evaluate(snapshot)
    assert state.locked_comp_id == "comp_zerg_egg_swarm"
    assert state.top_comps[0].comp_id == "comp_zerg_egg_swarm"
    assert state.top_comps[0].is_locked is True


def test_shop_highlight_levels_gold_green_blue_none() -> None:
    repo = GameDataRepository()
    engine = GameAdvisorEngine(repo)
    engine.lock_comp("comp_terran_bio")

    snapshot = BoardSnapshot(
        tavern_tier=4,
        hero_id="hero_raynor",
        self_board=[
            DetectedCard(card_id="terran_marine_t4", is_golden=False, slot_index=0),
            DetectedCard(card_id="terran_marine_t4", is_golden=False, slot_index=1),
        ],
        self_hand=[
            DetectedCard(card_id="terran_tychus_t5", is_golden=False, slot_index=0),
        ],
        shop_cards=[
            # 2 copies owned -> GOLD triple!
            DetectedCard(card_id="terran_marine_t4", slot_index=0),
            # 1 copy owned + core -> GOLD pair!
            DetectedCard(card_id="terran_tychus_t5", slot_index=1),
            # 0 owned + core -> GREEN core pick!
            DetectedCard(card_id="terran_reactor_t3", slot_index=2),
            # transition / mechanic -> BLUE!
            DetectedCard(card_id="terran_medic_t2", slot_index=3),
            # unrelated Zerg card -> NONE!
            DetectedCard(card_id="zerg_zergling_t1", slot_index=4),
        ],
    )
    state = engine.evaluate(snapshot)
    by_slot = {h.slot_index: h for h in state.shop_highlights}

    assert by_slot[0].level == HighlightLevel.GOLD
    assert "三连" in by_slot[0].badge_text

    assert by_slot[1].level == HighlightLevel.GOLD
    assert "听牌" in by_slot[1].badge_text

    assert by_slot[2].level == HighlightLevel.GREEN
    assert by_slot[2].badge_text == "核心必拿"

    assert by_slot[3].level == HighlightLevel.BLUE

    assert by_slot[4].level == HighlightLevel.NONE
