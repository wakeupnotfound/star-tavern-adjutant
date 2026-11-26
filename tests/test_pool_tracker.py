"""Tests for dynamic CardPoolTracker and hypergeometric single-roll probability."""

from __future__ import annotations

from src.core.config import GameDataRepository
from src.core.models import BoardSnapshot, DetectedCard, OpponentSnapshot
from src.engine.pool_tracker import CardPoolTracker


def test_pool_deduction_golden_shop_refresh_and_opponent_elimination() -> None:
    repo = GameDataRepository()
    tracker = CardPoolTracker(repo)

    # Tier 4 default pool size is 11.
    marine_id = "terran_marine_t4"
    assert repo.get_card_pool_total(marine_id) == 11

    snap1 = BoardSnapshot(
        tavern_tier=4,
        self_board=[DetectedCard(card_id=marine_id, is_golden=True, slot_index=0)],  # -3
        self_hand=[DetectedCard(card_id=marine_id, is_golden=False, slot_index=0)],  # -1
        shop_cards=[DetectedCard(card_id=marine_id, is_golden=False, slot_index=0)],  # -1
        opponents=[
            OpponentSnapshot(
                opponent_id="opp_1",
                alive=True,
                board_cards=[DetectedCard(card_id=marine_id, is_golden=False, slot_index=0)],  # -1
            )
        ],
    )
    tracker.update_from_snapshot(snap1)
    assert tracker.get_observed_used(marine_id) == 6
    assert tracker.get_remaining_estimate(marine_id) == 5

    # Refresh shop without buying marine, and eliminate opp_1: both should return to pool.
    snap2 = BoardSnapshot(
        tavern_tier=4,
        self_board=[DetectedCard(card_id=marine_id, is_golden=True, slot_index=0)],  # -3
        self_hand=[DetectedCard(card_id=marine_id, is_golden=False, slot_index=0)],  # -1
        shop_cards=[DetectedCard(card_id="terran_scv_t1", is_golden=False, slot_index=0)],
        opponents=[
            OpponentSnapshot(
                opponent_id="opp_1",
                alive=False,
                board_cards=[DetectedCard(card_id=marine_id, is_golden=False, slot_index=0)],
            )
        ],
    )
    tracker.update_from_snapshot(snap2)
    assert tracker.get_observed_used(marine_id) == 4
    assert tracker.get_remaining_estimate(marine_id) == 7

    # Manual +/- adjustments.
    tracker.adjust_manual(marine_id, +2)
    assert tracker.get_remaining_estimate(marine_id) == 5
    tracker.adjust_manual(marine_id, -1)
    assert tracker.get_remaining_estimate(marine_id) == 6


def test_single_roll_probability_boundaries_and_monotonicity() -> None:
    repo = GameDataRepository()
    tracker = CardPoolTracker(repo)
    marine_id = "terran_marine_t4"  # Tier 4 card

    # Locked at tavern tier 3 -> 0% chance.
    status_t3 = tracker.get_card_status(marine_id, current_tavern_tier=3, shop_slot_count=5)
    assert status_t3.single_roll_prob == 0.0

    # Unlocked at tavern tier 4 -> positive chance, strictly increasing with slots.
    prob_3_slots = tracker.get_card_status(
        marine_id, current_tavern_tier=4, shop_slot_count=3
    ).single_roll_prob
    prob_6_slots = tracker.get_card_status(
        marine_id, current_tavern_tier=4, shop_slot_count=6
    ).single_roll_prob
    assert 0.0 < prob_3_slots < prob_6_slots < 1.0

    # Exhausting the pool drops probability to 0%.
    tracker.adjust_manual(marine_id, 11)
    exhausted = tracker.get_card_status(marine_id, current_tavern_tier=4, shop_slot_count=5)
    assert exhausted.remaining_estimate == 0
    assert exhausted.single_roll_prob == 0.0
