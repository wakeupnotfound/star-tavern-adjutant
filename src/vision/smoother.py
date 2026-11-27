"""Multi-frame temporal smoother to suppress transient single-frame flicker."""

from __future__ import annotations

from collections import Counter, deque
from typing import Deque, List, Tuple

from src.core.models import BoardSnapshot, DetectedCard, GamePhase


class TemporalSmoother:
    """Sliding-window majority voter over consecutive BoardSnapshot frames."""

    def __init__(self, window_size: int = 2) -> None:
        if window_size < 1:
            raise ValueError("window_size must be >= 1")
        self.window_size = window_size
        self._history: Deque[BoardSnapshot] = deque(maxlen=window_size)
        self._committed: BoardSnapshot | None = None

    def reset(self) -> None:
        self._history.clear()
        self._committed = None

    @staticmethod
    def _cards_signature(cards: List[DetectedCard]) -> Tuple[Tuple[str, bool, int], ...]:
        return tuple((c.card_id, c.is_golden, c.slot_index) for c in cards)

    def push(self, snapshot: BoardSnapshot) -> BoardSnapshot:
        if self.window_size == 1:
            self._committed = snapshot
            return snapshot

        self._history.append(snapshot)
        if self._committed is None:
            if len(self._history) < self.window_size:
                return snapshot
            self._committed = snapshot

        # Phase commits once majority of window agrees.
        phase_counts: Counter[GamePhase] = Counter(s.phase for s in self._history)
        top_phase, top_phase_cnt = phase_counts.most_common(1)[0]
        committed_phase = (
            top_phase if top_phase_cnt >= self.window_size else self._committed.phase
        )

        # Tavern tier commits once consistent across window.
        tier_counts: Counter[int] = Counter(s.tavern_tier for s in self._history)
        top_tier, top_tier_cnt = tier_counts.most_common(1)[0]
        committed_tier = (
            top_tier if top_tier_cnt >= self.window_size else self._committed.tavern_tier
        )

        # Round number stabilizes against transient 1-frame HUD OCR glitches.
        round_counts: Counter[int] = Counter(s.round_num for s in self._history)
        top_round, top_round_cnt = round_counts.most_common(1)[0]
        committed_round = (
            top_round if top_round_cnt >= self.window_size else self._committed.round_num
        )

        # Shop / board commit when consistent across window.
        shop_sigs = Counter(self._cards_signature(s.shop_cards) for s in self._history)
        top_shop_sig, top_shop_cnt = shop_sigs.most_common(1)[0]
        committed_shop = (
            snapshot.shop_cards
            if top_shop_cnt >= self.window_size and self._cards_signature(snapshot.shop_cards) == top_shop_sig
            else self._committed.shop_cards
        )

        board_sigs = Counter(self._cards_signature(s.self_board) for s in self._history)
        top_board_sig, top_board_cnt = board_sigs.most_common(1)[0]
        committed_board = (
            snapshot.self_board
            if top_board_cnt >= self.window_size and self._cards_signature(snapshot.self_board) == top_board_sig
            else self._committed.self_board
        )

        self._committed = snapshot.model_copy(
            update={
                "phase": committed_phase,
                "tavern_tier": committed_tier,
                "round_num": committed_round,
                "shop_cards": committed_shop,
                "self_board": committed_board,
            }
        )
        return self._committed
