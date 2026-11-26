"""Tests for external CN data repository loading and 1080p/2K/4K ROI scaling."""

from __future__ import annotations

import pytest

from src.core.config import GameDataRepository
from src.core.platform import normalized_to_pixel_rect, select_roi_profile


def test_repository_loads_all_cn_data() -> None:
    repo = GameDataRepository()
    assert repo.card_catalog.server == "CN"
    assert len(repo.cards_by_id) >= 24
    assert len(repo.heroes_by_id) >= 6
    assert len(repo.comps_by_id) >= 5

    # Verify alias lookup works in Chinese.
    marine = repo.find_card_by_name("枪兵")
    assert marine is not None
    assert marine.id == "terran_marine_t4"

    pylon = repo.find_card_by_name("能量塔")
    assert pylon is not None
    assert pylon.id == "protoss_power_center_t2"


@pytest.mark.parametrize(
    ("width", "height"),
    [
        (1920, 1080),
        (2560, 1440),
        (3840, 2160),
    ],
)
def test_multi_resolution_16_9_roi_scaling(width: int, height: int) -> None:
    repo = GameDataRepository()
    profile = select_roi_profile(repo.roi_bundle, width, height)
    assert profile.aspect_ratio == "16:9"
    assert len(profile.shop_slots) >= 5

    slot0_norm = profile.shop_slots[0]
    px = normalized_to_pixel_rect(
        slot0_norm,
        client_width=width,
        client_height=height,
        offset_x=profile.offset_x,
        offset_y=profile.offset_y,
    )
    assert 0 <= px.x < width
    assert 0 <= px.y < height
    assert px.x + px.width <= width
    assert px.y + px.height <= height

    # Verify proportional consistency across 1080p, 2K, and 4K.
    assert abs((px.x / width) - slot0_norm.x) < 0.002
    assert abs((px.y / height) - slot0_norm.y) < 0.002
