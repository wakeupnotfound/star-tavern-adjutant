"""Validate external CN game data schemas, foreign keys, and 1080p/2K/4K ROI mappings."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.core.config import GameDataRepository
from src.core.platform import (
    configure_utf8_stdio,
    normalized_to_pixel_rect,
    select_roi_profile,
)

configure_utf8_stdio()

TARGET_RESOLUTIONS = [
    (1920, 1080),
    (2560, 1440),
    (3840, 2160),
]


def main() -> int:
    errors: list[str] = []
    repo = GameDataRepository()

    print(f"[INFO] 数据目录: {repo.data_dir}")
    print(
        f"[INFO] 已加载卡牌 {len(repo.cards_by_id)} 张、"
        f"指挥官 {len(repo.heroes_by_id)} 位、"
        f"阵容流派 {len(repo.comps_by_id)} 套"
    )

    for card_id, card in repo.cards_by_id.items():
        try:
            total = repo.get_card_pool_total(card_id)
            if total <= 0:
                errors.append(f"卡牌 {card_id} 牌池总量异常: {total}")
        except Exception as exc:
            errors.append(f"卡牌 {card_id} 牌池读取失败: {exc}")

    for comp_id, comp in repo.comps_by_id.items():
        for core in comp.core_cards:
            if core.card_id not in repo.cards_by_id:
                errors.append(f"阵容 {comp_id} 的 core_cards 引用了不存在的卡牌: {core.card_id}")
        for cid in comp.transition_cards:
            if cid not in repo.cards_by_id:
                errors.append(f"阵容 {comp_id} 的 transition_cards 引用了不存在的卡牌: {cid}")
        for cid in comp.flex_cards:
            if cid not in repo.cards_by_id:
                errors.append(f"阵容 {comp_id} 的 flex_cards 引用了不存在的卡牌: {cid}")

    for hero_id, hero in repo.heroes_by_id.items():
        for comp_id in hero.comp_affinities:
            if comp_id not in repo.comps_by_id:
                errors.append(f"指挥官 {hero_id} 的 comp_affinities 引用了不存在的阵容: {comp_id}")

    for width, height in TARGET_RESOLUTIONS:
        profile = select_roi_profile(repo.roi_bundle, width, height)
        all_rects = (
            list(profile.anchors.values())
            + list(profile.hud_fields.values())
            + profile.shop_slots
            + profile.player_board_slots
            + profile.player_hand_slots
            + profile.opponent_board_slots
        )
        for idx, norm in enumerate(all_rects):
            px = normalized_to_pixel_rect(
                norm,
                client_width=width,
                client_height=height,
                offset_x=profile.offset_x,
                offset_y=profile.offset_y,
            )
            if px.x < 0 or px.y < 0 or px.x + px.width > width or px.y + px.height > height:
                errors.append(
                    f"分辨率 {width}x{height} 下 ROI[{idx}] 超出客户区边界: {px}"
                )
        print(
            f"[OK] 分辨率 {width}x{height} -> 选用配置 {profile.name}，"
            f"已验证 {len(all_rects)} 个归一化区域"
        )

    if errors:
        print("\n[FAIL] 发现以下校验错误：")
        for err in errors:
            print(f"  - {err}")
        return 1

    print("\n[SUCCESS] 全部国服数据包与 1080p/2K/4K 坐标映射校验通过！")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
