"""Sync and merge full StarCraft Tavern CN card catalog from SCTavernVoidSeekerPublic (WTFPL v2)."""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.core.platform import configure_utf8_stdio

configure_utf8_stdio()

UPSTREAM_BASE = (
    "https://raw.githubusercontent.com/gameindustryremnant/SCTavernVoidSeekerPublic/HEAD/data/"
)
UPSTREAM_PACK_FILES: List[str] = [
    "core.json",
    "pack1JunBeiJingSai.json",
    "pack2ZuoZhanJiHua.json",
    "pack3JuanTuChongLai.json",
    "pack4ShiBuWoDai.json",
    "pack5ChongZhuangShangZhen.json",
    "pack6QiongBingDuWu.json",
    "pack7YiNianZhiCha.json",
    "pack8MuChaoZhiZhan.json",
    "pack9ShenJingBaiZhan.json",
    "pack10BiTeKuangChao.json",
    "pack11ZhongShiJiJiShi.json",
    "pack12JiaNianQingDian.json",
    "packDuo1TongLuanShuangGou.json",
]

_RACE_MAP: Dict[str, str] = {
    "Protess": "Protoss",
    "Protoss": "Protoss",
    "Terran": "Terran",
    "Zerg": "Zerg",
    "Neutral": "Neutral",
}
_RACE_ZH: Dict[str, str] = {
    "Terran": "人族",
    "Protoss": "神族",
    "Zerg": "虫族",
    "Neutral": "中立",
}
_RAW_RACE_TAG_KEYS = {"Protess", "Protoss", "Terran", "Zerg", "Neutral", "pack"}


def _fetch_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _make_card_id(race: str, name_zh: str, tier: int) -> str:
    digest = hashlib.md5(name_zh.encode("utf-8")).hexdigest()[:8]
    return f"tavern_{race.lower()}_{digest}_t{tier}"


def merge_upstream_cards(
    existing_catalog: dict,
    upstream_packs: List[dict],
    tags_map: dict,
    choice_names: Set[str],
) -> Tuple[dict, int]:
    """Merge upstream pack cards into existing_catalog without altering existing entries."""
    preserved_cards: List[dict] = []
    known_names: Set[str] = set()
    used_ids: Set[str] = set()

    for raw_card in existing_catalog.get("cards", []):
        card = dict(raw_card)
        if not card.get("pack"):
            card["pack"] = "核心"
        preserved_cards.append(card)
        used_ids.add(card["id"])
        for nm in [card.get("name_zh", ""), *card.get("aliases", [])]:
            norm = str(nm).strip().lower()
            if norm:
                known_names.add(norm)

    normalized_choices = {n.strip().lower() for n in choice_names if str(n).strip()}
    card_tags_dict = tags_map.get("cardTags", tags_map) if isinstance(tags_map, dict) else {}

    # Order upstream packs so "核心" wins deduplication priority.
    ordered_packs = sorted(
        upstream_packs,
        key=lambda p: (0 if p.get("name") == "核心" else 1),
    )

    added_cards: List[dict] = []
    for pack_data in ordered_packs:
        pack_name = str(pack_data.get("name") or "核心").strip()
        for raw in pack_data.get("cards", []):
            name_zh = str(raw.get("id") or "").strip()
            tier = int(raw.get("level", 0) or 0)
            race = _RACE_MAP.get(str(raw.get("race") or ""), "")
            if not name_zh or not race or tier < 1 or tier > 6:
                continue

            norm_name = name_zh.lower()
            if norm_name in known_names or norm_name in normalized_choices:
                continue

            card_id = _make_card_id(race, name_zh, tier)
            if card_id in used_ids:
                # Disambiguate rare 8-hex hash collisions deterministically.
                card_id = f"{card_id}_{len(used_ids)}"

            raw_tags = card_tags_dict.get(name_zh, {})
            tags: List[str] = []
            if isinstance(raw_tags, dict):
                for key in raw_tags:
                    if key not in _RAW_RACE_TAG_KEYS and key not in tags:
                        tags.append(str(key))
            if pack_name != "核心" and pack_name not in tags:
                tags.append(pack_name)

            race_zh = _RACE_ZH.get(race, race)
            value = raw.get("value")
            value_txt = f"（参考战力 {int(value)}）" if value is not None else ""
            hint = f"{pack_name}卡池 · {race_zh}{tier}星卡牌{value_txt}"
            if tags:
                hint += f" · {', '.join(tags[:4])}"

            new_entry = {
                "id": card_id,
                "name_zh": name_zh,
                "name_en": name_zh,
                "aliases": [],
                "tier": tier,
                "race": race,
                "pack": pack_name,
                "tags": tags,
                "mechanic_hint": hint,
                "template_path": f"templates/cards/{card_id}.png",
            }
            added_cards.append(new_entry)
            known_names.add(norm_name)
            used_ids.add(card_id)

    merged = dict(existing_catalog)
    merged["map_version"] = "sc_tavern_cn_full_packs_v12"
    merged["cards"] = preserved_cards + added_cards
    return merged, len(added_cards)


def _collect_choice_names(choices_path: Path) -> Set[str]:
    if not choices_path.is_file():
        return set()
    data = json.loads(choices_path.read_text(encoding="utf-8"))
    names: Set[str] = set()
    for group in ("upgrades", "alliances"):
        for item in data.get(group, []):
            for nm in [item.get("name_zh", ""), *item.get("aliases", [])]:
                if str(nm).strip():
                    names.add(str(nm).strip())
    return names


def main() -> int:
    cards_path = ROOT_DIR / "data" / "cards" / "cards_cn.json"
    choices_path = ROOT_DIR / "data" / "choices" / "choices_cn.json"
    existing_catalog = json.loads(cards_path.read_text(encoding="utf-8"))
    choice_names = _collect_choice_names(choices_path)

    print(f"[INFO] 正在拉取开源星际酒馆全扩展包数据 ({len(UPSTREAM_PACK_FILES)} 个包)...")
    upstream_packs = [_fetch_json(UPSTREAM_BASE + fn) for fn in UPSTREAM_PACK_FILES]
    tags_map = _fetch_json(UPSTREAM_BASE + "tags.json")

    merged, added_count = merge_upstream_cards(
        existing_catalog=existing_catalog,
        upstream_packs=upstream_packs,
        tags_map=tags_map,
        choice_names=choice_names,
    )
    cards_path.write_text(
        json.dumps(merged, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"[OK] 卡池同步完成：新增 {added_count} 张，总计 {len(merged['cards'])} 张卡牌 -> {cards_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
