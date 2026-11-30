"""External game data resolution and repository loading."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

from src.core.models import (
    Card,
    CardCatalog,
    ChoiceCatalog,
    ChoiceItem,
    Comp,
    CompCatalog,
    Hero,
    HeroCatalog,
    RoiProfileBundle,
)
from src.core.text_normalizer import fuzzy_match_key, normalize_ocr_zh


def resolve_data_dir(custom_dir: Optional[Path] = None) -> Path:
    """Locate the external `data/` directory across dev, env var, and PyInstaller builds."""
    candidates: List[Path] = []
    if custom_dir is not None:
        candidates.append(Path(custom_dir))

    env_dir = os.environ.get("STARTAVERN_DATA_DIR")
    if env_dir:
        candidates.append(Path(env_dir))

    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.append(exe_dir / "data")
        appdata = os.environ.get("APPDATA")
        if appdata:
            candidates.append(Path(appdata) / "StarTavernAdjutant" / "data")
        candidates.append(exe_dir / "_internal" / "data")
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.append(Path(meipass) / "data")

    repo_root = Path(__file__).resolve().parents[2]
    candidates.append(repo_root / "data")
    candidates.append(Path.cwd() / "data")

    for candidate in candidates:
        if candidate.is_dir() and (candidate / "roi_profiles.json").is_file():
            return candidate

    raise FileNotFoundError(
        "Unable to locate StarTavern Adjutant data directory. "
        f"Checked: {[str(c) for c in candidates]}"
    )


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


class GameDataRepository:
    """Loads and indexes cards, heroes, comps, and ROI profiles from external JSON files."""

    def __init__(self, data_dir: Optional[Path] = None) -> None:
        self.data_dir = resolve_data_dir(data_dir)
        self.card_catalog = CardCatalog.model_validate(
            _load_json(self.data_dir / "cards" / "cards_cn.json")
        )
        self.hero_catalog = HeroCatalog.model_validate(
            _load_json(self.data_dir / "heroes" / "heroes_cn.json")
        )
        self.comp_catalog = CompCatalog.model_validate(
            _load_json(self.data_dir / "comps" / "comps_cn.json")
        )
        self.roi_bundle = RoiProfileBundle.model_validate(
            _load_json(self.data_dir / "roi_profiles.json")
        )
        choices_path = self.data_dir / "choices" / "choices_cn.json"
        if choices_path.is_file():
            self.choice_catalog = ChoiceCatalog.model_validate(_load_json(choices_path))
        else:
            self.choice_catalog = ChoiceCatalog()

        self.cards_by_id: Dict[str, Card] = {}
        self.cards_by_tier: Dict[int, List[Card]] = {t: [] for t in range(1, 7)}
        self._card_name_index: Dict[str, Card] = {}
        self._rebuild_card_indexes()

        self.heroes_by_id: Dict[str, Hero] = {
            hero.id: hero for hero in self.hero_catalog.heroes
        }
        self.comps_by_id: Dict[str, Comp] = {
            comp.id: comp for comp in self.comp_catalog.comps
        }

    def _rebuild_card_indexes(self) -> None:
        self.cards_by_id.clear()
        self.cards_by_tier = {t: [] for t in range(1, 7)}
        self._card_name_index.clear()
        for card in self.card_catalog.cards:
            self.cards_by_id[card.id] = card
            self.cards_by_tier[card.tier].append(card)
            self._index_card_names(card)

    def reload_cards(self) -> int:
        """Reload `cards/cards_cn.json` from disk and rebuild lookup indexes in-place."""
        self.card_catalog = CardCatalog.model_validate(
            _load_json(self.data_dir / "cards" / "cards_cn.json")
        )
        self._rebuild_card_indexes()
        return len(self.cards_by_id)

    def _index_card_names(self, card: Card) -> None:
        names = [card.name_zh, card.name_en, *card.aliases]
        for raw_name in names:
            key = raw_name.strip().lower()
            if key:
                self._card_name_index[key] = card

    def get_card_pool_total(self, card_id: str) -> int:
        card = self.cards_by_id[card_id]
        if card.pool_count is not None:
            return card.pool_count
        tier_key = str(card.tier)
        if tier_key not in self.card_catalog.pool_size_by_tier:
            raise KeyError(f"Missing pool_size_by_tier entry for tier {tier_key}")
        return self.card_catalog.pool_size_by_tier[tier_key]

    def find_card_by_name(self, name: str) -> Optional[Card]:
        norm = normalize_ocr_zh(name)
        if not norm:
            return None
        if norm in self._card_name_index:
            return self._card_name_index[norm]
        # Avoid letting a partial card alias (e.g. "虚空") shadow an exact upgrade/alliance (e.g. "虚空水晶").
        for item in (*self.choice_catalog.upgrades, *self.choice_catalog.alliances):
            for cname in (item.name_zh, *item.aliases):
                if cname and cname.strip().lower() == norm:
                    return None
        return fuzzy_match_key(norm, self._card_name_index, min_ratio=0.74)

    @staticmethod
    def _find_choice_in_list(items: List[ChoiceItem], text: str) -> Optional[ChoiceItem]:
        normalized = normalize_ocr_zh(text)
        if not normalized:
            return None
        name_index: Dict[str, ChoiceItem] = {}
        for item in items:
            for name in (item.name_zh, *item.aliases):
                key = name.strip().lower()
                if key:
                    name_index[key] = item
                    if key == normalized or key in normalized or (len(normalized) >= 2 and normalized in key):
                        return item
        for item in items:
            if any(kw.lower() in normalized for kw in item.keywords if kw):
                return item
        return fuzzy_match_key(normalized, name_index, min_ratio=0.74)

    def find_upgrade_by_name(self, text: str) -> Optional[ChoiceItem]:
        return self._find_choice_in_list(self.choice_catalog.upgrades, text)

    def find_alliance_by_name(self, text: str) -> Optional[ChoiceItem]:
        return self._find_choice_in_list(self.choice_catalog.alliances, text)
