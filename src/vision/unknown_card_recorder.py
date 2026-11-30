"""Automatic runtime recorder for unrecognized cards + safe promotion into cards_cn.json (Plan C)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.core.config import GameDataRepository
from src.core.models import Race
from src.core.text_normalizer import normalize_ocr_zh
from src.vision.diagnostics import default_diagnostics_dir
from src.vision.models import DetectedPanel, PanelKind, VisionFrameResult

_UI_HUD_STOPWORDS = (
    "选择卡牌",
    "三连奖励",
    "加入联盟",
    "酒馆等级",
    "升级费用",
    "刷新",
    "冻结",
    "出售",
    "锁定",
    "沙盒",
    "单人",
    "作战",
    "模式",
    "玩家",
    "回合",
    "晶体矿",
    "瓦斯",
    "战力",
    "请选择",
    "部署栏",
    "商店",
)

_CARD_PANEL_KINDS = {
    PanelKind.SHOP_DETAIL,
    PanelKind.BOARD_DETAIL,
    PanelKind.TRIPLE_MODAL,
    PanelKind.MUTATION_MODAL,
}

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_ASCII_CARD_RE = re.compile(r"^[A-Za-z0-9]{2,6}$")


def resolve_unknown_cards_path(custom_path: Optional[Path] = None) -> Path:
    """Resolve storage path for runtime-captured unknown cards."""
    if custom_path is not None:
        return Path(custom_path)
    env_path = os.environ.get("STARTAVERN_UNKNOWN_CARDS_PATH")
    if env_path:
        return Path(env_path)
    return default_diagnostics_dir() / "unknown_cards.json"


def _clean_display_title(raw_title: str) -> str:
    cleaned = re.sub(r"^\s*[\d?？]+\s*", "", raw_title or "").strip()
    cleaned = cleaned.replace("?", "").replace("？", "")
    return cleaned.strip(" \t\r\n#*·，。、？！?!\"'“”‘’—-[]【】()（）:：")


def _is_plausible_card_title(cleaned: str) -> bool:
    if not cleaned or not (2 <= len(cleaned) <= 14):
        return False
    if any(tok in cleaned for tok in _UI_HUD_STOPWORDS):
        return False
    cjk_count = len(_CJK_RE.findall(cleaned))
    if cjk_count >= 2:
        return True
    return bool(_ASCII_CARD_RE.match(cleaned))


def _infer_race_from_desc(desc: str) -> Race:
    if any(kw in desc for kw in ("水晶塔", "折跃", "能量强度", "圣堂", "星灵")):
        return Race.PROTOSS
    if any(kw in desc for kw in ("反应堆", "实验室", "陆战队员", "挂件", "机枪兵")):
        return Race.TERRAN
    if any(kw in desc for kw in ("孵化", "注卵", "虫卵", "跳虫", "异虫")):
        return Race.ZERG
    return Race.NEUTRAL


def _infer_race_and_tier(
    panel: Optional[DetectedPanel],
    result: VisionFrameResult,
) -> Tuple[Race, int]:
    fallback_tier = max(1, min(6, result.hud.tavern_tier or 1))
    if panel is not None:
        badges = (
            result.shop_badges
            if panel.kind == PanelKind.SHOP_DETAIL
            else result.board_badges
            if panel.kind == PanelKind.BOARD_DETAIL
            else []
        )
        if badges:
            pcx = panel.rect.x + panel.rect.width / 2.0
            pcy = panel.rect.y + panel.rect.height / 2.0
            best = min(
                badges,
                key=lambda b: ((b.center_x - pcx) ** 2 + (b.center_y - pcy) ** 2) ** 0.5,
            )
            dist = ((best.center_x - pcx) ** 2 + (best.center_y - pcy) ** 2) ** 0.5
            if dist <= 260.0:
                return best.race, max(1, min(6, best.tier))
        return _infer_race_from_desc(panel.raw_desc or ""), fallback_tier
    return Race.NEUTRAL, fallback_tier


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_path, path)


class UnknownCardRecorder:
    """Thread-safe recorder capturing unrecognized card titles during live play."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = resolve_unknown_cards_path(path)
        self._lock = threading.RLock()
        self._entries: Dict[str, dict] = {}
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not self.path.is_file():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            entries = raw.get("entries", {}) if isinstance(raw, dict) else {}
            if isinstance(entries, dict):
                self._entries = {str(k): dict(v) for k, v in entries.items() if isinstance(v, dict)}
        except Exception:
            self._entries = {}

    def _save_locked(self) -> None:
        payload = {
            "schema_version": "1.0.0",
            "entries": self._entries,
        }
        _atomic_write_json(self.path, payload)

    def _record_candidate(
        self,
        raw_title: str,
        panel_kind: str,
        sample_desc: str,
        race: Race,
        tier: int,
        repo: GameDataRepository,
    ) -> Optional[str]:
        display_name = _clean_display_title(raw_title)
        norm = normalize_ocr_zh(raw_title)
        if not _is_plausible_card_title(display_name) or not norm:
            return None

        # Skip anything already recognized in card, upgrade, or alliance catalogs.
        if (
            repo.find_card_by_name(display_name) is not None
            or repo.find_card_by_name(norm) is not None
            or repo.find_upgrade_by_name(display_name) is not None
            or repo.find_alliance_by_name(display_name) is not None
        ):
            return None

        # Repair obvious normalized glyphs while preserving ASCII uppercase like SCV.
        canonical_name = display_name if _ASCII_CARD_RE.match(display_name) else display_name
        now_iso = datetime.now().isoformat(timespec="seconds")

        with self._lock:
            self._ensure_loaded()
            existing = self._entries.get(canonical_name)
            if existing is None:
                self._entries[canonical_name] = {
                    "name_zh": canonical_name,
                    "inferred_race": race.value,
                    "inferred_tier": tier,
                    "seen_count": 1,
                    "panel_kind": panel_kind,
                    "sample_desc": (sample_desc or "").strip()[:120],
                    "first_seen": now_iso,
                    "last_seen": now_iso,
                    "status": "pending",
                }
                self._save_locked()
                return canonical_name

            new_count = int(existing.get("seen_count", 0)) + 1
            existing["seen_count"] = new_count
            existing["last_seen"] = now_iso
            if race != Race.NEUTRAL and existing.get("inferred_race") == Race.NEUTRAL.value:
                existing["inferred_race"] = race.value
            if sample_desc and not existing.get("sample_desc"):
                existing["sample_desc"] = sample_desc.strip()[:120]
            if new_count in {1, 3, 10}:
                self._save_locked()
            return None

    def record_from_vision_result(
        self,
        result: VisionFrameResult,
        repo: GameDataRepository,
    ) -> List[str]:
        """Inspect panels and deploy banner for unknown cards; return newly discovered titles."""
        newly_discovered: List[str] = []

        for panel in result.panels:
            if panel.kind in _CARD_PANEL_KINDS and panel.card_id is None and panel.raw_title:
                race, tier = _infer_race_and_tier(panel, result)
                added = self._record_candidate(
                    raw_title=panel.raw_title,
                    panel_kind=panel.kind.value,
                    sample_desc=panel.raw_desc,
                    race=race,
                    tier=tier,
                    repo=repo,
                )
                if added:
                    newly_discovered.append(added)

        if result.hud.deploy_card_name:
            added = self._record_candidate(
                raw_title=result.hud.deploy_card_name,
                panel_kind="deploy_banner",
                sample_desc="",
                race=Race.NEUTRAL,
                tier=max(1, min(6, result.hud.tavern_tier or 1)),
                repo=repo,
            )
            if added:
                newly_discovered.append(added)

        return newly_discovered

    def pending_count(self) -> int:
        with self._lock:
            self._ensure_loaded()
            return sum(1 for v in self._entries.values() if v.get("status") == "pending")

    def list_pending(self, min_seen: int = 1) -> List[dict]:
        with self._lock:
            self._ensure_loaded()
            return [
                dict(v)
                for v in self._entries.values()
                if v.get("status") == "pending" and int(v.get("seen_count", 0)) >= min_seen
            ]

    def merge_into_catalog(self, catalog_path: Path, min_seen: int = 1) -> int:
        """Promote pending recorded cards into `catalog_path` (`cards_cn.json`) and mark merged."""
        with self._lock:
            self._ensure_loaded()
            eligible = [
                v
                for v in self._entries.values()
                if v.get("status") == "pending" and int(v.get("seen_count", 0)) >= min_seen
            ]
            if not eligible:
                return 0

            catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
            cards = list(catalog.get("cards", []))
            known_names = {
                str(nm).strip().lower()
                for c in cards
                for nm in [c.get("name_zh", ""), *c.get("aliases", [])]
                if str(nm).strip()
            }
            used_ids = {c["id"] for c in cards}

            promoted = 0
            for entry in eligible:
                name_zh = str(entry.get("name_zh") or "").strip()
                if not name_zh:
                    entry["status"] = "ignored"
                    continue
                if name_zh.lower() in known_names:
                    entry["status"] = "merged"
                    continue

                race_val = str(entry.get("inferred_race") or Race.NEUTRAL.value)
                if race_val not in {r.value for r in Race}:
                    race_val = Race.NEUTRAL.value
                tier = max(1, min(6, int(entry.get("inferred_tier") or 1)))
                digest = hashlib.md5(name_zh.encode("utf-8")).hexdigest()[:8]
                card_id = f"tavern_auto_{race_val.lower()}_{digest}_t{tier}"
                if card_id in used_ids:
                    card_id = f"{card_id}_{len(used_ids)}"

                hint = str(entry.get("sample_desc") or "").strip() or "对局自动收录卡牌"
                cards.append(
                    {
                        "id": card_id,
                        "name_zh": name_zh,
                        "name_en": name_zh,
                        "aliases": [],
                        "tier": tier,
                        "race": race_val,
                        "pack": "自动收录",
                        "tags": ["自动收录"],
                        "mechanic_hint": hint,
                        "template_path": f"templates/cards/{card_id}.png",
                    }
                )
                used_ids.add(card_id)
                known_names.add(name_zh.lower())
                entry["status"] = "merged"
                promoted += 1

            if promoted > 0:
                catalog["cards"] = cards
                _atomic_write_json(catalog_path, catalog)
            self._save_locked()
            return promoted
