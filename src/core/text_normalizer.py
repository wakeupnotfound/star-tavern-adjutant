"""Anti-compression Chinese OCR normalizer and lightweight Levenshtein fuzzy matcher."""

from __future__ import annotations

import re
from typing import Dict, Optional, TypeVar

T = TypeVar("T")

# Empirically observed OCR confusions on compressed/low-DPI StarCraft Tavern frames.
_ZH_OCR_CONFUSIONS: Dict[str, str] = {
    "蟑娜": "蟑螂",
    "蛙螂": "蟑螂",
    "房信者": "虔信者",
    "虚信者": "虔信者",
    "阿塔尼期": "阿塔尼斯",
    "沃非尔德": "沃菲尔德",
    "扎加垃": "扎加拉",
    "菲尼克期": "菲尼克斯",
    "利维拍": "利维坦",
    "油骑兵": "游骑兵",
    "发屯站": "发电站",
    "折妖": "折跃",
    "巨象": "巨像",
    "雷鲁": "雷兽",
    "净化一刀": "净化一切",
    "力大专飞": "力大砖飞",
    "重构之売": "重构之壳",
    "攻城旦克": "攻城坦克",
    "虫洞网路": "虫洞网络",
}

_STRIP_PUNCT_CHARS = " \t\r\n#*·，。、？！?!\"'“”‘’—-[]【】()（）:："


def normalize_ocr_zh(text: str) -> str:
    """Clean OCR index noise and repair common compressed-glyph Chinese substitutions."""
    if not text:
        return ""
    cleaned = re.sub(r"^\s*[\d?？]+\s*", "", text).strip()
    cleaned = cleaned.replace("?", "").replace("？", "").strip(_STRIP_PUNCT_CHARS)
    for bad, good in _ZH_OCR_CONFUSIONS.items():
        if bad in cleaned:
            cleaned = cleaned.replace(bad, good)
    return cleaned.strip(_STRIP_PUNCT_CHARS).lower()


def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def similarity_ratio(a: str, b: str) -> float:
    max_len = max(len(a), len(b))
    if max_len == 0:
        return 1.0
    return 1.0 - (levenshtein_distance(a, b) / max_len)


def fuzzy_match_key(
    query: str,
    index: Dict[str, T],
    min_ratio: float = 0.74,
) -> Optional[T]:
    """Match normalized query against index via exact, longest substring, and Levenshtein fallback."""
    norm = normalize_ocr_zh(query)
    if not norm:
        return None

    if norm in index:
        return index[norm]

    best_item: Optional[T] = None
    best_len = -1
    for key, item in index.items():
        if len(key) < 2:
            continue
        if key in norm or (len(norm) >= 2 and norm in key):
            if len(key) > best_len:
                best_len = len(key)
                best_item = item
    if best_item is not None:
        return best_item

    if len(norm) < 2:
        return None

    candidates = [norm]
    if len(norm) >= 4:
        # Handle trailing single-char emblem OCR artifact (e.g. "孵化蟑螂家" -> "孵化蟑螂").
        candidates.append(norm[:-1])

    best_score = -1.0
    best_key_len = -1
    for cand in candidates:
        if cand in index:
            return index[cand]
        for key, item in index.items():
            if len(key) < 2:
                continue
            ratio = similarity_ratio(cand, key)
            if ratio >= min_ratio:
                if ratio > best_score or (abs(ratio - best_score) < 1e-6 and len(key) > best_key_len):
                    best_score = ratio
                    best_key_len = len(key)
                    best_item = item
    return best_item
