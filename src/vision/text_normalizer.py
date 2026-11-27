"""Compatibility re-export for Chinese OCR fuzzy normalization helpers."""

from src.core.text_normalizer import (
    fuzzy_match_key,
    levenshtein_distance,
    normalize_ocr_zh,
    similarity_ratio,
)

__all__ = [
    "fuzzy_match_key",
    "levenshtein_distance",
    "normalize_ocr_zh",
    "similarity_ratio",
]
