"""Fast 64-bit dHash frame-difference detector to skip redundant vision passes."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


class FrameChangeDetector:
    """Computes 64-bit difference hashes (dHash) to gate OCR/template matching."""

    def __init__(self, hash_size: int = 8, threshold: int = 4) -> None:
        if hash_size < 2:
            raise ValueError("hash_size must be >= 2")
        self.hash_size = hash_size
        self.threshold = threshold
        self._last_hash: Optional[int] = None

    def compute_dhash(self, frame: np.ndarray) -> int:
        if frame is None or frame.size == 0:
            raise ValueError("Cannot compute dHash on an empty frame")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        resized = cv2.resize(
            gray,
            (self.hash_size + 1, self.hash_size),
            interpolation=cv2.INTER_AREA,
        )
        diff = resized[:, 1:] > resized[:, :-1]
        value = 0
        for bit in diff.flatten():
            value = (value << 1) | int(bool(bit))
        return value

    @staticmethod
    def hamming_distance(hash_a: int, hash_b: int) -> int:
        return (hash_a ^ hash_b).bit_count()

    def has_changed(self, frame: np.ndarray) -> bool:
        current_hash = self.compute_dhash(frame)
        if self._last_hash is None:
            self._last_hash = current_hash
            return True
        dist = self.hamming_distance(self._last_hash, current_hash)
        if dist >= self.threshold:
            self._last_hash = current_hash
            return True
        return False

    def reset(self) -> None:
        self._last_hash = None
