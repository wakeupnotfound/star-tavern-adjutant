"""Lazy-loading RapidOCR wrapper with small-crop upscaling and padding."""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

import cv2
import numpy as np


class LocalOcrEngine:
    """Pure local ONNX OCR engine using RapidOCR with safe lazy initialization."""

    def __init__(self) -> None:
        self._engine = None
        self._init_attempted = False
        self._available = False

    def _ensure_loaded(self) -> bool:
        if self._init_attempted:
            return self._available
        self._init_attempted = True
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore

            self._engine = RapidOCR()
            self._available = True
        except Exception:
            self._engine = None
            self._available = False
        return self._available

    @property
    def available(self) -> bool:
        return self._ensure_loaded()

    @staticmethod
    def _prepare_crop(crop: np.ndarray) -> np.ndarray:
        if crop.ndim == 2:
            crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        h, w = crop.shape[:2]
        scale = 1.0
        if h < 48 or w < 120:
            scale = min(3.0, max(2.0, 48.0 / max(1, h)))
        if scale > 1.01:
            crop = cv2.resize(
                crop,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_CUBIC,
            )
        return cv2.copyMakeBorder(crop, 12, 12, 12, 12, cv2.BORDER_REPLICATE)

    def read_lines(self, crop: np.ndarray) -> List[Tuple[str, float]]:
        if crop is None or crop.size == 0 or not self._ensure_loaded():
            return []
        prepared = self._prepare_crop(crop)
        try:
            result, _ = self._engine(prepared)
        except Exception:
            return []
        if not result:
            return []
        lines: List[Tuple[str, float]] = []
        for item in result:
            if len(item) >= 3:
                text = str(item[1]).strip()
                conf = float(item[2])
                if text:
                    lines.append((text, conf))
        return lines

    def read_text(self, crop: np.ndarray) -> Tuple[str, float]:
        lines = self.read_lines(crop)
        if not lines:
            return "", 0.0
        joined = " ".join(text for text, _ in lines)
        avg_conf = sum(conf for _, conf in lines) / len(lines)
        return joined, avg_conf

    def read_single_line_bright(
        self,
        crop: np.ndarray,
        thresh: int = 150,
    ) -> Tuple[str, float]:
        """Fast recognizer-only pass for tight bright-on-dark HUD numbers/fractions."""
        if crop is None or crop.size == 0 or not self._ensure_loaded():
            return "", 0.0
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        fg_ys, fg_xs = np.where(gray >= thresh)
        if len(fg_xs) == 0:
            return "", 0.0
        pad = 4
        x0 = max(0, int(fg_xs.min()) - pad)
        x1 = min(gray.shape[1], int(fg_xs.max()) + pad + 1)
        y0 = max(0, int(fg_ys.min()) - pad)
        y1 = min(gray.shape[0], int(fg_ys.max()) + pad + 1)
        tight = gray[y0:y1, x0:x1]
        _, bw = cv2.threshold(tight, thresh, 255, cv2.THRESH_BINARY_INV)
        h, w = bw.shape[:2]
        scale = min(3.0, max(2.0, 48.0 / max(1, h)))
        up = cv2.resize(
            bw,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_NEAREST,
        )
        padded = cv2.copyMakeBorder(up, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)
        try:
            out, _ = self._engine(padded, use_det=False, use_cls=False)
        except Exception:
            return "", 0.0
        if not out:
            return "", 0.0
        return str(out[0][0]).strip(), float(out[0][1])

    @staticmethod
    def parse_fraction(text: str) -> Optional[Tuple[int, int]]:
        match = re.search(r"(\d+)\s*/\s*(\d+)", text)
        if not match:
            return None
        return int(match.group(1)), int(match.group(2))

    @staticmethod
    def parse_int(text: str) -> Optional[int]:
        digits = re.findall(r"\d+", text)
        if not digits:
            return None
        return int("".join(digits))
