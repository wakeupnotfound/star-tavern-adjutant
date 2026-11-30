"""Unified dual-engine vision pipeline (template matching + RapidOCR)."""

from __future__ import annotations

import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.core.config import GameDataRepository
from src.core.models import BoardSnapshot, Card, DetectedCard, GamePhase, PixelRect, Race
from src.core.platform import imread_unicode
from src.vision.badge_detector import BadgeDetector
from src.vision.hud_reader import HudReader
from src.vision.models import DetectedBadge, DetectedPanel, PanelKind, VisionFrameResult
from src.vision.ocr_engine import LocalOcrEngine
from src.vision.panel_detector import PanelDetector
from src.vision.phase_detector import PhaseDetector
from src.vision.smoother import TemporalSmoother


def _clean_title_for_lookup(raw_title: str) -> str:
    # Strip leading tier/option indices (e.g. "1 虔信者", "5 黄金舰队", "?") and trailing punctuation.
    cleaned = re.sub(r"^\s*[\d?？]+\s*", "", raw_title or "").strip()
    cleaned = cleaned.replace("?", "").replace("？", "").strip(" \t\r\n，。、？！·“”\"'—")
    return cleaned


class VisionPipeline:
    """Transforms a raw client-area BGR frame into a structured VisionFrameResult."""

    def __init__(
        self,
        repo: GameDataRepository,
        templates_dir: Optional[Path] = None,
        enable_ocr: bool = True,
        smooth_window: int = 1,
    ) -> None:
        self.repo = repo
        self.templates_dir = Path(templates_dir) if templates_dir else (repo.data_dir / "templates")
        self.enable_ocr = enable_ocr

        self.ocr = LocalOcrEngine()
        self.phase_detector = PhaseDetector(self.templates_dir)
        self.badge_detector = BadgeDetector(self.templates_dir)
        self.panel_detector = PanelDetector(self.ocr, known_title_matcher=self._is_known_panel_title)
        self.hud_reader = HudReader(repo.roi_bundle, self.ocr)
        self.smoother = TemporalSmoother(window_size=smooth_window)
        self._deploy_arrow_template = imread_unicode(
            self.templates_dir / "deploy_arrow.png",
            cv2.IMREAD_COLOR,
        )
        self._last_raw_phase: Optional[GamePhase] = None

    def _is_known_panel_title(self, kind: PanelKind, raw_title: str) -> bool:
        cleaned = _clean_title_for_lookup(raw_title)
        if not cleaned:
            return False
        if kind in {
            PanelKind.SHOP_DETAIL,
            PanelKind.BOARD_DETAIL,
            PanelKind.TRIPLE_MODAL,
            PanelKind.MUTATION_MODAL,
        }:
            if self._match_card_from_title(cleaned) is not None:
                return True
        if kind in {PanelKind.TRIPLE_MODAL, PanelKind.MUTATION_MODAL, PanelKind.UPGRADE_MODAL}:
            if self.repo.find_upgrade_by_name(cleaned) is not None:
                return True
        if kind == PanelKind.ALLIANCE_MODAL:
            if self.repo.find_alliance_by_name(cleaned) is not None:
                return True
            if any(kw in cleaned for kw in ("虔信者", "痛定思痛", "探寻真理", "永恒奥秘")):
                return True
        return False

    def _find_hero_id(self, hero_name: Optional[str]) -> Optional[str]:
        if not hero_name:
            return None
        norm = hero_name.strip().lower()
        for hero in self.repo.hero_catalog.heroes:
            key = hero.name_zh.strip().lower()
            if norm == key or norm in key or key in norm:
                return hero.id
        return None

    def _match_card_from_title(self, raw_title: str) -> Optional[Card]:
        cleaned = _clean_title_for_lookup(raw_title)
        if not cleaned:
            return None
        card = self.repo.find_card_by_name(cleaned)
        if card is not None:
            return card
        # Try token-by-token matching in case OCR merged adjacent icon text.
        for token in re.split(r"[\s·•]+", cleaned):
            if len(token) >= 2:
                card = self.repo.find_card_by_name(token)
                if card is not None:
                    return card
        return None

    @staticmethod
    def _bind_popup_to_badges(
        panel: DetectedPanel,
        badges: List[DetectedBadge],
        card: Card,
    ) -> Optional[int]:
        if not badges:
            return None
        px_cx = panel.rect.x + panel.rect.width // 2
        px_cy = panel.rect.y + panel.rect.height // 2
        matching = [b for b in badges if b.is_golden == panel.is_golden]
        pool = matching if matching else badges
        best = min(
            pool,
            key=lambda b: (b.center_x - px_cx) ** 2 + (b.center_y - px_cy) ** 2,
        )
        best.card_id = card.id
        best.card_name = card.name_zh
        return best.slot_index

    @staticmethod
    def _detect_active_hero_slot(frame: np.ndarray) -> Tuple[Optional[int], Optional[PixelRect]]:
        h, w = frame.shape[:2]
        sx, sy = w / 2560.0, h / 1440.0
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        box_w = max(20, int(round(210 * sx)))
        box_h = max(20, int(round(210 * sy)))
        border = max(3, int(round(8 * sy)))

        best_idx: Optional[int] = None
        best_rect: Optional[PixelRect] = None
        best_ratio = 0.0

        for i in range(8):
            x0 = max(0, int(round((419 + i * 216) * sx)))
            y0 = max(0, int(round(447 * sy)))
            x1 = min(w, x0 + box_w)
            y1 = min(h, y0 + box_h)
            if x1 - x0 < border * 2 or y1 - y0 < border * 2:
                continue
            patch = hsv[y0:y1, x0:x1]
            perim = np.zeros((patch.shape[0], patch.shape[1]), dtype=bool)
            perim[:border, :] = True
            perim[-border:, :] = True
            perim[:, :border] = True
            perim[:, -border:] = True
            cyan = (
                (patch[:, :, 0] >= 88)
                & (patch[:, :, 0] <= 105)
                & (patch[:, :, 1] >= 120)
                & (patch[:, :, 2] >= 180)
            )
            ratio = float(np.mean(cyan[perim]))
            if ratio > best_ratio:
                best_ratio = ratio
                best_idx = i
                best_rect = PixelRect(x=x0, y=y0, width=x1 - x0, height=y1 - y0)

        if best_ratio >= 0.20 and best_rect is not None:
            return best_idx, best_rect
        return None, None

    @staticmethod
    def _detect_deploy_slot_rects(
        frame: np.ndarray,
        deploy_arrow_template: Optional[np.ndarray] = None,
    ) -> List[PixelRect]:
        h, w = frame.shape[:2]
        sx, sy = w / 2560.0, h / 1440.0
        y_start = int(round(0.62 * h))
        y_end = int(round(0.82 * h))
        band = frame[y_start:y_end, :]

        centers: List[Tuple[int, int]] = []
        if deploy_arrow_template is not None and deploy_arrow_template.size > 0:
            tw = max(12, int(round(deploy_arrow_template.shape[1] * sy)))
            th = max(12, int(round(deploy_arrow_template.shape[0] * sy)))
            if band.shape[0] >= th and band.shape[1] >= tw:
                tmpl = cv2.resize(deploy_arrow_template, (tw, th), interpolation=cv2.INTER_AREA)
                res = cv2.matchTemplate(band, tmpl, cv2.TM_CCOEFF_NORMED).copy()
                min_gap_x = max(40, int(round(180 * sy)))
                raw_pts: List[Tuple[int, int]] = []
                while True:
                    _, val, _, loc = cv2.minMaxLoc(res)
                    if val < 0.52:
                        break
                    raw_pts.append((loc[0] + tw // 2, y_start + loc[1] + th // 2))
                    rx0 = max(0, loc[0] - min_gap_x)
                    rx1 = min(res.shape[1], loc[0] + min_gap_x)
                    res[:, rx0:rx1] = -1.0
                if raw_pts:
                    y_tol = max(12, int(round(28 * sy)))
                    best_row: List[Tuple[int, int]] = []
                    for _, cy in raw_pts:
                        row = [pt for pt in raw_pts if abs(pt[1] - cy) <= y_tol]
                        if len(row) > len(best_row):
                            best_row = row
                    centers = sorted(best_row or raw_pts, key=lambda pt: pt[0])

        if not centers:
            hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
            cyan = (
                (hsv[:, :, 0] >= 80)
                & (hsv[:, :, 0] <= 98)
                & (hsv[:, :, 1] >= 150)
                & (hsv[:, :, 2] >= 180)
            ).astype(np.uint8) * 255
            k = max(5, int(round(15 * sy)))
            cyan = cv2.morphologyEx(cyan, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
            contours, _ = cv2.findContours(cyan, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            min_dim = max(16, int(round(45 * min(sx, sy))))
            max_dim = max(48, int(round(140 * max(sx, sy))))
            for cnt in contours:
                rx, ry, rw, rh = cv2.boundingRect(cnt)
                if min_dim <= rw <= max_dim and min_dim <= rh <= max_dim:
                    centers.append((rx + rw // 2, y_start + ry + rh // 2))
            centers.sort(key=lambda pt: pt[0])

        pad_w = max(44, int(round(144 * sy)))
        pad_h = max(44, int(round(144 * sy)))
        rects: List[PixelRect] = []
        for cx, cy in centers:
            rx = max(0, min(w - 1, cx - pad_w // 2))
            ry = max(0, min(h - 1, cy - pad_h // 2))
            rw = min(pad_w, w - rx)
            rh = min(pad_h, h - ry)
            rects.append(PixelRect(x=rx, y=ry, width=max(1, rw), height=max(1, rh)))
        return rects

    def process_frame(
        self,
        frame: np.ndarray,
        capture_self_context: bool = True,
    ) -> VisionFrameResult:
        t0 = time.perf_counter()
        phase = self.phase_detector.detect(frame)
        hud = self.hud_reader.read_hud(
            frame,
            phase,
            enable_ocr=self.enable_ocr,
            capture_self_context=capture_self_context,
            read_deploy_banner=False,
        )

        shop_badges: List[DetectedBadge] = []
        board_badges: List[DetectedBadge] = []
        panels: List[DetectedPanel] = []
        shop_cards: List[DetectedCard] = []
        self_board: List[DetectedCard] = []
        self_hand: List[DetectedCard] = []
        board_race_counts: Dict[Race, int] = {}
        active_hero_slot_index: Optional[int] = None
        active_hero_rect: Optional[PixelRect] = None
        deploy_slot_rects: List[PixelRect] = []

        hero_id = self._find_hero_id(hud.hero_name)

        if phase == GamePhase.HERO_SELECT:
            active_hero_slot_index, active_hero_rect = self._detect_active_hero_slot(frame)

        if phase == GamePhase.TAVERN_PREP:
            panels = self.panel_detector.detect(frame, enable_ocr=self.enable_ocr)
            card_panel_kinds = {
                PanelKind.SHOP_DETAIL,
                PanelKind.BOARD_DETAIL,
                PanelKind.TRIPLE_MODAL,
                PanelKind.MUTATION_MODAL,
            }
            for panel in panels:
                if panel.kind in card_panel_kinds:
                    matched_card = self._match_card_from_title(panel.raw_title)
                    if matched_card is not None:
                        panel.card_id = matched_card.id
                        panel.card_name = matched_card.name_zh

            shop_badges, board_badges = self.badge_detector.detect(
                frame,
                exclude_rects=[p.rect for p in panels],
            )

            modal_kinds = {PanelKind.TRIPLE_MODAL, PanelKind.MUTATION_MODAL}
            if panels and panels[0].kind in modal_kinds:
                for idx, panel in enumerate(panels):
                    if panel.card_id:
                        shop_cards.append(
                            DetectedCard(
                                card_id=panel.card_id,
                                is_golden=panel.is_golden,
                                confidence=max(0.5, panel.confidence),
                                slot_index=idx,
                            )
                        )
            else:
                if len(panels) == 1 and panels[0].kind == PanelKind.BOARD_DETAIL and not panels[0].is_golden:
                    pr = panels[0].rect
                    pcx = pr.x + pr.width / 2.0
                    pcy = pr.y + pr.height / 2.0
                    min_shop = min(
                        (((b.center_x - pcx) ** 2 + (b.center_y - pcy) ** 2) ** 0.5 for b in shop_badges),
                        default=1e9,
                    )
                    min_board = min(
                        (((b.center_x - pcx) ** 2 + (b.center_y - pcy) ** 2) ** 0.5 for b in board_badges),
                        default=1e9,
                    )
                    is_shop_override = False
                    if not board_badges and shop_badges:
                        is_shop_override = True
                    elif shop_badges and min_shop + 40.0 < min_board and pr.y < int(round(0.55 * frame.shape[0])):
                        is_shop_override = True
                    elif panels[0].card_id and panels[0].card_id in self.repo.cards_by_id:
                        pcard = self.repo.cards_by_id[panels[0].card_id]
                        shop_sigs = {(b.race, b.tier) for b in shop_badges}
                        board_sigs = {(b.race, b.tier) for b in board_badges}
                        if (
                            (pcard.race, pcard.tier) in shop_sigs
                            and (pcard.race, pcard.tier) not in board_sigs
                            and pr.y < int(round(0.58 * frame.shape[0]))
                        ):
                            is_shop_override = True
                    if is_shop_override:
                        panels[0] = panels[0].model_copy(update={"kind": PanelKind.SHOP_DETAIL})

                for panel in panels:
                    if not panel.card_id:
                        continue
                    card = self.repo.cards_by_id[panel.card_id]
                    if panel.kind == PanelKind.SHOP_DETAIL:
                        bound_idx = self._bind_popup_to_badges(panel, shop_badges, card)
                        slot_idx = bound_idx if bound_idx is not None else len(shop_cards)
                        shop_cards.append(
                            DetectedCard(
                                card_id=card.id,
                                is_golden=panel.is_golden,
                                confidence=max(0.5, panel.confidence),
                                slot_index=slot_idx,
                            )
                        )
                    elif panel.kind == PanelKind.BOARD_DETAIL:
                        bound_idx = self._bind_popup_to_badges(panel, board_badges, card)
                        slot_idx = bound_idx if bound_idx is not None else len(self_board)
                        self_board.append(
                            DetectedCard(
                                card_id=card.id,
                                is_golden=panel.is_golden,
                                confidence=max(0.5, panel.confidence),
                                slot_index=slot_idx,
                            )
                        )

            # Aggregate board race counts from both visible board badges and identified board cards.
            badge_race_counter: Counter[Race] = Counter()
            for badge in board_badges:
                badge_race_counter[badge.race] += 3 if badge.is_golden else 1
            detail_race_counter: Counter[Race] = Counter()
            for item in self_board:
                card = self.repo.cards_by_id.get(item.card_id)
                if card is not None:
                    detail_race_counter[card.race] += 3 if item.is_golden else 1
            for race in set(badge_race_counter.keys()) | set(detail_race_counter.keys()):
                board_race_counts[race] = max(
                    badge_race_counter.get(race, 0),
                    detail_race_counter.get(race, 0),
                )

            has_choice_modal = bool(
                panels
                and panels[0].kind
                in {
                    PanelKind.TRIPLE_MODAL,
                    PanelKind.MUTATION_MODAL,
                    PanelKind.UPGRADE_MODAL,
                    PanelKind.ALLIANCE_MODAL,
                }
            )
            if not has_choice_modal:
                deploy_slot_rects = self._detect_deploy_slot_rects(
                    frame,
                    self._deploy_arrow_template,
                )

            if deploy_slot_rects and not hud.deploy_card_name and self.enable_ocr:
                recovered = self.hud_reader.read_deploy_card_name(frame, force=True)
                if recovered:
                    hud = hud.model_copy(update={"deploy_card_name": recovered})

            if hud.deploy_card_name:
                deploy_card = self.repo.find_card_by_name(hud.deploy_card_name)
                if deploy_card is not None:
                    self_hand.append(
                        DetectedCard(
                            card_id=deploy_card.id,
                            is_golden=False,
                            confidence=0.9,
                            slot_index=0,
                        )
                    )

        raw_snapshot = BoardSnapshot(
            phase=phase,
            round_num=hud.round_num,
            tavern_tier=hud.tavern_tier,
            minerals=hud.minerals,
            gas=hud.gas,
            hero_id=hero_id,
            shop_cards=shop_cards,
            self_board=self_board,
            self_hand=self_hand,
            board_race_counts=board_race_counts,
        )
        # Instant commit when modals, deploy prompts/slots, or active shop/hero phases appear so time-critical picks never lag.
        urgent = bool(panels or hud.deploy_card_name or deploy_slot_rects) or (
            phase in {GamePhase.TAVERN_PREP, GamePhase.HERO_SELECT}
            and phase != self._last_raw_phase
        )
        self._last_raw_phase = phase
        if urgent and self.smoother.window_size > 1:
            self.smoother.reset()
        smoothed_snapshot = self.smoother.push(raw_snapshot)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return VisionFrameResult(
            phase=smoothed_snapshot.phase,
            hud=hud,
            shop_badges=shop_badges,
            board_badges=board_badges,
            panels=panels,
            active_hero_slot_index=active_hero_slot_index,
            active_hero_rect=active_hero_rect,
            deploy_slot_rects=deploy_slot_rects,
            latency_ms=latency_ms,
            snapshot=smoothed_snapshot,
        )

    @staticmethod
    def build_highlight_rects(result: VisionFrameResult) -> Dict[int, PixelRect]:
        """Map slot_index -> live screen PixelRect (modals first, then shop badges)."""
        rects: Dict[int, PixelRect] = {}
        modal_kinds = {PanelKind.TRIPLE_MODAL, PanelKind.MUTATION_MODAL}
        if result.panels and result.panels[0].kind in modal_kinds:
            for idx, panel in enumerate(result.panels):
                rects[idx] = panel.rect
            return rects

        for badge in result.shop_badges:
            rects[badge.slot_index] = badge.card_rect
        for panel in result.panels:
            if panel.kind == PanelKind.SHOP_DETAIL and panel.card_id:
                for badge in result.shop_badges:
                    if badge.card_id == panel.card_id:
                        rects[badge.slot_index] = panel.rect
                        break
        return rects
