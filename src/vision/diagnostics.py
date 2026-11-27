"""One-click recognition diagnostics exporter (raw screenshot, annotated ROI overlay, and JSON report)."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np

from src.core.config import GameDataRepository
from src.core.models import HighlightLevel, OverlayState
from src.core.platform import (
    imwrite_unicode,
    normalized_to_pixel_rect,
    select_roi_profile,
)
from src.vision.models import VisionFrameResult


def default_diagnostics_dir() -> Path:
    """Resolve user-accessible diagnostics output folder across frozen Windows exe and dev."""
    if getattr(sys, "frozen", False):
        desktop = Path.home() / "Desktop"
        if desktop.is_dir():
            return desktop / "StarTavernAdjutant_Diagnostics"
    return Path.cwd() / "diagnostics"


def render_diagnostic_frame(
    frame: np.ndarray,
    vision_result: VisionFrameResult,
    state: OverlayState,
    repo: GameDataRepository,
) -> np.ndarray:
    """Render raw frame with all calibrated HUD ROIs, badges, panels, and final annotations."""
    canvas = frame.copy()
    h, w = canvas.shape[:2]
    profile = select_roi_profile(repo.roi_bundle, w, h)

    # 1. Calibrated HUD ROI boxes in thin cyan so aspect/offset drift is immediately visible.
    for key, norm in profile.hud_fields.items():
        px = normalized_to_pixel_rect(norm, w, h, profile.offset_x, profile.offset_y)
        cv2.rectangle(canvas, (px.x, px.y), (px.x + px.width, px.y + px.height), (255, 220, 40), 1)
        cv2.putText(
            canvas,
            key,
            (px.x, max(12, px.y - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 220, 40),
            1,
        )

    # 2. Top diagnostic summary bar.
    hud = vision_result.hud
    aspect = w / max(1, h)
    banner = (
        f"{w}x{h} ({aspect:.2f}) | {vision_result.phase.value} | T{hud.tavern_tier} R{hud.round_num} | "
        f"M:{hud.minerals}/{hud.minerals_max} G:{hud.gas}/{hud.gas_max} Upg:{state.upgrade_cost} | "
        f"Pwr:{hud.combat_power} ({hud.combat_self_power}v{hud.combat_opp_power}) | "
        f"{vision_result.latency_ms:.1f}ms | API:{state.sc2_api_connected}"
    )
    cv2.rectangle(canvas, (8, 8), (min(w - 8, 1700), 42), (9, 9, 11), -1)
    cv2.rectangle(canvas, (8, 8), (min(w - 8, 1700), 42), (56, 189, 248), 1)
    cv2.putText(canvas, banner, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (250, 250, 250), 1)

    # 3. Shop & board badges.
    for b in (*vision_result.shop_badges, *vision_result.board_badges):
        col = (66, 197, 245) if b.is_golden else (248, 189, 56)
        br = b.badge_rect
        cv2.rectangle(canvas, (br.x, br.y), (br.x + br.width, br.y + br.height), col, 2)
        tag = f"{b.row[0].upper()}{b.slot_index}:{b.race.value[0]}T{b.tier}({b.confidence:.2f})"
        cv2.putText(canvas, tag, (br.x, max(18, br.y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)

    # 4. 2D Card / Modal panels.
    for idx, p in enumerate(vision_result.panels):
        pr = p.rect
        pcol = (0, 215, 255) if p.is_golden else (80, 230, 120)
        cv2.rectangle(canvas, (pr.x, pr.y), (pr.x + pr.width, pr.y + pr.height), pcol, 3)
        lbl = f"{p.kind.value}#{idx} id={p.card_id or '-'} ({p.confidence:.2f})"
        cv2.putText(canvas, lbl, (pr.x + 4, max(20, pr.y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, pcol, 2)

    # 5. Final OverlayAnnotations.
    hl_colors = {
        HighlightLevel.GOLD: (66, 197, 245),
        HighlightLevel.GREEN: (113, 204, 46),
        HighlightLevel.BLUE: (248, 189, 56),
    }
    for ann in state.annotations:
        r = ann.rect
        acol = (133, 113, 251) if ann.is_warning else hl_colors.get(ann.level, (248, 189, 56))
        cv2.rectangle(canvas, (r.x, r.y), (r.x + r.width, r.y + r.height), acol, 4)

    return canvas


def export_diagnostic_bundle(
    frame: np.ndarray,
    vision_result: VisionFrameResult,
    state: OverlayState,
    repo: GameDataRepository,
    output_dir: Optional[Path] = None,
    prefix: Optional[str] = None,
) -> Dict[str, Path]:
    """Save raw PNG, ROI-annotated diagnostic PNG, and structured UTF-8 JSON report."""
    out_dir = Path(output_dir) if output_dir is not None else default_diagnostics_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = prefix or f"diag_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]}"

    raw_path = out_dir / f"{stamp}_raw.png"
    ann_path = out_dir / f"{stamp}_annotated.png"
    report_path = out_dir / f"{stamp}_report.json"

    annotated = render_diagnostic_frame(frame, vision_result, state, repo)
    if not imwrite_unicode(raw_path, frame):
        raise OSError(f"Failed to write diagnostic raw PNG: {raw_path}")
    if not imwrite_unicode(ann_path, annotated):
        raise OSError(f"Failed to write diagnostic annotated PNG: {ann_path}")

    h, w = frame.shape[:2]
    report = {
        "timestamp": datetime.now().isoformat(),
        "resolution": {"width": w, "height": h, "aspect_ratio": round(w / max(1, h), 4)},
        "phase": vision_result.phase.value,
        "latency_ms": vision_result.latency_ms,
        "sc2_api_connected": state.sc2_api_connected,
        "alive_players_count": state.alive_players_count,
        "scouting_opponent_id": state.scouting_opponent_id,
        "hud": vision_result.hud.model_dump(mode="json"),
        "upgrade_advice": state.upgrade_advice,
        "should_upgrade_now": state.should_upgrade_now,
        "current_lineup_summary": state.current_lineup_summary,
        "combat_matchup_summary": state.combat_matchup_summary,
        "shop_badges": [b.model_dump(mode="json") for b in vision_result.shop_badges],
        "board_badges": [b.model_dump(mode="json") for b in vision_result.board_badges],
        "panels": [p.model_dump(mode="json") for p in vision_result.panels],
        "top_comps": [
            {
                "comp_id": c.comp_id,
                "comp_name": c.comp_name,
                "match_score": c.match_score,
                "is_locked": c.is_locked,
            }
            for c in state.top_comps
        ],
        "annotations": [a.model_dump(mode="json") for a in state.annotations],
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "dir": out_dir,
        "raw": raw_path,
        "annotated": ann_path,
        "report": report_path,
    }
