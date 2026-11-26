"""PySide6 transparent shop highlight layer and StarCraft-themed tactical sidebar."""

from __future__ import annotations

import sys
from typing import Dict, List, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from src.core.models import (
    CardPoolStatus,
    CompRecommendation,
    GamePhase,
    HighlightLevel,
    OverlayAnnotation,
    OverlayState,
    PixelRect,
    Race,
    ShopHighlight,
)
from src.vision.models import DetectedBadge


def _ui_font(size: int, bold: bool = False) -> QFont:
    if sys.platform == "darwin":
        family = "PingFang SC"
    elif sys.platform == "win32":
        family = "Microsoft YaHei"
    else:
        family = "Noto Sans CJK SC"
    return QFont(family, size, QFont.Bold if bold else QFont.Normal)


_WARNING_COLOR = QColor("#FB7185")


_LEVEL_COLORS: Dict[HighlightLevel, QColor] = {
    HighlightLevel.GOLD: QColor("#F5C542"),
    HighlightLevel.GREEN: QColor("#2ECC71"),
    HighlightLevel.BLUE: QColor("#38BDF8"),
}

_PHASE_LABELS: Dict[GamePhase, str] = {
    GamePhase.UNKNOWN: "待机检测中",
    GamePhase.LOBBY: "游戏大厅",
    GamePhase.HERO_SELECT: "选择指挥官",
    GamePhase.TAVERN_PREP: "酒馆备战",
    GamePhase.COMBAT: "战斗回合",
    GamePhase.GAME_OVER: "对局结束",
}

_RACE_SHORT: Dict[Race, str] = {
    Race.TERRAN: "人",
    Race.PROTOSS: "神",
    Race.ZERG: "虫",
    Race.NEUTRAL: "混",
}

_RACE_COLORS: Dict[Race, str] = {
    Race.TERRAN: "#38BDF8",
    Race.PROTOSS: "#F5C542",
    Race.ZERG: "#C084FC",
    Race.NEUTRAL: "#34D399",
}


class ShopHighlightLayer(QWidget):
    """Full-window transparent painting layer for on-screen recommendations and shop highlights."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self._highlights: List[ShopHighlight] = []
        self._rects: Dict[int, PixelRect] = {}
        self._annotations: List[OverlayAnnotation] = []
        self._badges: List[DetectedBadge] = []
        self._show_passive_badges: bool = False

    def set_data(
        self,
        highlights: List[ShopHighlight],
        rects: Dict[int, PixelRect],
        badges: Optional[List[DetectedBadge]] = None,
        show_passive_badges: bool = False,
    ) -> None:
        self._highlights = list(highlights)
        self._rects = dict(rects)
        self._annotations = []
        self._badges = list(badges) if badges else []
        self._show_passive_badges = show_passive_badges
        self.update()

    def set_annotations(
        self,
        annotations: List[OverlayAnnotation],
        badges: Optional[List[DetectedBadge]] = None,
        show_passive_badges: bool = False,
    ) -> None:
        self._annotations = list(annotations)
        self._badges = list(badges) if badges else []
        self._show_passive_badges = show_passive_badges
        self.update()

    def _draw_pill(
        self,
        painter: QPainter,
        x: int,
        y: int,
        w: int,
        h: int,
        text: str,
        border_color: QColor,
        text_color: QColor,
        bg_alpha: int = 235,
    ) -> None:
        path = QPainterPath()
        path.addRoundedRect(x, y, w, h, h / 2.0, h / 2.0)
        painter.fillPath(path, QColor(10, 16, 30, bg_alpha))
        painter.setPen(QPen(border_color, 1.5))
        painter.drawPath(path)
        painter.setPen(text_color)
        painter.drawText(x, y, w, h, Qt.AlignCenter, text)

    def _paint_annotation(self, painter: QPainter, ann: OverlayAnnotation) -> None:
        if ann.level == HighlightLevel.NONE and not ann.is_warning:
            return

        rect = ann.rect
        color = _WARNING_COLOR if ann.is_warning else _LEVEL_COLORS.get(ann.level, QColor("#38BDF8"))

        if ann.is_warning:
            painter.setPen(QPen(color, 2.0, Qt.DashLine))
            painter.setBrush(Qt.NoBrush)
            painter.drawRoundedRect(rect.x, rect.y, rect.width, rect.height, 10, 10)
        else:
            glow = QColor(color)
            glow.setAlpha(72)
            painter.setPen(QPen(glow, 7.0))
            painter.setBrush(Qt.NoBrush)
            painter.drawRoundedRect(rect.x, rect.y, rect.width, rect.height, 10, 10)

            painter.setPen(QPen(color, 2.5))
            painter.drawRoundedRect(rect.x, rect.y, rect.width, rect.height, 10, 10)

        title_font = _ui_font(11, bold=True)
        painter.setFont(title_font)
        tm = painter.fontMetrics()
        title_text = ann.title_badge
        if title_text:
            pill_w = min(max(80, tm.horizontalAdvance(title_text) + 22), max(220, self.width() - 16))
            pill_h = tm.height() + 10
            pill_x = max(8, min(self.width() - pill_w - 8, rect.x + (rect.width - pill_w) // 2))
            pill_y = rect.y - pill_h - 6 if (rect.y - pill_h - 6) >= 6 else rect.y + 6
            self._draw_pill(painter, pill_x, pill_y, pill_w, pill_h, title_text, color, color, 238)

        if ann.subtitle:
            sub_font = _ui_font(9, bold=False)
            painter.setFont(sub_font)
            sm = painter.fontMetrics()
            sub_w = min(max(90, sm.horizontalAdvance(ann.subtitle) + 20), max(280, self.width() - 16))
            sub_h = sm.height() + 8
            sub_x = max(8, min(self.width() - sub_w - 8, rect.x + (rect.width - sub_w) // 2))
            below_y = rect.y + rect.height + 6
            sub_y = (
                below_y
                if (below_y + sub_h) <= (self.height() - 6)
                else max(6, rect.y + rect.height - sub_h - 6)
            )
            sub_border = QColor(color)
            sub_border.setAlpha(165)
            self._draw_pill(
                painter,
                sub_x,
                sub_y,
                sub_w,
                sub_h,
                ann.subtitle,
                sub_border,
                QColor("#E2E8F0"),
                222,
            )

    def paintEvent(self, _event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)

        if self._show_passive_badges:
            badge_font = _ui_font(9, bold=True)
            painter.setFont(badge_font)
            for badge in self._badges:
                color = QColor("#F5C542") if badge.is_golden else QColor("#38BDF8")
                pen = QPen(color, 1.5, Qt.DashLine)
                painter.setPen(pen)
                painter.setBrush(Qt.NoBrush)
                br = badge.badge_rect
                painter.drawEllipse(br.x, br.y, br.width, br.height)

                tag = f"{badge.race.value[0]}·T{badge.tier}"
                if badge.is_golden:
                    tag += "★"
                painter.setPen(QColor("#E2E8F0"))
                painter.drawText(br.x, max(12, br.y - 4), tag)

        if self._annotations:
            for ann in self._annotations:
                self._paint_annotation(painter, ann)
            return

        label_font = _ui_font(10, bold=True)
        painter.setFont(label_font)
        metrics = painter.fontMetrics()

        for hl in self._highlights:
            if hl.level == HighlightLevel.NONE:
                continue
            rect = self._rects.get(hl.slot_index)
            if rect is None:
                continue

            color = _LEVEL_COLORS.get(hl.level)
            if color is None:
                continue

            glow = QColor(color)
            glow.setAlpha(60)
            painter.setPen(QPen(glow, 6))
            painter.setBrush(Qt.NoBrush)
            painter.drawRoundedRect(rect.x, rect.y, rect.width, rect.height, 10, 10)

            painter.setPen(QPen(color, 2.5))
            painter.drawRoundedRect(rect.x, rect.y, rect.width, rect.height, 10, 10)

            text = hl.badge_text or hl.card_name
            if not text:
                continue
            text_w = metrics.horizontalAdvance(text) + 18
            text_h = metrics.height() + 8
            pill_x = max(8, min(self.width() - text_w - 8, rect.x + max(0, (rect.width - text_w) // 2)))
            pill_y = max(4, rect.y - text_h - 4)
            self._draw_pill(painter, pill_x, pill_y, text_w, text_h, text, color, color, 230)


class TacticalSidebar(QFrame):
    """Collapsible right-docked StarCraft-themed tactical panel."""

    compLockToggled = Signal(str)
    poolAdjusted = Signal(str, int)
    matchResetRequested = Signal()
    collapseToggled = Signal(bool)
    interactiveToggled = Signal(bool)
    dragMoved = Signal(int, int)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("TacticalSidebar")
        self._collapsed = False
        self._interactive = True
        self._locked_comp_id: Optional[str] = None
        self._race_filter: Optional[Race] = None
        self._last_all_comps: List[CompRecommendation] = []
        self._filter_buttons: Dict[Optional[Race], QPushButton] = {}
        self._pool_buttons: List[QPushButton] = []
        self._drag_origin = None

        self.setFixedWidth(340)
        self._apply_style()
        self._build_ui()

    def _apply_style(self) -> None:
        border_color = "#F5C542" if self._interactive else "#2A4B7C"
        bg_alpha = 232 if self._interactive else 210
        self.setStyleSheet(
            f"""
            QFrame#TacticalSidebar {{
                background-color: rgba(11, 18, 32, {bg_alpha});
                border: 1px solid {border_color};
                border-radius: 10px;
                color: #E2E8F0;
            }}
            QLabel {{
                color: #E2E8F0;
                background: transparent;
            }}
            QLabel#MutedLabel {{
                color: #94A3B8;
                font-size: 11px;
            }}
            QLabel#SectionTitle {{
                color: #38BDF8;
                font-weight: bold;
                font-size: 12px;
            }}
            QFrame#CardBox {{
                background-color: rgba(18, 30, 52, 200);
                border: 1px solid #1E3A5F;
                border-radius: 6px;
            }}
            QPushButton {{
                background-color: rgba(30, 58, 95, 200);
                color: #E2E8F0;
                border: 1px solid #3B82F6;
                border-radius: 4px;
                padding: 2px 7px;
                font-size: 11px;
            }}
            QPushButton:hover {{
                background-color: rgba(59, 130, 246, 220);
            }}
            QPushButton:disabled {{
                background-color: rgba(30, 41, 59, 120);
                color: #64748B;
                border-color: #334155;
            }}
            """
        )

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # Header row
        header = QHBoxLayout()
        header.setSpacing(6)
        self.title_label = QLabel("星际酒馆副官")
        self.title_label.setStyleSheet("font-weight: bold; font-size: 13px; color: #38BDF8;")
        header.addWidget(self.title_label)
        header.addStretch(1)

        self.mode_badge = QLabel("可点击")
        self.mode_badge.setStyleSheet(
            "font-size: 10px; padding: 2px 6px; border-radius: 4px; "
            "background-color: rgba(46, 204, 113, 45); color: #2ECC71; border: 1px solid #2ECC71;"
        )
        header.addWidget(self.mode_badge)

        self.collapse_btn = QPushButton("收起")
        self.collapse_btn.setFixedWidth(44)
        self.collapse_btn.clicked.connect(self._on_collapse_clicked)
        header.addWidget(self.collapse_btn)
        root.addLayout(header)

        # Status bar
        self.status_label = QLabel("待机检测中 · T1 · R1")
        self.status_label.setStyleSheet("font-size: 11px; color: #CBD5E1;")
        root.addWidget(self.status_label)

        self.resource_label = QLabel("晶体矿 0/0 · 瓦斯 0/0")
        self.resource_label.setObjectName("MutedLabel")
        root.addWidget(self.resource_label)

        # Body container (hidden when collapsed)
        self.body_widget = QWidget()
        body_layout = QVBoxLayout(self.body_widget)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(8)

        # Current match persistent lineup card
        self.lineup_box = QFrame()
        self.lineup_box.setObjectName("CardBox")
        ln_lay = QVBoxLayout(self.lineup_box)
        ln_lay.setContentsMargins(8, 6, 8, 6)
        ln_lay.setSpacing(3)
        ln_top = QHBoxLayout()
        ln_title = QLabel("当前已识别阵容")
        ln_title.setObjectName("SectionTitle")
        self.reset_lineup_btn = QPushButton("新对局")
        self.reset_lineup_btn.setFixedHeight(20)
        self.reset_lineup_btn.setToolTip("清空当前对局记住的阵容与牌库计数")
        self.reset_lineup_btn.clicked.connect(self.matchResetRequested.emit)
        ln_top.addWidget(ln_title)
        ln_top.addStretch(1)
        ln_top.addWidget(self.reset_lineup_btn)
        ln_lay.addLayout(ln_top)
        self.lineup_detail = QLabel("空场开局 · 买牌部署后自动记忆当前阵容")
        self.lineup_detail.setWordWrap(True)
        self.lineup_detail.setStyleSheet("font-size: 11px; color: #FDE68A;")
        ln_lay.addWidget(self.lineup_detail)
        body_layout.addWidget(self.lineup_box)

        # Active detection card
        self.detection_box = QFrame()
        self.detection_box.setObjectName("CardBox")
        det_lay = QVBoxLayout(self.detection_box)
        det_lay.setContentsMargins(8, 6, 8, 6)
        det_lay.setSpacing(2)
        det_title = QLabel("实时局面识别")
        det_title.setObjectName("SectionTitle")
        self.detection_detail = QLabel("等待进入对局画面…")
        self.detection_detail.setWordWrap(True)
        self.detection_detail.setStyleSheet("font-size: 11px; color: #E2E8F0;")
        det_lay.addWidget(det_title)
        det_lay.addWidget(self.detection_detail)
        body_layout.addWidget(self.detection_box)

        # Scroll area for comps + pool
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setStyleSheet("background: transparent;")
        scroll_content = QWidget()
        scroll_content.setStyleSheet("background: transparent;")
        self.scroll_layout = QVBoxLayout(scroll_content)
        self.scroll_layout.setContentsMargins(0, 0, 2, 0)
        self.scroll_layout.setSpacing(8)

        self.comp_header = QLabel("推荐阵容 Top 6")
        self.comp_header.setObjectName("SectionTitle")
        self.scroll_layout.addWidget(self.comp_header)

        filter_row = QHBoxLayout()
        filter_row.setSpacing(4)
        filter_defs = [
            (None, "全部"),
            (Race.PROTOSS, "神族"),
            (Race.TERRAN, "人族"),
            (Race.ZERG, "虫族"),
            (Race.NEUTRAL, "混搭"),
        ]
        self._filter_buttons.clear()
        for race_opt, label in filter_defs:
            btn = QPushButton(label)
            btn.setFixedHeight(22)
            btn.clicked.connect(lambda _=False, r=race_opt: self.set_race_filter(r))
            self._filter_buttons[race_opt] = btn
            filter_row.addWidget(btn)
        self.scroll_layout.addLayout(filter_row)
        self._update_filter_styles()

        self.comps_container = QVBoxLayout()
        self.comps_container.setSpacing(6)
        self.scroll_layout.addLayout(self.comps_container)

        pool_header = QLabel("核心牌库余量追踪")
        pool_header.setObjectName("SectionTitle")
        self.scroll_layout.addWidget(pool_header)

        self.pool_container = QVBoxLayout()
        self.pool_container.setSpacing(4)
        self.scroll_layout.addLayout(self.pool_container)

        self.pool_note = QLabel("已观测上限估计（未计未遭遇对手手牌）")
        self.pool_note.setObjectName("MutedLabel")
        self.pool_note.setWordWrap(True)
        self.scroll_layout.addWidget(self.pool_note)
        self.scroll_layout.addStretch(1)

        scroll.setWidget(scroll_content)
        body_layout.addWidget(scroll, 1)

        self.hotkey_footer = QLabel("点击按钮可用 · 拖顶栏移动 · Ctrl+Shift+H 显隐")
        self.hotkey_footer.setObjectName("MutedLabel")
        self.hotkey_footer.setAlignment(Qt.AlignCenter)
        body_layout.addWidget(self.hotkey_footer)

        root.addWidget(self.body_widget, 1)

    def _on_collapse_clicked(self) -> None:
        self.set_collapsed(not self._collapsed)

    def set_collapsed(self, collapsed: bool) -> None:
        self._collapsed = collapsed
        self.body_widget.setVisible(not collapsed)
        self.collapse_btn.setText("展开" if collapsed else "收起")
        if collapsed:
            self.setFixedWidth(190)
            self.setFixedHeight(86)
        else:
            self.setFixedWidth(340)
            self.setMinimumHeight(0)
            self.setMaximumHeight(16777215)
        self.collapseToggled.emit(collapsed)

    def _update_filter_styles(self) -> None:
        for race_opt, btn in self._filter_buttons.items():
            active = race_opt == self._race_filter
            if active:
                btn.setStyleSheet(
                    "background-color: rgba(56, 189, 248, 70); color: #F8FAFC; "
                    "border: 1px solid #38BDF8; font-weight: bold;"
                )
            else:
                btn.setStyleSheet(
                    "background-color: rgba(20, 35, 62, 190); color: #94A3B8; "
                    "border: 1px solid #1E3A5F;"
                )

    def set_race_filter(self, race: Optional[Race]) -> None:
        self._race_filter = race
        self._update_filter_styles()
        self._render_comps(self._last_all_comps)

    def set_interactive_mode(self, interactive: bool) -> None:
        self._interactive = interactive
        if interactive:
            self.mode_badge.setText("可点击")
            self.mode_badge.setStyleSheet(
                "font-size: 10px; padding: 2px 6px; border-radius: 4px; "
                "background-color: rgba(46, 204, 113, 45); color: #2ECC71; border: 1px solid #2ECC71;"
            )
        else:
            self.mode_badge.setText("穿透锁定")
            self.mode_badge.setStyleSheet(
                "font-size: 10px; padding: 2px 6px; border-radius: 4px; "
                "background-color: rgba(245, 197, 66, 45); color: #F5C542; border: 1px solid #F5C542;"
            )
        for btn in self._pool_buttons:
            btn.setEnabled(interactive)
        self._apply_style()

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        if self._interactive and event.button() == Qt.LeftButton and event.position().y() <= 46:
            self._drag_origin = event.globalPosition().toPoint()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # type: ignore[override]
        if self._interactive and self._drag_origin is not None and (event.buttons() & Qt.LeftButton):
            cur = event.globalPosition().toPoint()
            delta = cur - self._drag_origin
            self._drag_origin = cur
            if delta.x() != 0 or delta.y() != 0:
                self.dragMoved.emit(delta.x(), delta.y())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # type: ignore[override]
        if self._drag_origin is not None:
            self._drag_origin = None
            event.accept()
            return
        super().mouseReleaseEvent(event)

    @staticmethod
    def _clear_layout(layout: QVBoxLayout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
            elif item.layout() is not None:
                TacticalSidebar._clear_layout(item.layout())  # type: ignore[arg-type]

    def update_state(self, state: OverlayState) -> None:
        self._locked_comp_id = state.locked_comp_id
        phase_text = _PHASE_LABELS.get(state.phase, state.phase.value)
        lat_suffix = f" · {state.parse_latency_ms:.0f}ms" if state.parse_latency_ms > 0 else ""
        self.status_label.setText(
            f"{phase_text} · T{state.tavern_tier} · R{state.round_num}{lat_suffix}"
        )
        self.resource_label.setText(
            f"晶体矿 {state.minerals}/{state.minerals_max} · "
            f"瓦斯 {state.gas}/{state.gas_max} · 战力 {state.combat_power}"
        )
        self.lineup_detail.setText(
            state.current_lineup_summary or "空场开局 · 买牌部署后自动记忆当前阵容"
        )

        det_lines: List[str] = []
        if state.active_panel_title:
            prefix = f"[{state.active_modal_kind}] " if state.active_modal_kind else ""
            det_lines.append(f"焦点卡牌：{prefix}{state.active_panel_title}")
        if state.detected_badges_summary:
            det_lines.append(" · ".join(state.detected_badges_summary[:6]))
        self.detection_detail.setText("\n".join(det_lines) if det_lines else "正常扫描商店与棋盘…")

        self._last_all_comps = list(state.all_comps or state.top_comps)
        self._render_comps(self._last_all_comps)
        self._render_pool(state.pool_watchlist)

    def _render_comps(self, comps: List[CompRecommendation]) -> None:
        self._clear_layout(self.comps_container)
        filtered = (
            [c for c in comps if c.race == self._race_filter]
            if self._race_filter is not None
            else list(comps)
        )
        if not filtered:
            empty = QLabel("当前筛选下暂无推荐阵容")
            empty.setObjectName("MutedLabel")
            self.comps_container.addWidget(empty)
            return

        shown = filtered[:6]
        self.comp_header.setText(
            f"推荐阵容 Top {len(shown)}"
            if self._race_filter is None
            else f"精选阵容 · {_RACE_SHORT[self._race_filter]} ({len(shown)})"
        )

        for comp in shown:
            card = QFrame()
            card.setObjectName("CardBox")
            lay = QVBoxLayout(card)
            lay.setContentsMargins(8, 6, 8, 6)
            lay.setSpacing(3)

            top = QHBoxLayout()
            race_tag = _RACE_SHORT.get(comp.race, "?")
            race_col = _RACE_COLORS.get(comp.race, "#94A3B8")
            badge_lbl = QLabel(race_tag)
            badge_lbl.setFixedWidth(18)
            badge_lbl.setAlignment(Qt.AlignCenter)
            badge_lbl.setStyleSheet(
                f"font-size: 10px; font-weight: bold; color: {race_col}; "
                f"border: 1px solid {race_col}; border-radius: 3px; padding: 1px;"
            )
            top.addWidget(badge_lbl)

            name = QLabel(f"{comp.comp_name} ({comp.match_score:.0f}%)")
            name.setStyleSheet("font-weight: bold; font-size: 12px; color: #F8FAFC;")
            top.addWidget(name, 1)

            lock_btn = QPushButton("已锁定" if comp.is_locked else "锁定")
            if comp.is_locked:
                lock_btn.setStyleSheet(
                    "background-color: rgba(245, 197, 66, 60); color: #F5C542; border-color: #F5C542;"
                )
            cid = comp.comp_id
            lock_btn.clicked.connect(lambda _=False, target=cid: self.compLockToggled.emit(target))
            top.addWidget(lock_btn)
            lay.addLayout(top)

            owned_str = "、".join(comp.owned_core) if comp.owned_core else "无"
            missing_str = "、".join(comp.missing_core[:3]) if comp.missing_core else "已齐"
            detail = QLabel(f"已有：{owned_str}\n缺口：{missing_str}")
            detail.setWordWrap(True)
            detail.setStyleSheet("font-size: 11px; color: #CBD5E1;")
            lay.addWidget(detail)

            if comp.entry_order_advice:
                order_txt = " → ".join(step.role.split(" ")[0] for step in comp.entry_order_advice[:3])
                order_lbl = QLabel(f"入场顺序：{order_txt}")
                order_lbl.setWordWrap(True)
                order_lbl.setStyleSheet("font-size: 10px; color: #38BDF8;")
                lay.addWidget(order_lbl)

            if comp.tips:
                tip_lbl = QLabel(comp.tips)
                tip_lbl.setWordWrap(True)
                tip_lbl.setStyleSheet("font-size: 10px; color: #94A3B8;")
                lay.addWidget(tip_lbl)

            self.comps_container.addWidget(card)

    def _render_pool(self, watchlist: List[CardPoolStatus]) -> None:
        self._clear_layout(self.pool_container)
        self._pool_buttons.clear()

        if not watchlist:
            empty = QLabel("锁定或触发推荐后展示核心卡余量")
            empty.setObjectName("MutedLabel")
            self.pool_container.addWidget(empty)
            return

        for status in watchlist[:6]:
            row_frame = QFrame()
            row_frame.setObjectName("CardBox")
            row = QHBoxLayout(row_frame)
            row.setContentsMargins(6, 4, 6, 4)
            row.setSpacing(4)

            pct = status.single_roll_prob * 100.0
            txt = QLabel(
                f"{status.card_name} (T{status.tier})\n"
                f"余 {status.remaining_estimate}/{status.total_count} · 单Roll {pct:.1f}%"
            )
            txt.setStyleSheet("font-size: 11px; color: #E2E8F0;")
            row.addWidget(txt, 1)

            minus_btn = QPushButton("-")
            minus_btn.setFixedWidth(24)
            minus_btn.setEnabled(self._interactive)
            plus_btn = QPushButton("+")
            plus_btn.setFixedWidth(24)
            plus_btn.setEnabled(self._interactive)

            card_id = status.card_id
            # Subtract remaining by increasing observed used (+1), add remaining (-1).
            minus_btn.clicked.connect(lambda _=False, cid=card_id: self.poolAdjusted.emit(cid, +1))
            plus_btn.clicked.connect(lambda _=False, cid=card_id: self.poolAdjusted.emit(cid, -1))
            self._pool_buttons.extend([minus_btn, plus_btn])

            row.addWidget(minus_btn)
            row.addWidget(plus_btn)
            self.pool_container.addWidget(row_frame)
