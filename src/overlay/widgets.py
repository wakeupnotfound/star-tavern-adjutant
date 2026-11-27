"""PySide6 transparent shop highlight layer and 21st.dev-styled obsidian tactical sidebar."""

from __future__ import annotations

from typing import Dict, List, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen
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
    OpponentIntelSummary,
    OverlayAnnotation,
    OverlayState,
    PixelRect,
    Race,
    ShopHighlight,
)
from src.overlay.theme import (
    ACCENT_AMBER,
    ACCENT_EMERALD,
    ACCENT_SKY,
    SLIM_SCROLLBAR_QSS,
    TEXT_PRIMARY,
    KbdPill,
    MatchScoreBar,
    MetricTile,
    SpotlightCard,
    mono_font,
    ui_font,
)
from src.vision.models import DetectedBadge


def _ui_font(size: int, bold: bool = False) -> QFont:
    return ui_font(size, bold=bold)


_WARNING_COLOR = QColor("#FB7185")

_LEVEL_GRADIENTS: Dict[HighlightLevel, tuple[QColor, QColor]] = {
    HighlightLevel.GOLD: (QColor("#FDE68A"), QColor("#F59E0B")),
    HighlightLevel.GREEN: (QColor("#6EE7B7"), QColor("#10B981")),
    HighlightLevel.BLUE: (QColor("#7DD3FC"), QColor("#6366F1")),
}

_LEVEL_COLORS: Dict[HighlightLevel, QColor] = {
    HighlightLevel.GOLD: QColor("#FBBF24"),
    HighlightLevel.GREEN: QColor("#34D399"),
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
    Race.PROTOSS: "#FBBF24",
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
        bg_alpha: int = 238,
    ) -> None:
        radius = min(10.0, h / 2.0)
        path = QPainterPath()
        path.addRoundedRect(x, y, w, h, radius, radius)

        bg_grad = QLinearGradient(x, y, x, y + h)
        bg_grad.setColorAt(0.0, QColor(24, 24, 31, bg_alpha))
        bg_grad.setColorAt(1.0, QColor(9, 9, 13, min(252, bg_alpha + 8)))
        painter.fillPath(path, bg_grad)

        painter.setPen(QPen(border_color, 1.3))
        painter.drawPath(path)

        # Inner top specular hairline sheen
        painter.setPen(QPen(QColor(255, 255, 255, 42), 1.0))
        painter.drawLine(int(x + radius), y + 1, int(x + w - radius), y + 1)

        painter.setPen(text_color)
        painter.drawText(x, y, w, h, Qt.AlignCenter, text)

    @staticmethod
    def _draw_corner_reticles(painter: QPainter, rect: PixelRect, color: QColor) -> None:
        arm = max(10, min(18, min(rect.width, rect.height) // 8))
        bright = QColor(color).lighter(125)
        painter.setPen(QPen(bright, 2.8, Qt.SolidLine, Qt.RoundCap))
        x0, y0 = rect.x, rect.y
        x1, y1 = rect.x + rect.width, rect.y + rect.height
        # Top-left & Top-right
        painter.drawLine(x0, y0 + arm, x0, y0)
        painter.drawLine(x0, y0, x0 + arm, y0)
        painter.drawLine(x1 - arm, y0, x1, y0)
        painter.drawLine(x1, y0, x1, y0 + arm)
        # Bottom-left & Bottom-right
        painter.drawLine(x0, y1 - arm, x0, y1)
        painter.drawLine(x0, y1, x0 + arm, y1)
        painter.drawLine(x1 - arm, y1, x1, y1)
        painter.drawLine(x1, y1 - arm, x1, y1)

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
            glow.setAlpha(46)
            painter.setPen(QPen(glow, 8.0))
            painter.setBrush(Qt.NoBrush)
            painter.drawRoundedRect(rect.x, rect.y, rect.width, rect.height, 11, 11)

            c_start, c_end = _LEVEL_GRADIENTS.get(ann.level, (color, color))
            grad = QLinearGradient(rect.x, rect.y, rect.x + rect.width, rect.y + rect.height)
            grad.setColorAt(0.0, c_start)
            grad.setColorAt(1.0, c_end)
            painter.setPen(QPen(grad, 2.2))
            painter.drawRoundedRect(rect.x, rect.y, rect.width, rect.height, 11, 11)
            self._draw_corner_reticles(painter, rect, c_start)

        title_font = ui_font(11, bold=True)
        painter.setFont(title_font)
        tm = painter.fontMetrics()
        title_text = ann.title_badge
        if title_text:
            pill_w = min(max(84, tm.horizontalAdvance(title_text) + 24), max(240, self.width() - 16))
            pill_h = tm.height() + 10
            pill_x = max(8, min(self.width() - pill_w - 8, rect.x + (rect.width - pill_w) // 2))
            pill_y = rect.y - pill_h - 6 if (rect.y - pill_h - 6) >= 6 else rect.y + 6
            self._draw_pill(painter, pill_x, pill_y, pill_w, pill_h, title_text, color, color, 240)

        if ann.subtitle:
            sub_font = ui_font(9, bold=False)
            painter.setFont(sub_font)
            sm = painter.fontMetrics()
            sub_w = min(max(94, sm.horizontalAdvance(ann.subtitle) + 20), max(290, self.width() - 16))
            sub_h = sm.height() + 8
            sub_x = max(8, min(self.width() - sub_w - 8, rect.x + (rect.width - sub_w) // 2))
            below_y = rect.y + rect.height + 6
            sub_y = (
                below_y
                if (below_y + sub_h) <= (self.height() - 6)
                else max(6, rect.y + rect.height - sub_h - 6)
            )
            sub_border = QColor(255, 255, 255, 48) if not ann.is_warning else QColor(color)
            self._draw_pill(
                painter,
                sub_x,
                sub_y,
                sub_w,
                sub_h,
                ann.subtitle,
                sub_border,
                QColor("#E4E4E7"),
                228,
            )

    def paintEvent(self, _event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)

        if self._show_passive_badges:
            badge_font = ui_font(9, bold=True)
            painter.setFont(badge_font)
            for badge in self._badges:
                color = QColor("#FBBF24") if badge.is_golden else QColor("#38BDF8")
                pen = QPen(color, 1.5, Qt.DashLine)
                painter.setPen(pen)
                painter.setBrush(Qt.NoBrush)
                br = badge.badge_rect
                painter.drawEllipse(br.x, br.y, br.width, br.height)

                tag = f"{badge.race.value[0]}·T{badge.tier}"
                if badge.is_golden:
                    tag += "★"
                painter.setPen(QColor("#E4E4E7"))
                painter.drawText(br.x, max(12, br.y - 4), tag)

        if self._annotations:
            for ann in self._annotations:
                self._paint_annotation(painter, ann)
            return

        label_font = ui_font(10, bold=True)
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
            glow.setAlpha(48)
            painter.setPen(QPen(glow, 7))
            painter.setBrush(Qt.NoBrush)
            painter.drawRoundedRect(rect.x, rect.y, rect.width, rect.height, 10, 10)

            painter.setPen(QPen(color, 2.2))
            painter.drawRoundedRect(rect.x, rect.y, rect.width, rect.height, 10, 10)
            self._draw_corner_reticles(painter, rect, color)

            text = hl.badge_text or hl.card_name
            if not text:
                continue
            text_w = metrics.horizontalAdvance(text) + 20
            text_h = metrics.height() + 8
            pill_x = max(8, min(self.width() - text_w - 8, rect.x + max(0, (rect.width - text_w) // 2)))
            pill_y = max(4, rect.y - text_h - 4)
            self._draw_pill(painter, pill_x, pill_y, text_w, text_h, text, color, color, 236)


class TacticalSidebar(QFrame):
    """Collapsible right-docked 21st.dev obsidian glass tactical sidebar."""

    compLockToggled = Signal(str)
    poolAdjusted = Signal(str, int)
    matchResetRequested = Signal()
    diagnosticExportRequested = Signal()
    scoutTargetChanged = Signal(object)
    opponentEliminated = Signal(str)
    preferredRaceChanged = Signal(object)
    collapseToggled = Signal(bool)
    interactiveToggled = Signal(bool)
    dragMoved = Signal(int, int)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("TacticalSidebar")
        self._collapsed = False
        self._interactive = True
        self._locked_comp_id: Optional[str] = None
        self._scouting_opponent_id: Optional[str] = None
        self._alive_opponent_ids: List[str] = []
        self._race_filter: Optional[Race] = None
        self._preferred_race: Optional[Race] = None
        self._last_all_comps: List[CompRecommendation] = []
        self._filter_buttons: Dict[Optional[Race], QPushButton] = {}
        self._preferred_race_buttons: Dict[Optional[Race], QPushButton] = {}
        self._pool_buttons: List[QPushButton] = []
        self._drag_origin = None

        self.setFixedWidth(348)
        self._apply_style()
        self._build_ui()

    def _apply_style(self) -> None:
        border_color = "rgba(255, 255, 255, 32)" if self._interactive else "rgba(251, 191, 36, 150)"
        bg_alpha = 236 if self._interactive else 212
        self.setStyleSheet(
            f"""
            QFrame#TacticalSidebar {{
                background-color: rgba(9, 9, 11, {bg_alpha});
                border: 1px solid {border_color};
                border-radius: 14px;
                color: #FAFAFA;
            }}
            QLabel {{
                color: #E4E4E7;
                background: transparent;
            }}
            QLabel#MutedLabel {{
                color: #71717A;
                font-size: 11px;
            }}
            QLabel#SectionTitle {{
                color: #A1A1AA;
                font-weight: bold;
                font-size: 11px;
            }}
            QFrame#SegmentBar {{
                background-color: rgba(24, 24, 29, 225);
                border: 1px solid rgba(255, 255, 255, 18);
                border-radius: 8px;
            }}
            QFrame#PoolRow {{
                background-color: rgba(17, 18, 23, 215);
                border: 1px solid rgba(255, 255, 255, 18);
                border-radius: 8px;
            }}
            QPushButton {{
                background-color: rgba(39, 39, 42, 200);
                color: #FAFAFA;
                border: 1px solid rgba(255, 255, 255, 28);
                border-radius: 6px;
                padding: 2px 8px;
                font-size: 11px;
            }}
            QPushButton:hover {{
                background-color: rgba(63, 63, 70, 235);
                border-color: rgba(255, 255, 255, 65);
            }}
            QPushButton:disabled {{
                background-color: rgba(24, 24, 27, 120);
                color: #52525B;
                border-color: rgba(255, 255, 255, 10);
            }}
            {SLIM_SCROLLBAR_QSS}
            """
        )

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 11, 12, 10)
        root.setSpacing(8)

        # Header row
        header = QHBoxLayout()
        header.setSpacing(6)

        brand_dot = QLabel("◆")
        brand_dot.setStyleSheet("color: #38BDF8; font-size: 11px;")
        header.addWidget(brand_dot)

        self.title_label = QLabel("星际酒馆副官")
        self.title_label.setFont(ui_font(13, bold=True))
        self.title_label.setStyleSheet("color: #FAFAFA;")
        header.addWidget(self.title_label)
        header.addStretch(1)

        self.mode_badge = QLabel("● 可点击")
        self.mode_badge.setFont(ui_font(9, bold=True))
        self.mode_badge.setStyleSheet(
            "padding: 2px 7px; border-radius: 9px; "
            "background-color: rgba(52, 211, 153, 28); color: #34D399; "
            "border: 1px solid rgba(52, 211, 153, 95);"
        )
        header.addWidget(self.mode_badge)

        self.collapse_btn = QPushButton("收起")
        self.collapse_btn.setFixedWidth(44)
        self.collapse_btn.setFixedHeight(22)
        self.collapse_btn.clicked.connect(self._on_collapse_clicked)
        header.addWidget(self.collapse_btn)
        root.addLayout(header)

        # Compact status bar (+ collapsed resource fallback)
        self.status_label = QLabel("待机检测中 · T1 · R1")
        self.status_label.setFont(mono_font(10))
        self.status_label.setStyleSheet("color: #A1A1AA;")
        root.addWidget(self.status_label)

        self.resource_label = QLabel("晶体矿 0/0 · 瓦斯 0/0")
        self.resource_label.setObjectName("MutedLabel")
        self.resource_label.setVisible(False)
        root.addWidget(self.resource_label)

        # Body container (hidden when collapsed)
        self.body_widget = QWidget()
        body_layout = QVBoxLayout(self.body_widget)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(8)

        # 3-Column Bento Metric Strip
        metrics_row = QHBoxLayout()
        metrics_row.setSpacing(6)
        self.minerals_tile = MetricTile("晶体矿", ACCENT_SKY, "0/0")
        self.gas_tile = MetricTile("高能瓦斯", ACCENT_EMERALD, "0/0")
        self.power_tile = MetricTile("军团战力", ACCENT_AMBER, "0")
        metrics_row.addWidget(self.minerals_tile, 1)
        metrics_row.addWidget(self.gas_tile, 1)
        metrics_row.addWidget(self.power_tile, 1)
        body_layout.addLayout(metrics_row)

        # Tavern upgrade timing pill banner
        self.upgrade_banner = QLabel("升 T2 需 5 矿 · 备战自动评估升本时机")
        self.upgrade_banner.setWordWrap(True)
        self.upgrade_banner.setFont(ui_font(10, bold=True))
        self.upgrade_banner.setStyleSheet(
            "padding: 5px 9px; border-radius: 8px; "
            "background-color: rgba(24, 24, 29, 215); color: #A1A1AA; "
            "border: 1px solid rgba(255, 255, 255, 18);"
        )
        body_layout.addWidget(self.upgrade_banner)

        # Scroll area holding lineup + detection + comps + pool
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setStyleSheet("background: transparent;")
        scroll_content = QWidget()
        scroll_content.setStyleSheet("background: transparent;")
        self.scroll_layout = QVBoxLayout(scroll_content)
        self.scroll_layout.setContentsMargins(0, 0, 3, 0)
        self.scroll_layout.setSpacing(8)

        # Current match persistent lineup SpotlightCard
        self.lineup_box = SpotlightCard(accent_color=ACCENT_AMBER, highlighted=True, radius=10)
        ln_lay = QVBoxLayout(self.lineup_box)
        ln_lay.setContentsMargins(10, 8, 10, 8)
        ln_lay.setSpacing(4)
        ln_top = QHBoxLayout()
        ln_title = QLabel("当前已识别阵容")
        ln_title.setFont(ui_font(11, bold=True))
        ln_title.setStyleSheet("color: #FBBF24;")
        self.diag_export_btn = QPushButton("诊断")
        self.diag_export_btn.setFixedHeight(20)
        self.diag_export_btn.setToolTip("导出当前游戏画面与识别诊断图")
        self.diag_export_btn.clicked.connect(self.diagnosticExportRequested.emit)
        self.reset_lineup_btn = QPushButton("新对局")
        self.reset_lineup_btn.setFixedHeight(20)
        self.reset_lineup_btn.setToolTip("清空当前对局记住的阵容与牌库计数")
        self.reset_lineup_btn.clicked.connect(self.matchResetRequested.emit)
        ln_top.addWidget(ln_title)
        ln_top.addStretch(1)
        ln_top.addWidget(self.diag_export_btn)
        ln_top.addWidget(self.reset_lineup_btn)
        ln_lay.addLayout(ln_top)
        self.lineup_detail = QLabel("空场开局 · 买牌部署后自动记忆当前阵容")
        self.lineup_detail.setWordWrap(True)
        self.lineup_detail.setFont(ui_font(11))
        self.lineup_detail.setStyleSheet("color: #FEF3C7;")
        ln_lay.addWidget(self.lineup_detail)

        race_override_row = QHBoxLayout()
        race_override_row.setSpacing(4)
        race_override_lbl = QLabel("主玩：")
        race_override_lbl.setObjectName("MutedLabel")
        race_override_row.addWidget(race_override_lbl)
        self._preferred_race_buttons.clear()
        for race_opt, label in [
            (None, "自动"),
            (Race.TERRAN, "人族"),
            (Race.PROTOSS, "神族"),
            (Race.ZERG, "虫族"),
        ]:
            btn = QPushButton(label)
            btn.setFixedHeight(20)
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda _=False, r=race_opt: self.set_preferred_race(r))
            self._preferred_race_buttons[race_opt] = btn
            race_override_row.addWidget(btn, 1)
        ln_lay.addLayout(race_override_row)
        self._update_preferred_race_styles()
        self.scroll_layout.addWidget(self.lineup_box)

        # Prominent "Recommended Buys This Round" SpotlightCard
        self.buy_recommend_box = SpotlightCard(
            accent_color=ACCENT_EMERALD, highlighted=True, radius=10
        )
        buy_lay = QVBoxLayout(self.buy_recommend_box)
        buy_lay.setContentsMargins(10, 8, 10, 8)
        buy_lay.setSpacing(4)
        buy_title = QLabel("本轮推荐买牌")
        buy_title.setFont(ui_font(11, bold=True))
        buy_title.setStyleSheet("color: #34D399;")
        self.buy_recommend_detail = QLabel("识别阵容后显示当前回合推荐买牌卡名")
        self.buy_recommend_detail.setWordWrap(True)
        self.buy_recommend_detail.setFont(ui_font(11, bold=True))
        self.buy_recommend_detail.setStyleSheet("color: #ECFDF5;")
        buy_lay.addWidget(buy_title)
        buy_lay.addWidget(self.buy_recommend_detail)
        self.scroll_layout.addWidget(self.buy_recommend_box)

        # Active detection SpotlightCard
        self.detection_box = SpotlightCard(accent_color=ACCENT_SKY, radius=10)
        det_lay = QVBoxLayout(self.detection_box)
        det_lay.setContentsMargins(10, 8, 10, 8)
        det_lay.setSpacing(3)
        det_title = QLabel("实时局面识别")
        det_title.setObjectName("SectionTitle")
        self.detection_detail = QLabel("等待进入对局画面…")
        self.detection_detail.setWordWrap(True)
        self.detection_detail.setFont(ui_font(11))
        self.detection_detail.setStyleSheet("color: #D4D4D8;")
        det_lay.addWidget(det_title)
        det_lay.addWidget(self.detection_detail)
        self.scroll_layout.addWidget(self.detection_box)

        # Opponent Intel & Scouting SpotlightCard
        self.opponent_box = SpotlightCard(accent_color="#818CF8", radius=10)
        opp_lay = QVBoxLayout(self.opponent_box)
        opp_lay.setContentsMargins(10, 8, 10, 8)
        opp_lay.setSpacing(4)

        opp_top = QHBoxLayout()
        opp_top.setSpacing(5)
        opp_title = QLabel("对手情报 & 侦查")
        opp_title.setObjectName("SectionTitle")
        opp_top.addWidget(opp_title)

        self.api_status_badge = QLabel("画面追踪")
        self.api_status_badge.setFont(mono_font(8, bold=True))
        self.api_status_badge.setStyleSheet(
            "padding: 1px 5px; border-radius: 5px; "
            "background-color: rgba(255, 255, 255, 14); color: #A1A1AA; "
            "border: 1px solid rgba(255, 255, 255, 22);"
        )
        opp_top.addWidget(self.api_status_badge)
        opp_top.addStretch(1)

        self.scout_toggle_btn = QPushButton("侦查: 己方")
        self.scout_toggle_btn.setFixedHeight(20)
        self.scout_toggle_btn.setCursor(Qt.PointingHandCursor)
        self.scout_toggle_btn.setToolTip("切镜头查看对手前点此切换目标，不污染己方阵容并自动扣减牌库")
        self.scout_toggle_btn.clicked.connect(self._on_cycle_scout_clicked)
        opp_top.addWidget(self.scout_toggle_btn)
        opp_lay.addLayout(opp_top)

        self.opponent_hint_lbl = QLabel("正常视角记录己方；切镜头看对手时点右上按钮切换")
        self.opponent_hint_lbl.setWordWrap(True)
        self.opponent_hint_lbl.setFont(ui_font(10))
        self.opponent_hint_lbl.setStyleSheet("color: #A1A1AA;")
        opp_lay.addWidget(self.opponent_hint_lbl)

        self.opponents_container = QVBoxLayout()
        self.opponents_container.setSpacing(3)
        opp_lay.addLayout(self.opponents_container)
        self.scroll_layout.addWidget(self.opponent_box)

        # Comp recommendations section header + 21st.dev Segmented Control
        comp_hdr_row = QHBoxLayout()
        self.comp_header = QLabel("推荐阵容 Top 6")
        self.comp_header.setFont(ui_font(11, bold=True))
        self.comp_header.setStyleSheet("color: #FAFAFA;")
        comp_hdr_row.addWidget(self.comp_header)
        comp_hdr_row.addStretch(1)
        self.scroll_layout.addLayout(comp_hdr_row)

        seg_frame = QFrame()
        seg_frame.setObjectName("SegmentBar")
        filter_row = QHBoxLayout(seg_frame)
        filter_row.setContentsMargins(3, 3, 3, 3)
        filter_row.setSpacing(2)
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
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda _=False, r=race_opt: self.set_race_filter(r))
            self._filter_buttons[race_opt] = btn
            filter_row.addWidget(btn, 1)
        self.scroll_layout.addWidget(seg_frame)
        self._update_filter_styles()

        self.comps_container = QVBoxLayout()
        self.comps_container.setSpacing(6)
        self.scroll_layout.addLayout(self.comps_container)

        pool_header = QLabel("核心牌库余量追踪")
        pool_header.setObjectName("SectionTitle")
        self.scroll_layout.addWidget(pool_header)

        self.pool_container = QVBoxLayout()
        self.pool_container.setSpacing(5)
        self.scroll_layout.addLayout(self.pool_container)

        self.pool_note = QLabel("已按全牌库规模修正单次Roll概率（仅计已观测手牌/场面）")
        self.pool_note.setObjectName("MutedLabel")
        self.pool_note.setWordWrap(True)
        self.scroll_layout.addWidget(self.pool_note)
        self.scroll_layout.addStretch(1)

        scroll.setWidget(scroll_content)
        body_layout.addWidget(scroll, 1)

        # Subtle divider + keyboard shortcut keycaps footer
        sep = QFrame()
        sep.setFixedHeight(1)
        sep.setStyleSheet("background-color: rgba(255, 255, 255, 18);")
        body_layout.addWidget(sep)

        footer_row = QHBoxLayout()
        footer_row.setSpacing(4)
        footer_row.addStretch(1)
        footer_row.addWidget(KbdPill("Ctrl+Shift+H"))
        lbl_h = QLabel("显隐")
        lbl_h.setObjectName("MutedLabel")
        footer_row.addWidget(lbl_h)
        footer_row.addWidget(KbdPill("I"))
        lbl_i = QLabel("穿透")
        lbl_i.setObjectName("MutedLabel")
        footer_row.addWidget(lbl_i)
        footer_row.addWidget(KbdPill("Ctrl+Alt+K"))
        lbl_r = QLabel("校准")
        lbl_r.setObjectName("MutedLabel")
        footer_row.addWidget(lbl_r)
        footer_row.addStretch(1)
        body_layout.addLayout(footer_row)

        self.hotkey_footer = QLabel("Ctrl+Shift+H 显隐 · Ctrl+Shift+I 穿透 · Ctrl+Alt+K 校准")
        self.hotkey_footer.setVisible(False)
        root.addWidget(self.body_widget, 1)

    def _on_collapse_clicked(self) -> None:
        self.set_collapsed(not self._collapsed)

    def set_collapsed(self, collapsed: bool) -> None:
        self._collapsed = collapsed
        self.body_widget.setVisible(not collapsed)
        self.resource_label.setVisible(collapsed)
        self.collapse_btn.setText("展开" if collapsed else "收起")
        if collapsed:
            self.setFixedWidth(196)
            self.setFixedHeight(86)
        else:
            self.setFixedWidth(348)
            self.setMinimumHeight(0)
            self.setMaximumHeight(16777215)
        self.collapseToggled.emit(collapsed)

    @staticmethod
    def _apply_pill_style(btn: QPushButton, active: bool, active_accent: str = "#FAFAFA") -> None:
        if active:
            btn.setStyleSheet(
                f"""
                QPushButton {{
                    background-color: #27272A;
                    color: {active_accent};
                    border: 1px solid rgba(255, 255, 255, 48);
                    border-radius: 6px;
                    font-weight: bold;
                    font-size: 11px;
                    padding: 1px 4px;
                }}
                """
            )
        else:
            btn.setStyleSheet(
                """
                QPushButton {
                    background-color: transparent;
                    color: #A1A1AA;
                    border: 1px solid transparent;
                    border-radius: 6px;
                    font-size: 11px;
                    padding: 1px 4px;
                }
                QPushButton:hover {
                    color: #E4E4E7;
                    background-color: rgba(255, 255, 255, 10);
                }
                """
            )

    def _update_filter_styles(self) -> None:
        for race_opt, btn in self._filter_buttons.items():
            self._apply_pill_style(btn, race_opt == self._race_filter)

    def _update_preferred_race_styles(self) -> None:
        for race_opt, btn in self._preferred_race_buttons.items():
            accent = _RACE_COLORS.get(race_opt, "#FBBF24") if race_opt is not None else "#FBBF24"
            self._apply_pill_style(btn, race_opt == self._preferred_race, active_accent=accent)

    def set_preferred_race(self, race: Optional[Race]) -> None:
        self._preferred_race = race
        self._update_preferred_race_styles()
        self.preferredRaceChanged.emit(race)

    def set_race_filter(self, race: Optional[Race]) -> None:
        self._race_filter = race
        self._update_filter_styles()
        self._render_comps(self._last_all_comps)

    def set_interactive_mode(self, interactive: bool) -> None:
        self._interactive = interactive
        if interactive:
            self.mode_badge.setText("● 可点击")
            self.mode_badge.setStyleSheet(
                "padding: 2px 7px; border-radius: 9px; "
                "background-color: rgba(52, 211, 153, 28); color: #34D399; "
                "border: 1px solid rgba(52, 211, 153, 95);"
            )
        else:
            self.mode_badge.setText("穿透锁定")
            self.mode_badge.setStyleSheet(
                "padding: 2px 7px; border-radius: 9px; "
                "background-color: rgba(251, 191, 36, 30); color: #FBBF24; "
                "border: 1px solid rgba(251, 191, 36, 110);"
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
        self.minerals_tile.set_value(f"{state.minerals}/{state.minerals_max}")
        self.gas_tile.set_value(f"{state.gas}/{state.gas_max}")
        self.power_tile.set_value(f"{state.combat_power}")

        upg_text = state.upgrade_advice or (
            f"酒馆 T{state.tavern_tier}"
            + (f" · 升本费用 {state.upgrade_cost}" if state.upgrade_cost else "")
        )
        self.upgrade_banner.setText(upg_text)
        if state.should_upgrade_now:
            self.upgrade_banner.setStyleSheet(
                "padding: 5px 9px; border-radius: 8px; "
                "background-color: rgba(251, 191, 36, 36); color: #FDE68A; "
                "border: 1px solid rgba(251, 191, 36, 150);"
            )
        else:
            self.upgrade_banner.setStyleSheet(
                "padding: 5px 9px; border-radius: 8px; "
                "background-color: rgba(24, 24, 29, 215); color: #A1A1AA; "
                "border: 1px solid rgba(255, 255, 255, 18);"
            )

        self.lineup_detail.setText(
            state.current_lineup_summary or "空场开局 · 买牌部署后自动记忆当前阵容"
        )
        if state.preferred_race != self._preferred_race:
            self._preferred_race = state.preferred_race
            self._update_preferred_race_styles()
        if state.recommended_buy_items:
            self.buy_recommend_detail.setText("\n".join(state.recommended_buy_items))
        else:
            self.buy_recommend_detail.setText("识别/选择主阵容后显示当前可买核心卡名")

        det_lines: List[str] = []
        if state.active_panel_title:
            prefix = f"[{state.active_modal_kind}] " if state.active_modal_kind else ""
            det_lines.append(f"焦点卡牌：{prefix}{state.active_panel_title}")
        if state.detected_badges_summary:
            det_lines.append(" · ".join(state.detected_badges_summary[:6]))
        self.detection_detail.setText("\n".join(det_lines) if det_lines else "正常扫描商店与棋盘…")

        self._render_opponents(state)
        self._last_all_comps = list(state.all_comps or state.top_comps)
        self._render_comps(self._last_all_comps)
        self._render_pool(state.pool_watchlist)

    def _on_cycle_scout_clicked(self) -> None:
        pool = list(self._alive_opponent_ids) if self._alive_opponent_ids else ["opp_1", "opp_2", "opp_3"]
        if self._scouting_opponent_id is None:
            next_id: Optional[str] = pool[0]
        elif self._scouting_opponent_id not in pool:
            next_id = pool[0]
        else:
            idx = pool.index(self._scouting_opponent_id)
            next_id = None if (idx + 1 >= len(pool)) else pool[idx + 1]
        self.scoutTargetChanged.emit(next_id)

    def _render_opponents(self, state: OverlayState) -> None:
        self._scouting_opponent_id = state.scouting_opponent_id
        self._alive_opponent_ids = [o.opponent_id for o in state.opponent_summaries if o.alive]

        if state.sc2_api_connected:
            alive_txt = f"6119已连·存{state.alive_players_count or len(self._alive_opponent_ids) + 1}"
            self.api_status_badge.setText(alive_txt)
            self.api_status_badge.setStyleSheet(
                "padding: 1px 5px; border-radius: 5px; "
                "background-color: rgba(52, 211, 153, 24); color: #34D399; "
                "border: 1px solid rgba(52, 211, 153, 85);"
            )
        else:
            self.api_status_badge.setText("画面追踪")
            self.api_status_badge.setStyleSheet(
                "padding: 1px 5px; border-radius: 5px; "
                "background-color: rgba(255, 255, 255, 14); color: #A1A1AA; "
                "border: 1px solid rgba(255, 255, 255, 22);"
            )

        scout_name = ""
        if state.scouting_opponent_id:
            for o in state.opponent_summaries:
                if o.opponent_id == state.scouting_opponent_id:
                    scout_name = o.name
                    break
            scout_name = scout_name or state.scouting_opponent_id
            self.scout_toggle_btn.setText(f"侦查:{scout_name[:5]}")
            self.scout_toggle_btn.setStyleSheet(
                "background-color: rgba(251, 191, 36, 45); color: #FBBF24; "
                "border: 1px solid rgba(251, 191, 36, 150); font-weight: bold;"
            )
            self.opponent_box.set_accent("#FBBF24", highlighted=True)
            self.opponent_hint_lbl.setText(
                f"正在侦查「{scout_name}」：所见棋盘仅记入该对手，不污染己方"
            )
            self.opponent_hint_lbl.setStyleSheet("color: #FDE68A;")
        else:
            self.scout_toggle_btn.setText("侦查:己方")
            self.scout_toggle_btn.setStyleSheet("")
            self.opponent_box.set_accent("#818CF8", highlighted=False)
            if state.combat_matchup_summary:
                self.opponent_hint_lbl.setText(state.combat_matchup_summary)
                self.opponent_hint_lbl.setStyleSheet("color: #7DD3FC;")
            else:
                self.opponent_hint_lbl.setText("切视角看对手时点右上角「侦查」，不污染己方阵容")
                self.opponent_hint_lbl.setStyleSheet("color: #A1A1AA;")

        self._clear_layout(self.opponents_container)
        visible_opps = [
            o for o in state.opponent_summaries
            if (o.known_cards or o.dominant_race is not None or state.sc2_api_connected or not o.alive)
        ]
        for opp in visible_opps[:4]:
            row = QHBoxLayout()
            row.setSpacing(4)
            race_txt = f"[{_RACE_SHORT[opp.dominant_race]}]" if opp.dominant_race else ""
            cards_txt = "、".join(opp.known_cards[:2]) if opp.known_cards else (
                "未侦查" if opp.alive else "已淘汰(返池)"
            )
            lbl = QLabel(f"{opp.name} {race_txt} · {cards_txt}".strip())
            lbl.setFont(ui_font(9))
            lbl.setStyleSheet(
                "color: #D4D4D8;" if opp.alive else "color: #52525B; text-decoration: line-through;"
            )
            row.addWidget(lbl, 1)
            if opp.alive:
                elim_btn = QPushButton("淘汰")
                elim_btn.setFixedHeight(18)
                elim_btn.setStyleSheet("font-size: 9px; padding: 0px 5px;")
                oid = opp.opponent_id
                elim_btn.clicked.connect(lambda _=False, target=oid: self.opponentEliminated.emit(target))
                row.addWidget(elim_btn)
            self.opponents_container.addLayout(row)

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
            race_tag = _RACE_SHORT.get(comp.race, "?")
            race_col = _RACE_COLORS.get(comp.race, "#94A3B8")
            card = SpotlightCard(
                accent_color="#FBBF24" if comp.is_locked else race_col,
                highlighted=comp.is_locked,
                radius=10,
            )
            lay = QVBoxLayout(card)
            lay.setContentsMargins(10, 8, 10, 8)
            lay.setSpacing(4)

            top = QHBoxLayout()
            top.setSpacing(6)
            badge_lbl = QLabel(race_tag)
            badge_lbl.setFixedSize(20, 18)
            badge_lbl.setAlignment(Qt.AlignCenter)
            rc = QColor(race_col)
            badge_lbl.setStyleSheet(
                f"font-size: 10px; font-weight: bold; color: {race_col}; "
                f"background-color: rgba({rc.red()}, {rc.green()}, {rc.blue()}, 28); "
                f"border: 1px solid rgba({rc.red()}, {rc.green()}, {rc.blue()}, 120); "
                f"border-radius: 5px;"
            )
            top.addWidget(badge_lbl)

            name = QLabel(comp.comp_name)
            name.setFont(ui_font(12, bold=True))
            name.setStyleSheet(f"color: {TEXT_PRIMARY};")
            top.addWidget(name, 1)

            pct_lbl = QLabel(f"{comp.match_score:.0f}%")
            pct_lbl.setFont(mono_font(10, bold=True))
            pct_lbl.setStyleSheet(
                f"color: {'#FBBF24' if comp.is_locked or comp.match_score >= 75 else '#7DD3FC'};"
            )
            top.addWidget(pct_lbl)

            lock_btn = QPushButton("已锁定" if comp.is_locked else "锁定")
            lock_btn.setFixedHeight(21)
            lock_btn.setCursor(Qt.PointingHandCursor)
            if comp.is_locked:
                lock_btn.setStyleSheet(
                    "background-color: rgba(251, 191, 36, 42); color: #FBBF24; "
                    "border: 1px solid rgba(251, 191, 36, 150); font-weight: bold;"
                )
            else:
                lock_btn.setStyleSheet(
                    "background-color: rgba(39, 39, 42, 185); color: #D4D4D8; "
                    "border: 1px solid rgba(255, 255, 255, 26);"
                )
            cid = comp.comp_id
            lock_btn.clicked.connect(lambda _=False, target=cid: self.compLockToggled.emit(target))
            top.addWidget(lock_btn)
            lay.addLayout(top)

            lay.addWidget(MatchScoreBar(score=comp.match_score, locked=comp.is_locked))

            owned_str = "、".join(comp.owned_core) if comp.owned_core else "无"
            missing_str = "、".join(comp.missing_core[:3]) if comp.missing_core else "已齐"
            detail = QLabel(f"已有：{owned_str}\n缺口：{missing_str}")
            detail.setWordWrap(True)
            detail.setFont(ui_font(10))
            detail.setStyleSheet("color: #D4D4D8;")
            lay.addWidget(detail)

            if comp.entry_order_advice:
                order_txt = " → ".join(step.role.split(" ")[0] for step in comp.entry_order_advice[:3])
                order_lbl = QLabel(f"入场顺序：{order_txt}")
                order_lbl.setWordWrap(True)
                order_lbl.setFont(ui_font(10))
                order_lbl.setStyleSheet("color: #7DD3FC;")
                lay.addWidget(order_lbl)

            if comp.tips:
                tip_lbl = QLabel(comp.tips)
                tip_lbl.setWordWrap(True)
                tip_lbl.setFont(ui_font(9))
                tip_lbl.setStyleSheet("color: #71717A;")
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
            row_frame.setObjectName("PoolRow")
            row = QHBoxLayout(row_frame)
            row.setContentsMargins(8, 5, 8, 5)
            row.setSpacing(6)

            tier_pill = QLabel(f"T{status.tier}")
            tier_pill.setFont(mono_font(9, bold=True))
            tier_pill.setStyleSheet(
                "padding: 1px 5px; border-radius: 4px; "
                "background-color: rgba(56, 189, 248, 28); color: #38BDF8; "
                "border: 1px solid rgba(56, 189, 248, 80);"
            )
            row.addWidget(tier_pill)

            pct = status.single_roll_prob * 100.0
            txt = QLabel(
                f"{status.card_name} · 余 {status.remaining_estimate}/{status.total_count} · "
                f"Roll {pct:.1f}%"
            )
            txt.setFont(ui_font(10))
            txt.setStyleSheet("color: #E4E4E7;")
            row.addWidget(txt, 1)

            minus_btn = QPushButton("-")
            minus_btn.setFixedSize(22, 22)
            minus_btn.setEnabled(self._interactive)
            plus_btn = QPushButton("+")
            plus_btn.setFixedSize(22, 22)
            plus_btn.setEnabled(self._interactive)

            card_id = status.card_id
            # Subtract remaining by increasing observed used (+1), add remaining (-1).
            minus_btn.clicked.connect(lambda _=False, cid=card_id: self.poolAdjusted.emit(cid, +1))
            plus_btn.clicked.connect(lambda _=False, cid=card_id: self.poolAdjusted.emit(cid, -1))
            self._pool_buttons.extend([minus_btn, plus_btn])

            row.addWidget(minus_btn)
            row.addWidget(plus_btn)
            self.pool_container.addWidget(row_frame)
