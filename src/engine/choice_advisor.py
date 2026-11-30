"""Unified on-screen recommendation engine producing OverlayAnnotation across all 6 scenes."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from src.core.config import GameDataRepository
from src.core.models import (
    AnnotationKind,
    Comp,
    GamePhase,
    HighlightLevel,
    OverlayAnnotation,
    OverlayState,
    PixelRect,
    Race,
)
from src.core.platform import normalized_to_pixel_rect, select_roi_profile
from src.vision.models import DetectedBadge, DetectedPanel, PanelKind, VisionFrameResult

_RACE_ZH: Dict[Race, str] = {
    Race.PROTOSS: "神族",
    Race.TERRAN: "人族",
    Race.ZERG: "虫族",
    Race.NEUTRAL: "中立",
}


_DEFAULT_UPGRADE_COST: Dict[int, int] = {
    1: 5,
    2: 7,
    3: 8,
    4: 10,
    5: 11,
}

_OCCLUDING_MODAL_KINDS = {
    PanelKind.TRIPLE_MODAL,
    PanelKind.MUTATION_MODAL,
    PanelKind.UPGRADE_MODAL,
    PanelKind.ALLIANCE_MODAL,
}

_TERRAN_KEYWORDS = (
    "反应堆", "科技实验室", "陆战队员", "机枪", "坦克", "解放", "大和",
    "响尾蛇", "幽魂", "歌莉娅", "劫掠者", "医疗兵", "雷神", "恶火", "人族",
)
_PROTOSS_KEYWORDS = (
    "水晶塔", "虚空水晶塔", "折跃", "集结", "能量强度", "使徒", "追猎",
    "龙骑", "狂热者", "巨像", "不朽", "执政官", "航母", "神族",
)
_ZERG_KEYWORDS = (
    "孵化", "注卵", "虫卵", "异虫", "蟑螂", "破坏者", "刺蛇",
    "异龙", "雷兽", "跳虫", "潜伏者", "腐化", "虫族",
)


class ChoiceAdvisor:
    """Produces direct on-screen annotations for hero, modals, upgrades, alliance, deploy, upgrade button, and shop."""

    def __init__(self, repo: GameDataRepository) -> None:
        self.repo = repo

    def resolve_upgrade_cost(self, vision_result: VisionFrameResult) -> Optional[int]:
        tier = vision_result.hud.tavern_tier
        if tier >= 6:
            return 0
        if vision_result.hud.upgrade_cost is not None:
            return vision_result.hud.upgrade_cost
        return _DEFAULT_UPGRADE_COST.get(tier)

    def advise_tavern_upgrade(
        self,
        vision_result: VisionFrameResult,
        state: OverlayState,
    ) -> Tuple[bool, str, str]:
        """Return (should_upgrade_now, sidebar_summary, upgrade_button_subtitle)."""
        if vision_result.phase != GamePhase.TAVERN_PREP:
            return False, "进入备战阶段后自动评估升本时机", ""

        tier = vision_result.hud.tavern_tier
        if tier >= 6:
            return False, "酒馆已满级 T6 · 专注搜 6 星核心与三连", ""

        cost = self.resolve_upgrade_cost(vision_result)
        if cost is None:
            return False, f"当前 T{tier} · 等待识别升本费用", ""

        minerals = vision_result.hud.minerals
        round_num = vision_result.hud.round_num
        board_units = max(
            len(vision_result.snapshot.self_board),
            sum(vision_result.snapshot.board_race_counts.values()),
            len(vision_result.board_badges),
        )
        target_comp = self._resolve_target_comp(state)
        target_spike = target_comp.power_spike_tier if target_comp else 5

        if minerals < cost:
            need = cost - minerals
            return (
                False,
                f"升 T{tier + 1} 需 {cost} 矿（还差 {need} 矿）· 先买牌稳血",
                "",
            )

        rich_overflow = minerals >= (cost + 3)
        cheap_discount = cost <= (3 + tier)
        tempo_ready = False
        if tier == 1:
            tempo_ready = round_num >= 2 or board_units >= 1 or minerals >= cost + 2
        elif tier == 2:
            tempo_ready = round_num >= 4 or board_units >= 3 or cheap_discount
        elif tier == 3:
            tempo_ready = round_num >= 6 or cheap_discount or (target_spike >= 4 and board_units >= 4)
        elif tier == 4:
            tempo_ready = round_num >= 8 or cheap_discount or (target_spike >= 5 and board_units >= 5)
        elif tier == 5:
            tempo_ready = round_num >= 10 or cheap_discount or (target_spike >= 6 and board_units >= 5)

        if rich_overflow or cheap_discount or tempo_ready:
            rem = minerals - cost
            reason = (
                f"费{cost}矿 · 经济富余(余{rem}矿)"
                if rich_overflow
                else f"费{cost}矿 · 节奏达标，速升抢高星卡"
            )
            return (
                True,
                f"▲ 建议立即升本 T{tier}→T{tier + 1}（费{cost}矿 · 余{rem}矿）",
                reason,
            )

        return (
            False,
            f"可升 T{tier + 1}（费{cost}矿）· 建议先补战力稳血再升",
            "",
        )

    def _resolve_target_comp(self, state: OverlayState) -> Optional[Comp]:
        if state.locked_comp_id and state.locked_comp_id in self.repo.comps_by_id:
            return self.repo.comps_by_id[state.locked_comp_id]
        if state.top_comps:
            return self.repo.comps_by_id.get(state.top_comps[0].comp_id)
        return None

    @staticmethod
    def _resolve_dominant_race(
        vision_result: VisionFrameResult,
        target_comp: Optional[Comp],
        state: OverlayState,
    ) -> Optional[Race]:
        if state.locked_comp_id and target_comp is not None:
            return target_comp.race
        if state.preferred_race is not None:
            return state.preferred_race
        board_counts = {
            r: cnt
            for r, cnt in vision_result.snapshot.board_race_counts.items()
            if r != Race.NEUTRAL and cnt > 0
        }
        if board_counts:
            return max(board_counts.items(), key=lambda kv: kv[1])[0]
        if target_comp is not None:
            return target_comp.race
        return None

    def build_annotations(
        self,
        vision_result: VisionFrameResult,
        state: OverlayState,
        frame_shape: Optional[Tuple[int, int]] = None,
    ) -> List[OverlayAnnotation]:
        phase = vision_result.phase
        target_comp = self._resolve_target_comp(state)
        dom_race = self._resolve_dominant_race(vision_result, target_comp, state)

        if phase == GamePhase.HERO_SELECT:
            return self._annotate_hero_select(vision_result)

        if phase != GamePhase.TAVERN_PREP:
            return []

        panels = vision_result.panels
        if panels:
            kind = panels[0].kind
            if kind in {PanelKind.TRIPLE_MODAL, PanelKind.MUTATION_MODAL}:
                return self._annotate_card_modal(panels, target_comp, dom_race)
            if kind == PanelKind.UPGRADE_MODAL:
                return self._annotate_upgrade_modal(panels, dom_race)
            if kind == PanelKind.ALLIANCE_MODAL:
                return self._annotate_alliance_modal(panels)

        annotations: List[OverlayAnnotation] = []
        if panels:
            kind = panels[0].kind
            if kind == PanelKind.SHOP_DETAIL:
                annotations.extend(self._annotate_shop_detail(panels[0], target_comp, dom_race, state))
            elif kind == PanelKind.BOARD_DETAIL:
                annotations.extend(self._annotate_board_detail(panels[0], target_comp))

        if vision_result.deploy_slot_rects:
            annotations.extend(self._annotate_deploy_slots(vision_result, dom_race))

        # Only show 3D shop badge hints / refresh action / upgrade hint when no multi-choice modal is open.
        annotations.extend(
            self._annotate_shop_badges_or_refresh(
                vision_result=vision_result,
                target_comp=target_comp,
                dom_race=dom_race,
                has_shop_popup=any(p.kind == PanelKind.SHOP_DETAIL for p in panels),
                frame_shape=frame_shape,
            )
        )

        if frame_shape is not None and not vision_result.deploy_slot_rects:
            should_upg, _msg, upg_sub = self.advise_tavern_upgrade(vision_result, state)
            if should_upg:
                h, w = frame_shape
                profile = select_roi_profile(self.repo.roi_bundle, w, h)
                upg_norm = profile.hud_fields.get("upgrade_button")
                if upg_norm is not None:
                    upg_px = normalized_to_pixel_rect(
                        upg_norm, w, h, profile.offset_x, profile.offset_y
                    )
                    tier = vision_result.hud.tavern_tier
                    annotations.append(
                        OverlayAnnotation(
                            kind=AnnotationKind.ACTION_HINT,
                            rect=upg_px,
                            level=HighlightLevel.GOLD,
                            title_badge=f"★ 建议升本 T{tier}→T{tier + 1}",
                            subtitle=upg_sub,
                            rank=1,
                            score=88.0,
                        )
                    )
        return annotations

    def _annotate_hero_select(self, vision_result: VisionFrameResult) -> List[OverlayAnnotation]:
        rect = vision_result.active_hero_rect
        if rect is None:
            return []

        hero_id = vision_result.snapshot.hero_id
        tier_info = self.repo.choice_catalog.hero_tiers.get(hero_id or "")
        if tier_info:
            tier_val = tier_info.get("tier", "A").upper()
            level = HighlightLevel.GOLD if tier_val in {"S", "T1"} else HighlightLevel.GREEN
            return [
                OverlayAnnotation(
                    kind=AnnotationKind.HERO_PICK,
                    rect=rect,
                    level=level,
                    title_badge=tier_info.get("badge", "推荐指挥官"),
                    subtitle=tier_info.get("reason", ""),
                    rank=1,
                    score=95.0 if level == HighlightLevel.GOLD else 80.0,
                )
            ]

        if hero_id and hero_id in self.repo.heroes_by_id:
            hero = self.repo.heroes_by_id[hero_id]
            return [
                OverlayAnnotation(
                    kind=AnnotationKind.HERO_PICK,
                    rect=rect,
                    level=HighlightLevel.GREEN,
                    title_badge=f"推荐 · {hero.name_zh}",
                    subtitle=hero.power_desc[:26],
                    rank=1,
                    score=78.0,
                )
            ]

        if vision_result.hud.hero_name:
            return [
                OverlayAnnotation(
                    kind=AnnotationKind.HERO_PICK,
                    rect=rect,
                    level=HighlightLevel.BLUE,
                    title_badge=f"当前查看 · {vision_result.hud.hero_name}",
                    subtitle="确认技能契合度后点击锁定",
                    score=60.0,
                )
            ]
        return []

    @staticmethod
    def _infer_unknown_card_score(
        panel: DetectedPanel,
        target_comp: Optional[Comp],
        dom_race: Optional[Race],
    ) -> Tuple[float, str]:
        merged = f"{panel.raw_title} {panel.raw_desc}".strip()
        terran_hits = sum(1 for kw in _TERRAN_KEYWORDS if kw in merged)
        protoss_hits = sum(1 for kw in _PROTOSS_KEYWORDS if kw in merged)
        zerg_hits = sum(1 for kw in _ZERG_KEYWORDS if kw in merged)

        inferred_race: Optional[Race] = None
        best_hits = max(terran_hits, protoss_hits, zerg_hits)
        if best_hits > 0:
            if terran_hits == best_hits:
                inferred_race = Race.TERRAN
            elif protoss_hits == best_hits:
                inferred_race = Race.PROTOSS
            else:
                inferred_race = Race.ZERG

        synergy_tags = set(target_comp.synergy_tags) if target_comp else set()
        synergy_bonus = 0.0
        synergy_note = ""
        if "反应堆" in merged and ("反应堆" in synergy_tags or dom_race == Race.TERRAN):
            synergy_bonus += 10.0
            synergy_note = "反应堆组件"
        elif "折跃" in merged and ("折跃" in synergy_tags or dom_race == Race.PROTOSS):
            synergy_bonus += 10.0
            synergy_note = "折跃协同"
        elif ("水晶塔" in merged or "能量强度" in merged) and dom_race == Race.PROTOSS:
            synergy_bonus += 10.0
            synergy_note = "水晶塔场强"
        elif ("孵化" in merged or "注卵" in merged) and dom_race == Race.ZERG:
            synergy_bonus += 10.0
            synergy_note = "孵化铺场"
        elif "任务" in merged or "发现" in merged:
            synergy_bonus += 6.0
            synergy_note = "任务/发现经济"

        if "避免一次死亡" in merged:
            return 80.0, "免死保命词条，防暴毙兜底"

        if dom_race is not None and inferred_race == dom_race:
            score = min(86.0, 70.0 + synergy_bonus)
            detail = f"含{synergy_note}" if synergy_note else "单位属性适配"
            return score, f"契合当前{_RACE_ZH[dom_race]} · {detail}"

        if inferred_race is not None and dom_race is None:
            score = min(80.0, 62.0 + synergy_bonus + best_hits * 2.0)
            return score, f"{_RACE_ZH[inferred_race]}单位卡 · {synergy_note or '优质开局过渡'}"

        if synergy_note:
            return 60.0 + synergy_bonus * 0.5, f"功能增益 · {synergy_note}"

        return 46.0, "通用备选 · 可按需过渡"

    def _annotate_card_modal(
        self,
        panels: List[DetectedPanel],
        target_comp: Optional[Comp],
        dom_race: Optional[Race],
    ) -> List[OverlayAnnotation]:
        core_ids = {c.card_id: c.priority for c in target_comp.core_cards} if target_comp else {}
        support_ids = (
            (set(target_comp.transition_cards) | set(target_comp.flex_cards))
            if target_comp
            else set()
        )
        dom_race_str = dom_race.value if dom_race else ""

        scored: List[Tuple[float, int, str, bool]] = []
        for idx, panel in enumerate(panels):
            if panel.card_id and panel.card_id in self.repo.cards_by_id:
                card = self.repo.cards_by_id[panel.card_id]
                if card.id in core_ids:
                    score = 90.0 + core_ids[card.id] * 0.8
                    reason = f"{card.name_zh} · 阵容核心组件"
                    if "集结" in card.tags:
                        reason = f"{card.name_zh} · 全场集结核心增益"
                    elif "场强" in card.tags:
                        reason = f"{card.name_zh} · 场强折跃核心战力"
                    scored.append((score, idx, reason, False))
                    continue

                if card.id in support_ids:
                    score = 80.0 + card.tier * 1.2
                    scored.append((score, idx, f"{card.name_zh} · 体系优质补强", False))
                    continue

                if dom_race is not None and card.race == dom_race:
                    # Check if this card is a core piece in another same-race comp (e.g. 阿塔尼斯 priority 10 vs 净化一切 9).
                    alt_core_prio = max(
                        (
                            c.priority
                            for comp in self.repo.comp_catalog.comps
                            if comp.race == dom_race
                            for c in comp.core_cards
                            if c.card_id == card.id
                        ),
                        default=0,
                    )
                    if alt_core_prio > 0:
                        score = 84.0 + alt_core_prio * 0.6
                        reason = (
                            f"{card.name_zh} · 全场集结额外触发"
                            if card.id == "tavern_protoss_artanis_t6"
                            else f"{card.name_zh} · 体系核心大核"
                        )
                        scored.append((score, idx, reason, False))
                    else:
                        score = 74.0 + card.tier * 2.0
                        scored.append((score, idx, f"契合当前{_RACE_ZH[dom_race]}阵容", False))
                    continue

                if card.race == Race.NEUTRAL:
                    scored.append((54.0, idx, "中立泛用补充，可兜底", False))
                    continue

                race_zh = _RACE_ZH.get(card.race, card.race.value)
                scored.append((30.0, idx, f"{race_zh}卡牌，偏离当前主体系", False))
                continue

            # Hybrid modal item (e.g. 力大砖飞 / 重构之壳 in triple rewards)
            merged_text = f"{panel.raw_title} {panel.raw_desc}".strip()
            upgrade_item = self.repo.find_upgrade_by_name(merged_text)
            if upgrade_item is not None:
                bonus = upgrade_item.race_bonuses.get(dom_race_str, 0.0)
                score = upgrade_item.base_score + bonus
                is_warn = dom_race_str in upgrade_item.warning_races
                reason = upgrade_item.summary or f"{upgrade_item.name_zh} · 通用强化"
                if dom_race is not None and score >= 75.0:
                    reason = f"无同族核心时优选 · {upgrade_item.summary}"
                scored.append((score, idx, reason, is_warn))
                continue

            inferred_score, inferred_reason = self._infer_unknown_card_score(
                panel, target_comp, dom_race
            )
            scored.append((inferred_score, idx, inferred_reason, False))

        scored.sort(key=lambda item: item[0], reverse=True)
        if not scored:
            return []

        top_score, top_idx, top_reason, top_warn = scored[0]
        annotations: List[OverlayAnnotation] = [
            OverlayAnnotation(
                kind=AnnotationKind.MODAL_CHOICE,
                rect=panels[top_idx].rect,
                level=HighlightLevel.GOLD,
                title_badge="★ 首选推荐",
                subtitle=top_reason,
                rank=1,
                score=round(top_score, 1),
                is_warning=top_warn,
            )
        ]

        if len(scored) >= 2:
            sec_score, sec_idx, sec_reason, sec_warn = scored[1]
            if sec_score >= 65.0 and (top_score - sec_score) <= 18.0:
                annotations.append(
                    OverlayAnnotation(
                        kind=AnnotationKind.MODAL_CHOICE,
                        rect=panels[sec_idx].rect,
                        level=HighlightLevel.GREEN,
                        title_badge="次选推荐",
                        subtitle=sec_reason,
                        rank=2,
                        score=round(sec_score, 1),
                        is_warning=sec_warn,
                    )
                )

        return annotations

    def _score_upgrade_panel(
        self,
        panel: DetectedPanel,
        dom_race: Optional[Race],
    ) -> Tuple[float, str, bool]:
        merged = f"{panel.raw_title} {panel.raw_desc}".strip()
        dom_str = dom_race.value if dom_race else ""
        item = self.repo.find_upgrade_by_name(merged)
        if item is not None:
            score = item.base_score + item.race_bonuses.get(dom_str, 0.0)
            is_warn = dom_str in item.warning_races
            return score, item.summary, is_warn

        # Keyword heuristic fallback for unseen future upgrades
        score = 65.0
        reason = panel.raw_title or "通用升级效果"
        is_warn = False
        if "光束类武器无效" in merged and dom_race == Race.PROTOSS:
            score = 35.0
            reason = "对光束类武器无效，神族慎选"
            is_warn = True
        elif "能量强度" in merged and "护盾" in merged:
            score = 96.0 if dom_race == Race.PROTOSS else 76.0
            reason = "能量强度转全队护盾，神族极佳"
        elif "伤害提高" in merged:
            score = 88.0
            reason = "全单位稳定增伤，泛用高收益"
        elif "攻速提高" in merged:
            score = 84.0
            reason = "全单位攻速提升"
        return score, reason, is_warn

    def _annotate_upgrade_modal(
        self,
        panels: List[DetectedPanel],
        dom_race: Optional[Race],
    ) -> List[OverlayAnnotation]:
        scored: List[Tuple[float, int, str, bool]] = []
        for idx, panel in enumerate(panels):
            score, reason, is_warn = self._score_upgrade_panel(panel, dom_race)
            scored.append((score, idx, reason, is_warn))

        scored.sort(key=lambda item: item[0], reverse=True)
        annotations: List[OverlayAnnotation] = []
        used_indices = set()

        if scored and scored[0][0] >= 50.0:
            s0, i0, r0, w0 = scored[0]
            used_indices.add(i0)
            annotations.append(
                OverlayAnnotation(
                    kind=AnnotationKind.UPGRADE_CHOICE,
                    rect=panels[i0].rect,
                    level=HighlightLevel.GOLD,
                    title_badge="★ 首选推荐",
                    subtitle=r0,
                    rank=1,
                    score=round(s0, 1),
                    is_warning=w0,
                )
            )

        if len(scored) >= 2 and scored[1][0] >= 65.0 and not scored[1][3]:
            s1, i1, r1, w1 = scored[1]
            used_indices.add(i1)
            annotations.append(
                OverlayAnnotation(
                    kind=AnnotationKind.UPGRADE_CHOICE,
                    rect=panels[i1].rect,
                    level=HighlightLevel.GREEN,
                    title_badge="次选推荐",
                    subtitle=r1,
                    rank=2,
                    score=round(s1, 1),
                    is_warning=w1,
                )
            )

        for s, idx, reason, is_warn in scored:
            if is_warn and idx not in used_indices:
                annotations.append(
                    OverlayAnnotation(
                        kind=AnnotationKind.UPGRADE_CHOICE,
                        rect=panels[idx].rect,
                        level=HighlightLevel.BLUE,
                        title_badge="慎选 · 光束无效",
                        subtitle=reason,
                        score=round(s, 1),
                        is_warning=True,
                    )
                )

        return annotations

    def _annotate_alliance_modal(self, panels: List[DetectedPanel]) -> List[OverlayAnnotation]:
        if not panels:
            return []
        merged = " ".join(f"{p.raw_title} {p.raw_desc}" for p in panels)
        alliance = self.repo.find_alliance_by_name(merged)
        summary = alliance.summary if alliance else "升本回血+后期全场变金，收益极高"

        annotations: List[OverlayAnnotation] = []
        # Highlight key milestone panel (e.g. 4 永恒奥秘)
        milestone_panel = panels[-1]
        for p in panels:
            if "永恒奥秘" in p.raw_title or "变为金色" in p.raw_desc:
                milestone_panel = p
                break
        annotations.append(
            OverlayAnnotation(
                kind=AnnotationKind.ALLIANCE_ACTION,
                rect=milestone_panel.rect,
                level=HighlightLevel.BLUE,
                title_badge="关键质变 · 后期上限",
                subtitle="16回合后全场卡牌变金",
                score=80.0,
            )
        )

        # Highlight the "加入联盟" button anchored beneath panels[0]
        p0 = panels[0].rect
        sx = p0.width / 386.0
        sy = p0.height / 494.0
        btn_rect = PixelRect(
            x=max(0, p0.x + int(round(78 * sx))),
            y=max(0, p0.y + p0.height + int(round(9 * sy))),
            width=max(40, int(round(250 * sx))),
            height=max(24, int(round(119 * sy))),
        )
        annotations.append(
            OverlayAnnotation(
                kind=AnnotationKind.ALLIANCE_ACTION,
                rect=btn_rect,
                level=HighlightLevel.GOLD,
                title_badge="★ 推荐加入联盟",
                subtitle=summary,
                rank=1,
                score=92.0,
            )
        )
        return annotations

    def _annotate_shop_detail(
        self,
        panel: DetectedPanel,
        target_comp: Optional[Comp],
        dom_race: Optional[Race],
        state: OverlayState,
    ) -> List[OverlayAnnotation]:
        if not panel.card_id:
            return []
        card = self.repo.cards_by_id.get(panel.card_id)
        if card is None:
            return []

        for hl in state.shop_highlights:
            if hl.card_id == card.id and hl.level != HighlightLevel.NONE:
                return [
                    OverlayAnnotation(
                        kind=AnnotationKind.SHOP_CARD,
                        rect=panel.rect,
                        level=hl.level,
                        title_badge=f"★ {hl.badge_text}" if hl.badge_text else "★ 推荐购买",
                        subtitle=hl.reason or f"契合{target_comp.name if target_comp else '当前阵容'}",
                        rank=1,
                        score=hl.score,
                    )
                ]

        if dom_race is not None and card.race == dom_race:
            return [
                OverlayAnnotation(
                    kind=AnnotationKind.SHOP_CARD,
                    rect=panel.rect,
                    level=HighlightLevel.GREEN,
                    title_badge="可拿过渡 · 同族组件",
                    subtitle=card.mechanic_hint[:24] or f"契合{_RACE_ZH[dom_race]}体系",
                    score=68.0,
                )
            ]

        skip_sub = (
            f"当前走{_RACE_ZH[dom_race]}体系，非核心可不拿"
            if dom_race is not None
            else "非主阵容核心，按需打工过渡"
        )
        return [
            OverlayAnnotation(
                kind=AnnotationKind.SHOP_CARD,
                rect=panel.rect,
                level=HighlightLevel.BLUE,
                title_badge="可跳过 · 非当前阵容",
                subtitle=skip_sub,
                score=40.0,
            )
        ]

    def _annotate_board_detail(
        self,
        panel: DetectedPanel,
        target_comp: Optional[Comp],
    ) -> List[OverlayAnnotation]:
        if not panel.card_id:
            return []
        card = self.repo.cards_by_id.get(panel.card_id)
        if card is None:
            return []

        is_core = bool(target_comp and any(c.card_id == card.id for c in target_comp.core_cards))
        level = HighlightLevel.GOLD if (panel.is_golden or is_core) else HighlightLevel.GREEN
        title = "★ 核心大核 · 保留培养" if is_core else f"场上主力 · {card.name_zh}"
        comp_name = target_comp.name if target_comp else "当前体系"
        subtitle = f"{comp_name}核心 · 吃满场强" if is_core else (card.mechanic_hint[:24] or "继续强化站位")
        return [
            OverlayAnnotation(
                kind=AnnotationKind.SHOP_CARD,
                rect=panel.rect,
                level=level,
                title_badge=title,
                subtitle=subtitle,
                score=85.0 if is_core else 65.0,
            )
        ]

    def _resolve_deploy_card(self, vision_result: VisionFrameResult) -> Optional[Card]:
        if vision_result.snapshot.self_hand:
            cid = vision_result.snapshot.self_hand[0].card_id
            if cid in self.repo.cards_by_id:
                return self.repo.cards_by_id[cid]
        if vision_result.hud.deploy_card_name:
            return self.repo.find_card_by_name(vision_result.hud.deploy_card_name)
        return None

    def _annotate_deploy_slots(
        self,
        vision_result: VisionFrameResult,
        dom_race: Optional[Race],
    ) -> List[OverlayAnnotation]:
        slots = vision_result.deploy_slot_rects
        if not slots:
            return []

        deploy_card = self._resolve_deploy_card(vision_result)
        target_race = (
            deploy_card.race
            if (deploy_card is not None and deploy_card.race != Race.NEUTRAL)
            else dom_race
        )
        hint_blob = (
            f"{deploy_card.name_zh} {' '.join(deploy_card.tags)} {deploy_card.mechanic_hint}"
            if deploy_card is not None
            else (vision_result.hud.deploy_card_name or "")
        )
        is_adjacency_card = any(
            kw in hint_blob
            for kw in (
                "反应堆",
                "挂件",
                "科技实验室",
                "实验室安保",
                "征兵令",
                "供能中心",
                "发电站",
                "能量塔",
                "水晶塔",
                "注卵",
                "孵化",
                "定点部署",
            )
        )

        board_badges = vision_result.board_badges
        if not board_badges:
            return [
                OverlayAnnotation(
                    kind=AnnotationKind.DEPLOY_SLOT,
                    rect=slots[0],
                    level=HighlightLevel.GREEN,
                    title_badge="★ 推荐部署 1号位",
                    subtitle="优先从最左侧槽位铺开",
                    rank=1,
                    score=75.0,
                )
            ]

        centers_x = [s.x + s.width // 2 for s in slots]
        if len(centers_x) >= 2:
            diffs = sorted(centers_x[i + 1] - centers_x[i] for i in range(len(centers_x) - 1))
            slot_step = max(120, diffs[len(diffs) // 2])
        else:
            slot_step = max(240, slots[0].width * 2)

        occ_thresh = max(48, int(round(slot_step * 0.36)))
        adj_dist = max(180, int(round(slot_step * 1.25)))

        def _score_slot(idx: int, slot: PixelRect, full_board: bool) -> Tuple[float, int, str]:
            scx = slot.x + slot.width // 2
            score = 55.0 if full_board else 50.0
            reason = "满场/定点插入 · 推荐挤入同族协同位" if full_board else "空余部署位"
            left_same = False
            right_same = False

            for b in board_badges:
                dx = scx - b.center_x
                if 0 < dx <= adj_dist:
                    if target_race is not None and b.race == target_race:
                        left_same = True
                        bonus = 42.0 if target_race == Race.PROTOSS else 35.0
                        if full_board:
                            bonus += b.tier * 1.5
                        if score < 50.0 + bonus:
                            score = 50.0 + bonus
                            if not full_board:
                                reason = (
                                    "紧贴右侧邻格 · 吃满水晶塔场强"
                                    if target_race == Race.PROTOSS
                                    else f"紧贴右侧{_RACE_ZH[target_race]}单位协同"
                                )
                    else:
                        score = max(score, 62.0)
                elif 0 < -dx <= adj_dist and target_race is not None and b.race == target_race:
                    right_same = True
                    cand_score = 78.0 + (b.tier * 1.5 if full_board else 0.0)
                    if score < cand_score:
                        score = cand_score
                        if not full_board:
                            reason = f"邻近{_RACE_ZH[target_race]}友军协同位"

            if left_same and right_same:
                sandwich = 98.0 if is_adjacency_card else 94.0
                if score < sandwich:
                    score = sandwich
                    reason = (
                        "左右夹心同族 · 吃满挂件/场强/注卵"
                        if is_adjacency_card
                        else "两侧邻近同族 · 双重站位协同"
                    )

            score -= idx * 0.5
            return (score, idx, reason)

        slot_scores: List[Tuple[float, int, str]] = []
        for idx, slot in enumerate(slots):
            scx = slot.x + slot.width // 2
            occupied = any(abs(b.center_x - scx) <= occ_thresh for b in board_badges)
            if occupied:
                continue
            slot_scores.append(_score_slot(idx, slot, full_board=False))

        if not slot_scores:
            slot_scores = [_score_slot(idx, slot, full_board=True) for idx, slot in enumerate(slots)]

        slot_scores.sort(key=lambda item: item[0], reverse=True)
        best_score, best_idx, best_reason = slot_scores[0]
        return [
            OverlayAnnotation(
                kind=AnnotationKind.DEPLOY_SLOT,
                rect=slots[best_idx],
                level=HighlightLevel.GOLD,
                title_badge=f"★ 推荐部署 {best_idx + 1}号位",
                subtitle=best_reason,
                rank=1,
                score=round(best_score, 1),
            )
        ]

    @staticmethod
    def _tight_badge_rect(badge: DetectedBadge) -> PixelRect:
        br = badge.badge_rect
        pad_x, pad_y = 18, 14
        return PixelRect(
            x=max(0, br.x - pad_x),
            y=max(0, br.y - pad_y),
            width=br.width + pad_x * 2,
            height=br.height + pad_y * 2,
        )

    def _annotate_shop_badges_or_refresh(
        self,
        vision_result: VisionFrameResult,
        target_comp: Optional[Comp],
        dom_race: Optional[Race],
        has_shop_popup: bool,
        frame_shape: Optional[Tuple[int, int]],
    ) -> List[OverlayAnnotation]:
        shop_badges = vision_result.shop_badges
        if not shop_badges:
            return []

        preferred_race = dom_race or (target_comp.race if target_comp else None)
        has_board = any(cnt > 0 for cnt in vision_result.snapshot.board_race_counts.values())
        annotations: List[OverlayAnnotation] = []

        # Early turn with empty board: guide player to inspect starter race options
        if not has_board:
            candidates = [b for b in shop_badges if not b.card_id]
            if preferred_race is not None:
                pref_matches = [b for b in candidates if b.race == preferred_race]
                if pref_matches:
                    candidates = pref_matches
            candidates.sort(key=lambda b: (b.race == Race.PROTOSS, b.tier), reverse=True)
            for b in candidates[:1]:
                race_zh = _RACE_ZH.get(b.race, b.race.value)
                annotations.append(
                    OverlayAnnotation(
                        kind=AnnotationKind.SHOP_BADGE,
                        rect=self._tight_badge_rect(b),
                        level=HighlightLevel.BLUE,
                        title_badge=f"起手看这张 · {race_zh}T{b.tier}",
                        subtitle="右侧看推荐卡名 · 悬停核对",
                        score=60.0,
                    )
                )
            return annotations

        # Mid/late game with established board race
        matched: List[DetectedBadge] = []
        for b in shop_badges:
            if b.card_id:
                continue  # Already covered by SHOP_DETAIL popup
            if preferred_race is not None and b.race == preferred_race:
                matched.append(b)

        if matched:
            matched.sort(key=lambda b: (b.is_golden, b.tier), reverse=True)
            race_zh = _RACE_ZH.get(preferred_race, "") if preferred_race else ""
            tier_cutoff = max(3, vision_result.hud.tavern_tier - 1)
            for idx, b in enumerate(matched[:2]):
                is_high = b.tier >= tier_cutoff
                level = HighlightLevel.GREEN if is_high else HighlightLevel.BLUE
                title = (
                    f"★ 建议查看 · T{b.tier}{race_zh}"
                    if is_high
                    else f"同族过渡 · T{b.tier}{race_zh}"
                )
                subtitle = "右侧「本轮推荐买牌」看卡名"
                annotations.append(
                    OverlayAnnotation(
                        kind=AnnotationKind.SHOP_BADGE,
                        rect=self._tight_badge_rect(b),
                        level=level,
                        title_badge=title,
                        subtitle=subtitle,
                        rank=idx + 1 if is_high else None,
                        score=76.0 if is_high else 58.0,
                    )
                )
            return annotations

        # Zero matching shop badges -> suggest refreshing shop if player has minerals
        if (
            not has_shop_popup
            and preferred_race is not None
            and vision_result.hud.minerals > 0
            and frame_shape is not None
        ):
            h, w = frame_shape
            profile = select_roi_profile(self.repo.roi_bundle, w, h)
            ref_norm = profile.hud_fields.get("refresh_button")
            if ref_norm is not None:
                ref_px = normalized_to_pixel_rect(ref_norm, w, h, profile.offset_x, profile.offset_y)
                race_zh = _RACE_ZH.get(preferred_race, preferred_race.value)
                annotations.append(
                    OverlayAnnotation(
                        kind=AnnotationKind.ACTION_HINT,
                        rect=ref_px,
                        level=HighlightLevel.BLUE,
                        title_badge="建议刷新商店",
                        subtitle=f"当前商店无{race_zh}适配牌",
                        score=64.0,
                    )
                )

        return annotations

    def build_buy_recommendations(
        self,
        vision_result: VisionFrameResult,
        state: OverlayState,
        limit: int = 4,
    ) -> List[str]:
        """Return explicit Chinese card names recommended to buy/pick right now for the sidebar."""
        items: List[str] = []
        seen_keys: set[str] = set()
        target_comp = self._resolve_target_comp(state)
        dom_race = self._resolve_dominant_race(vision_result, target_comp, state)

        def _append(line: str, key: str) -> None:
            if key not in seen_keys and len(items) < limit:
                seen_keys.add(key)
                items.append(line)

        panels = vision_result.panels
        if vision_result.deploy_slot_rects:
            deploy_anns = self._annotate_deploy_slots(vision_result, dom_race)
            if deploy_anns:
                d_ann = deploy_anns[0]
                slot_num = 1
                for i, srect in enumerate(vision_result.deploy_slot_rects, start=1):
                    if srect == d_ann.rect:
                        slot_num = i
                        break
                deploy_card = self._resolve_deploy_card(vision_result)
                card_label = (
                    (deploy_card.name_zh if deploy_card else vision_result.hud.deploy_card_name)
                    or "当前单位"
                )
                _append(
                    f"★ 定点部署「{card_label}」→ 推荐 {slot_num} 号位（{d_ann.subtitle}）",
                    f"deploy:{slot_num}",
                )

        if panels and panels[0].kind in {
            PanelKind.TRIPLE_MODAL,
            PanelKind.MUTATION_MODAL,
            PanelKind.UPGRADE_MODAL,
        }:
            anns = self.build_annotations(vision_result, state)
            ranked = sorted(
                zip(panels, anns),
                key=lambda pair: (pair[1].rank or 99, -pair[1].score),
            )
            for panel, ann in ranked[:2]:
                name = panel.card_name or panel.raw_title or "待识别选项"
                tag = "★ 必拿" if ann.rank == 1 else "次选"
                _append(f"{tag}：{name}（{ann.subtitle or ann.title_badge}）", f"modal:{name}")
            return items

        # Inspecting a shop card tooltip right now
        for panel in panels:
            if panel.kind == PanelKind.SHOP_DETAIL and panel.card_id:
                card = self.repo.cards_by_id.get(panel.card_id)
                if card is None:
                    continue
                is_hl = any(
                    hl.card_id == card.id and hl.level != HighlightLevel.NONE
                    for hl in state.shop_highlights
                )
                if is_hl:
                    _append(f"★ 悬停必买：{card.name_zh}（T{card.tier}核心组件）", card.id)
                elif dom_race is not None and card.race == dom_race:
                    _append(f"★ 悬停可买：{card.name_zh}（T{card.tier}{_RACE_ZH[dom_race]}过渡）", card.id)
                else:
                    _append(f"悬停可跳：{card.name_zh}（偏离当前体系）", card.id)

        # Concrete card names from target comp achievable at current (or +1) tavern tier
        cur_tier = max(1, vision_result.hud.tavern_tier or state.tavern_tier or 1)
        owned_ids = {c.card_id for c in (*vision_result.snapshot.self_board, *vision_result.snapshot.self_hand)}
        pool_map = {p.card_id: p for p in state.pool_watchlist}

        if target_comp is not None:
            sorted_cores = sorted(
                target_comp.core_cards,
                key=lambda c: (
                    c.card_id in owned_ids,
                    (self.repo.cards_by_id[c.card_id].tier if c.card_id in self.repo.cards_by_id else 9) > cur_tier,
                    -c.priority,
                ),
            )
            for core in sorted_cores:
                card = self.repo.cards_by_id.get(core.card_id)
                if card is None:
                    continue
                if card.tier <= cur_tier:
                    pool_info = pool_map.get(card.id)
                    pool_txt = f" · 余{pool_info.remaining_estimate}" if pool_info else ""
                    owned_tag = "补对/追金" if card.id in owned_ids else f"{target_comp.name}核心"
                    _append(f"★ 买「{card.name_zh}」（T{card.tier} · {owned_tag}{pool_txt}）", card.id)

            for cid in (*target_comp.transition_cards, *target_comp.flex_cards):
                card = self.repo.cards_by_id.get(cid)
                if card is not None and card.tier <= cur_tier:
                    _append(f"可买「{card.name_zh}」（T{card.tier} · 优质过渡）", card.id)

            # Upcoming core if shop tier is lower than comp spike
            for core in sorted_cores:
                card = self.repo.cards_by_id.get(core.card_id)
                if card is not None and card.tier == cur_tier + 1:
                    _append(f"升T{card.tier}找「{card.name_zh}」（核心组件）", f"next:{card.id}")

        if dom_race is not None and vision_result.shop_badges:
            race_zh = _RACE_ZH.get(dom_race, dom_race.value)
            matching_badges = [b for b in vision_result.shop_badges if b.race == dom_race]
            if matching_badges:
                tiers = " / ".join(f"T{b.tier}" for b in sorted(matching_badges, key=lambda b: b.tier, reverse=True)[:3])
                _append(f"商店发现{race_zh}徽章：{tiers}（悬停确认后按上方买）", f"badges:{dom_race.value}")
            elif not any(p.kind == PanelKind.SHOP_DETAIL for p in panels):
                _append(f"当前商店暂无{race_zh}牌 · 可刷或先攒矿升本", "no_match")

        return items
