# 03 数据模型与视觉识别方案（Data Schema & Vision）

## 1. 外置数据结构设计（`data/`）

为了应对《星际酒馆》游廊地图随作者平衡性补丁持续更新的特点，所有游戏数值、流派组合和屏幕区域标定均以**外置 JSON + 模板图库**形式存放在 `data/` 目录，与主程序代码完全分离。

### 1.1 卡牌定义（`data/cards/*.json`）
```json
{
  "schema_version": "1.0.0",
  "map_version": "sc_tavern_v2026",
  "pool_size_by_tier": {
    "1": 16,
    "2": 15,
    "3": 13,
    "4": 11,
    "5": 9,
    "6": 7
  },
  "cards": [
    {
      "id": "terran_marine_t4",
      "name_zh": "机枪兵",
      "name_en": "Marine",
      "aliases": ["枪兵", "陆战队员"],
      "tier": 4,
      "race": "Terran",
      "pool_count": 11,
      "tags": ["生化", "反应堆", "高频攻击"],
      "mechanic_hint": "需反应堆挂件提升铺场效率",
      "template_path": "templates/cards/terran_marine_t4.png"
    }
  ]
}
```

### 1.2 指挥官定义（`data/heroes/*.json`）
```json
{
  "heroes": [
    {
      "id": "hero_raynor",
      "name_zh": "吉姆·雷诺",
      "power_desc": "强化人族生化与反应堆机制",
      "comp_affinities": {
        "comp_terran_bio": 1.35,
        "comp_terran_mech": 1.10
      },
      "template_path": "templates/heroes/hero_raynor.png"
    }
  ]
}
```

### 1.3 阵容流派模板（`data/comps/*.json`）
```json
{
  "comps": [
    {
      "id": "comp_protoss_colossus",
      "name": "神族能量塔火巨像",
      "race": "Protoss",
      "difficulty": "中",
      "power_spike_tier": 5,
      "core_cards": [
        { "card_id": "protoss_power_center", "min_count": 1, "priority": 10 },
        { "card_id": "protoss_colossus", "min_count": 2, "priority": 10 }
      ],
      "transition_cards": [
        "protoss_zealot_t1",
        "protoss_stalker_t2"
      ],
      "flex_cards": [
        "protoss_high_templar_t5"
      ],
      "entry_order_advice": [
        { "slot": 1, "role": "供能中心 / 能量塔", "reason": "为右侧相邻单位提供初始场强" },
        { "slot": 2, "role": "火巨像 / 核心输出", "reason": "紧贴能量塔吃满场强加成" },
        { "slot": 3, "role": "白球 / 功能挂件", "reason": "补足群体输出或护盾支援" }
      ],
      "tips": "前期靠供能中心+叉子稳血，四本搜关键过渡牌，五本找火巨像成型。"
    }
  ]
}
```

### 1.4 归一化屏幕区域配置（`data/roi_profiles.json`）
为兼容 16:9（1920x1080、2560x1440、3840x2160）及常见 16:10 / 21:9 分辨率，所有区域均采用相对于游戏客户区宽高的归一化坐标 `[x, y, w, h]`（范围 `0.0 ~ 1.0`）：

```json
{
  "profiles": {
    "16_9_default": {
      "aspect_ratio": "16:9",
      "anchors": {
        "in_tavern_badge": [0.45, 0.02, 0.10, 0.04]
      },
      "hud_fields": {
        "tavern_tier": [0.48, 0.08, 0.04, 0.04],
        "minerals": [0.80, 0.02, 0.06, 0.03],
        "gas": [0.87, 0.02, 0.06, 0.03],
        "hero_portrait": [0.02, 0.04, 0.06, 0.09]
      },
      "shop_slots": [
        [0.24, 0.28, 0.08, 0.16],
        [0.33, 0.28, 0.08, 0.16],
        [0.42, 0.28, 0.08, 0.16],
        [0.51, 0.28, 0.08, 0.16],
        [0.60, 0.28, 0.08, 0.16]
      ],
      "player_board_slots": [],
      "player_hand_slots": [],
      "opponent_board_slots": []
    }
  }
}
```
> 注：具体百分比坐标将在 `M0` 阶段收集玩家实机截图后通过校准工具精确填充。

---

## 2. 双引擎视觉识别流水线（`src/vision`）

纯 OCR 识别游戏艺术字体和半透明边框容易受缩放抗锯齿与特效干扰，且耗时长。因此采用 **“图像特征模板匹配为主、局部 OCR 为辅”** 的双引擎混合流水线：

```mermaid
flowchart LR
    F["当前采集帧 Frame"] --> S1["1. 状态锚点判定\n大厅 / 备战 / 战斗 / 结算"]
    S1 -->|"非对局中"| IDLE["输出 Idle 状态"]
    S1 -->|"处于备战/战斗"| S2["2. ROI 槽位批量裁剪\n商店/棋盘/手牌/数值区"]
    S2 --> M1["主引擎：图像特征/模板匹配\nNCC归一化互相关 + HSV直方图校验"]
    S2 --> M2["辅引擎：局部 RapidOCR\n仅识别等级/矿气/未命中新卡名"]
    M1 --> FUSE["3. 置信度融合与名称映射"]
    M2 --> FUSE
    FUSE --> SMOOTH["4. 多帧时空防抖\n连续2-3帧一致才提交状态"]
```

### 2.1 关键设计要点
1. **主引擎（卡牌图标匹配）**：
   - 将裁剪出的卡牌头像区域统一缩放到标准尺寸（如 `64x64`），与 `data/templates/cards/` 中的模板图库计算归一化互相关系数（`cv2.TM_CCOEFF_NORMED`），结合 HSV 主色调直方图过滤误匹配；
   - **性能优势**：对 5–7 个商店槽位和己方棋盘执行向量化匹配，总耗时通常 `< 8ms`。
2. **辅助引擎（轻量本地 OCR）**：
   - 仅在两个场景触发：① 读取酒馆等级、水晶/瓦斯数值；② 当某张卡模板匹配置信度低于阈值（如地图刚更新了新单位立绘）时，自动截取卡牌标题栏交由 `RapidOCR` 识别中文名并与 `cards.json` 别名表模糊匹配。
3. **多帧防抖（Temporal Smoothing）**：
   - 玩家鼠标悬停卡牌查看 Tooltip 弹窗、技能动画闪烁、刷新瞬间过渡特效都可能造成单帧识别残缺。
   - 引入滑动窗口投票器：同一槽位连续 **2 帧**（约 0.6 秒内）识别结果一致且置信度 `>= 0.80` 时，才更新内部状态模型。
4. **可维护性：可视化校准与模板提取脚本（`scripts/`）**：
   - 提供 `roi_calibrator.py` 与 `template_extractor.py` 辅助工具；
   - 当游廊地图改版微调 UI 布局或新增兵种时，只需导入 1 张 1080p 截图框选槽位或裁切新卡图标，即可自动生成最新 `roi_profiles.json` 与模板 PNG，**无需修改任何主程序代码**。

---

## 3. 牌库追踪与拿牌评分算法（`src/engine`）

### 3.1 公共牌库追踪与概率估算

对于任意目标卡牌 $c$（所属酒馆等级为 $t$，基础公共池总数为 $N_c$）：

1. **已观测消耗量计算**：
   $$K_{\text{seen}}(c) = K_{\text{self\_board}}(c) + K_{\text{self\_hand}}(c) + K_{\text{shop}}(c) + \sum_{o \in \text{AliveOpponents}} K_{\text{opp}}(o, c)$$
   - 其中金色三连卡在 $K$ 中按 `3` 张计；
   - 己方商店刷新后，旧商店未购买的卡自动从 $K_{\text{shop}}$ 释放。
2. **预估剩余张数**：
   $$R_c = \max(0,\; N_c - K_{\text{seen}}(c))$$
3. **当前等级单次刷新（Roll）命中率近似计算**：
   - 设当前酒馆等级 $T$ 下可刷出的所有卡牌在池中总剩余张数为 $M_T = \sum_{u \in \text{Pool}(T)} R_u$，当前商店单次刷新提供 $S$ 个槽位（如 4–6 个）：
   $$P(\text{单次刷新至少出 1 张 } c) \approx 1 - \prod_{i=0}^{S-1} \left(1 - \frac{R_c}{M_T - i}\right)$$
   - 界面直接展示 `余 R_c / N_c 张 (单Roll ≈ P%)`，并在侧栏提示“以上限估计，未遭遇对手手牌未计入”。

### 3.2 商店单卡拿牌推荐评分模型

针对当前商店槽位中的每张候选卡 $c$，计算综合推荐分：

$$\text{Score}(c) = w_1 \cdot S_{\text{triple}}(c) + w_2 \cdot S_{\text{comp}}(c) + w_3 \cdot S_{\text{synergy}}(c) + w_4 \cdot S_{\text{tempo}}(c)$$

| 评分分量 | 含义与判定逻辑 | 对应提示优先级 |
| :--- | :--- | :--- |
| $S_{\text{triple}}$ | 己方已有 2 张同名普通卡（直接三连）或 1 张同名卡（凑对听牌） | **最高**：触发 **金色高亮**（`凑三连！` / `对子听牌`） |
| $S_{\text{comp}}$ | 属于当前锁定阵容或 Top 1 推荐阵容的 `core_cards` | **高**：触发 **绿色高亮**（`核心必拿`） |
| $S_{\text{synergy}}$ | 与当前场上体系存在强机制联动（如缺神族供能、缺虫族注卵双边位、缺人族挂件） | **中**：触发 **蓝色高亮**（`补场强` / `注卵联动`） |
| $S_{\text{tempo}}$ | 前期（1–3 本）高性价比打工过渡卡（`transition_cards`） | **中**：触发 **蓝色高亮**（`强过渡`） |

- 当综合分低于展示阈值时保持商店原样不渲染边框，避免屏幕被大量无效框线污染，确保玩家注意力永远集中在真正有价值的决策点上。
