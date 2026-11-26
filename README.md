<p align="left">
  <img src="installer/app_icon.png" alt="StarTavern Adjutant Icon" width="76" />
</p>

# 星际酒馆副官（StarTavern Adjutant）

> 面向《星际争霸2》自定义游廊模式《星际酒馆》（StarCraft Tavern）的**零侵入**桌面战棋辅助工具。

## 项目定位与核心原则

**星际酒馆副官（StarTavern Adjutant）** 是一款专为《星际酒馆》自走棋玩家设计的轻量化透明覆盖层助手。程序在后台自动检测游戏进程与窗口状态，于玩家进入对局后自动贴合游戏画面提供战术辅助：

1. **零侵入合规**：**不修改任何游戏参数、不读写游戏进程内存、不注入任何 DLL**。完全基于操作系统合法的屏幕采集与窗口叠加机制工作。
2. **三大核心能力**：
   - **阵容搭配推荐**：结合当前指挥官、酒馆等级、场上棋子与《星际酒馆》特有的入场站位规则，实时推荐最优成型路线与过渡方案。
   - **牌库数量追踪**：基于 1–6 本公共牌池容量与可见区自动扣除机制，估算核心卡牌剩余张数及刷新命中概率（支持手动微调校准）。
   - **拿牌高亮提示**：在游戏商店槽位上方叠加点击穿透的彩色边框与简洁理由标签，不遮挡视野、不拦截鼠标操作。
3. **开箱即用**：最终通过 PyInstaller 与 Inno Setup 打包为标准 Windows 安装程序（`.exe`），方便普通玩家一键安装与卸载。

---

## 目录结构与分类说明

```text
star-tavern-adjutant/
├── README.md                          # 项目总览、命名说明、目录导览、当前阶段说明
├── docs/
│   ├── plan/                          # 核心规划文档（Phase 0 产出）
│   │   ├── 01-product-design.md       # 产品设计：功能规格、交互逻辑、合规边界
│   │   ├── 02-technical-architecture.md # 技术架构：模块拆分、选型、Overlay与打包方案
│   │   ├── 03-data-schema-and-vision.md # 数据与视觉识别方案：JSON结构、CV/OCR、牌池算法
│   │   └── 04-development-roadmap.md  # 开发路线图：M0-M5里程碑、验收标准、风险与决策项
│   └── assets/                        # 游戏截图样本、UI线框图、ROI区域标定参考图
├── src/                               # 源代码目录（规划确认后再启动编码）
│   ├── detector/                      # 游戏进程/窗口检测与对局状态机
│   ├── capture/                       # 屏幕帧采集（Windows DXGI/MSS + macOS离线Mock）
│   ├── vision/                        # 视觉识别（模板匹配 + OCR + ROI归一化映射）
│   ├── engine/                        # 规则引擎（阵容评分、牌池追踪、拿牌推荐）
│   ├── overlay/                       # 透明点击穿透悬浮窗 HUD 与交互侧栏
│   └── core/                          # 配置管理、日志、平台抽象层、热更新加载器
├── data/                              # 外置可热更新的游戏数据（与主程序解耦）
│   ├── cards/                         # 各星级/种族卡牌属性与基础池容量 JSON
│   ├── heroes/                        # 指挥官/英雄技能与适配流派权重 JSON
│   ├── comps/                         # 主流阵容模板、关键牌、过渡与入场站位顺序 JSON
│   └── templates/                     # 视觉匹配用卡牌头像/图标/数字模板图库
├── scripts/                           # 辅助开发与维护工具（模板采集器、ROI标定器、数据校验）
├── installer/                         # Windows 打包配置（PyInstaller .spec、Inno Setup .iss、CI配置）
└── tests/                             # 单元测试与离线截图回放集成测试
```

---

## 规划文档索引

| 文档 | 内容摘要 | 链接 |
| :--- | :--- | :--- |
| **01 产品设计** | 零侵入合规边界、用户使用旅程、三大核心功能规格、交互与热键设计 | [01-product-design.md](./docs/plan/01-product-design.md) |
| **02 技术架构** | 五层流水线架构、技术栈选型对比、透明穿透 HUD、低占用采集与 `.exe` 打包策略 | [02-technical-architecture.md](./docs/plan/02-technical-architecture.md) |
| **03 数据与视觉** | 外置 JSON Schema、双引擎 CV/OCR 识别流程、牌池追踪与拿牌评分算法 | [03-data-schema-and-vision.md](./docs/plan/03-data-schema-and-vision.md) |
| **04 开发路线图** | M0–M5 研发里程碑、验收指标、关键风险缓解方案及待确认事项 | [04-development-roadmap.md](./docs/plan/04-development-roadmap.md) |

---

## 当前项目状态

- **当前阶段**：`M1–M3 & M5 打包流水线已就绪（含桌面启动器 GUI 与启动按钮、全场景直接叠加推荐图层、Windows EXE 打包脚本）`
- **已确认配置**：国服简体中文版本；主力分辨率 `2560×1440`，同时适配 `1920×1080` 与 `3840×2160`（4K）；局域网 Windows 实机验证。

### 快速开发与验证命令

```bash
# 1. 初始化 Python 3.11 虚拟环境并安装依赖（含本地 RapidOCR）
uv venv --python 3.11 .venv
uv pip install -e ".[dev,ocr]"

# 2. 提取模板并校验外置国服数据包与 1080p/2K/4K 坐标映射
.venv/bin/python scripts/template_extractor.py
.venv/bin/python scripts/validate_data.py

# 3. 运行全量单元测试与实机截图回归测试
QT_QPA_PLATFORM=offscreen .venv/bin/pytest -v

# 4. 启动桌面控制面板（带「启动副官」按钮 / 离线截图预览）
.venv/bin/python -m src.app --mode launcher

# 5. 导出 WYSIWYG 直接叠加推荐图层预览图 / 启动离线回放交互窗口
QT_QPA_PLATFORM=offscreen .venv/bin/python -m src.app --mode export-overlay --input docs/assets --output overlay_previews
.venv/bin/python -m src.app --mode replay --input docs/assets
```

### Windows `.exe` 打包说明

> 说明：最终产出的 `StarTavernAdjutant-Setup-v0.1.0.exe` 与 `StarTavernAdjutant.exe` **均已内置完整运行时，使用者电脑完全不需要安装 Python**。仅因为当前开发机为 macOS 无法直接交叉编译 Windows PE 二进制，请任选以下两种方式生成成品 `.exe`：

1. **方式一（最省心，本地零构建工具）**：推送到 GitHub 后触发 [build-windows.yml](./.github/workflows/build-windows.yml)，直接在 GitHub Actions 下载编译好的 `StarTavernAdjutant-Setup-v0.1.0.exe` 安装包与便携 ZIP，拿回 Windows 双击安装即用。
2. **方式二（局域网 Windows 本机打包，同样无需手动装 Python）**：
   - 将项目目录复制到任意联网的 Windows 电脑，直接双击运行 [installer/build_windows.bat](./installer/build_windows.bat)。
   - 脚本会自动在临时目录 `.build_tools\` 内下载便携版 `uv` 与独立 Python 3.11（不会污染系统环境），完成打包后在 `dist/` 产出：
     - `dist\StarTavernAdjutant\StarTavernAdjutant.exe`（绿色独立版，带「**▶ 启动副官**」按钮，复制到任意电脑直接用）
     - `dist\StarTavernAdjutant-v0.1.0-win64-portable.zip`（绿色便携压缩包）
     - `dist\installer\StarTavernAdjutant-Setup-v0.1.0.exe`（标准安装程序，若本机已安装 Inno Setup 6 则自动生成）
   - 打包完成后可直接删掉临时目录 `.build_tools\` 与 `.venv_win\`。
