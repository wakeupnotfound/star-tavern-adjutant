# 02 技术架构设计说明书（Technical Architecture）

## 1. 整体系统架构

本系统采用**单向数据流五层流水线架构**，结合外置可热更新的游戏数据包与平台抽象层，确保视觉识别、规则计算与透明渲染高度解耦。

```mermaid
flowchart TB
    subgraph Data["外置热更新数据包 (data/)"]
        D1["cards.json / heroes.json"]
        D2["comps.json"]
        D3["roi_profiles.json & templates/"]
    end

    subgraph Runtime["主运行流水线 (src/)"]
        L1["1. 游戏检测层 detector\n进程监听 / HWND定位 / DPI与客户区同步"]
        L2["2. 屏幕采集层 capture\nWindows DXGI(dxcam) / MSS / macOS离线Mock"]
        L3["3. 视觉识别层 vision\nROI裁剪 / 模板匹配 / RapidOCR / 多帧防抖"]
        L4["4. 规则决策引擎 engine\n对局状态机 / 牌池追踪 / 阵容推荐 / 拿牌评分"]
        L5["5. 透明覆盖层 overlay\nPySide6 无边框透明置顶 / WS_EX_TRANSPARENT穿透"]
    end

    L1 -->|"客户区矩形 Rect & 焦点状态"| L2
    L1 -->|"窗口坐标同步"| L5
    L2 -->|"局部图像帧 Frame (差分哈希过滤)"| L3
    D3 --> L3
    L3 -->|"去抖后局面快照 BoardSnapshot"| L4
    D1 --> L4
    D2 --> L4
    L4 -->|"推荐结果 & 高亮指令 OverlayState"| L5
```

---

## 2. 技术栈选型与对比

### 2.1 候选方案评估

| 评估维度 | 方案 A：**Python 3.11+ & PySide6**（推荐） | 方案 B：C# (.NET 8 + WPF) | 方案 C：Tauri (Rust + Web) |
| :--- | :--- | :--- | :--- |
| **CV / OCR 生态** | 极强（OpenCV、NumPy、ONNXRuntime、RapidOCR 原生无缝衔接） | 中等（需封装 OpenCvSharp / ONNX，图像处理调试偏重） | 较弱（OCR/CV 需大量跨语言 FFI 桥接） |
| **透明点击穿透 Overlay** | 成熟（Qt6 `WA_TranslucentBackground` + `pywin32` 扩展样式） | 成熟（WPF 原生支持良好，但渲染复杂动画与跨平台较弱） | 较好（WebView2 透明穿透偶发焦点与性能抖动） |
| **迭代与标定工具开发** | 极快，可同语言编写模板采集与 ROI 标定脚本 | 较快 | 慢（前后端通信与打包链路复杂） |
| **Windows 安装包大小** | 中等（PyInstaller + Inno Setup 压缩后约 60–95 MB） | 较小（自包含约 40–70 MB） | 极小（约 15–30 MB，但依赖 WebView2） |
| **当前环境（macOS）协同开发** | 友好（可在 macOS 编写并运行全套引擎、识别与 UI 回放调试） | 受限（WPF 无法在 macOS 运行预览） | 较好 |

### 2.2 最终选型清单
- **开发语言**：`Python 3.11+`
- **悬浮窗 UI 框架**：`PySide6`（Qt 6，硬件加速友好、高 DPI 支持完善、QSS 样式定制灵活）
- **屏幕采集**：`dxcam`（基于 Windows Desktop Duplication API，首选）+ `mss`（GDI 兼容降级备选）
- **视觉识别与 OCR**：`opencv-python-headless` + `numpy` + `rapidocr-onnxruntime`（纯本地推理，无需联网，轻量级 PaddleOCR ONNX 模型）
- **Windows 系统集成**：`pywin32` / `ctypes`（`user32.dll`、`psutil`、`pynput` 或 `keyboard` 全局热键）
- **打包与分发**：`PyInstaller`（目录模式 `--onedir` 配合资源整理，启动快且减少临时目录解压耗时）+ `Inno Setup`（生成标准 `Setup.exe` 安装向导）

---

## 3. 核心模块技术实现细节

### 3.1 游戏检测与窗口跟踪（`src/detector`）
1. **进程嗅探**：后台线程每 `1500ms` 检查系统进程列表中是否存在 `SC2_x64.exe` 或 `SC2.exe`。
2. **窗口绑定与客户区精准测算**：
   - 遍历顶级窗口句柄（`EnumWindows`），匹配归属 SC2 进程且类名/标题符合的主游戏窗口（排除战网启动器窗口）。
   - 调用 `GetClientRect` 获取实际游戏画面宽高，再通过 `ClientToScreen` 转换左上角绝对屏幕坐标，同时读取 `GetDpiForWindow` 适配 Windows 100%/125%/150% 缩放。
3. **动态生命周期联动**：
   - 当游戏最小化（`IsIconic`）、窗口失去焦点（前台窗口非 SC2 且非助手交互状态）或客户区宽高异常（如 0x0）时，立即发送隐藏信号给 Overlay。
   - 窗口位置或尺寸发生改变时，Overlay 在 50ms 内同步调整 `geometry`，保证商店高亮框与卡牌槽位严丝合缝。

### 3.2 透明点击穿透悬浮层（`src/overlay`）
1. **Qt 窗口属性配置**：
   - 启用 `Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool`（不在任务栏产生多余图标），并设置 `Qt.WA_TranslucentBackground`。
2. **操作系统级穿透控制（Win32 API）**：
   - 获取 Qt 窗口的原生 `winId()`（`HWND`），通过 `SetWindowLongPtr` 注入扩展样式：
     - `WS_EX_LAYERED`：支持逐像素 Alpha 透明混合；
     - `WS_EX_TRANSPARENT`：使所有鼠标点击、滚轮与悬停事件直接穿透到底层的《星际争霸2》窗口；
     - `WS_EX_NOACTIVATE`：防止覆盖层在显示或刷新时抢夺游戏键盘焦点。
3. **交互模式切换**：
   - 当玩家按下热键（如 `F9`）进入“交互模式”时，移除 `WS_EX_TRANSPARENT` 并为侧栏面板绘制半透明深色底板，允许鼠标点击锁定阵容、拖拽侧栏或微调牌池；再次按下 `F9` 即刻恢复穿透并把焦点交还 SC2。

### 3.3 低占用屏幕采集与调度（`src/capture`）
为防止辅助程序占用过高 CPU/GPU 拖慢游戏帧率，采用以下节流优化策略：
1. **按需局部采集**：仅抓取 SC2 客户区，支持直接截取包含商店与棋盘的最小包围盒区域。
2. **低频采样 + 差分跳帧**：
   - 大厅待机状态：`0.5 FPS`（每 2 秒检查一次特征锚点是否进入《星际酒馆》）；
   - 对局进行状态：`3 FPS`（每 333ms 采样一次，人眼与买牌操作完全无感知延迟）；
   - **dHash（均值/差异哈希）变化检测**：将当前帧的商店槽位区域与上一帧进行快速哈希对比，若画面未发生实质变化（汉明距离小于阈值），**直接跳过模板匹配与 OCR 推理**。
3. **资源占用目标**：常态 CPU 占用 `< 3%`（单核视角），内存占用 `< 250 MB`。

### 3.4 跨平台开发抽象与测试架构（`src/core`）
由于开发工作在 **macOS** 环境下推进，而最终交付目标为 **Windows `.exe`**：
1. **平台抽象接口**：
   - `WindowTrackerBase`：Windows 实现为 `Win32WindowTracker`；macOS/CI 下提供 `MockWindowTracker`（固定返回模拟客户区坐标）。
   - `ScreenCapturerBase`：Windows 实现为 `DxcamCapturer` / `MssCapturer`；macOS/测试环境实现为 `ReplayImageCapturer`（按顺序读取 `tests/fixtures/` 中的游戏实机截图或录屏帧）。
2. **UI 与引擎全量本地验证**：`PySide6`、OpenCV、RapidOCR 和规则引擎全部支持在 macOS 原生运行，因此 90% 以上的功能开发、算法调优、样式渲染都可以在 macOS 上借助离线截图回放直观调试完成。

---

## 4. Windows `.exe` 打包与发布流水线（`installer/`）

```mermaid
flowchart LR
    A["源码与 data/ 数据目录"] --> B["PyInstaller (--onedir) 打包\n生成 StarTavernAdjutant.exe 及依赖库"]
    B --> C["Inno Setup 编译器\n加载 installer/setup.iss"]
    C --> D["产出标准安装程序\nStarTavernAdjutant-Setup-vX.Y.Z.exe"]
    D --> E["GitHub Actions (windows-latest)\n自动构建并上传 Release"]
```

1. **为什么选择 PyInstaller `--onedir` + Inno Setup 而不是单文件 `--onefile`**：
   - `--onefile` 每次启动都需要将上百 MB 的 OpenCV/ONNX/Qt 库解压到系统 `Temp` 目录，导致冷启动慢（3–8 秒）且极易被 Windows Defender 误拦截；
   - `--onedir` 将文件打包至安装目录（如 `C:\Program Files\StarTavernAdjutant\`），冷启动仅需 `< 1.5 秒`，且允许把 `data/` 目录置于外置可读写路径（如 `%AppData%\StarTavernAdjutant\data`），方便地图更新后直接替换 JSON 与模板图片而无需重新安装主程序。
2. **CI/CD 自动化构建**：
   - 在 `installer/` 下维护 `build.spec`、`setup.iss` 以及 `.github/workflows/build-windows.yml`，代码推送打 Tag 后自动在云端 `windows-latest` Runner 上编译产出绿色压缩包与 `.exe` 安装包。
