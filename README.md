# `doudizhu-copilot`

一款面向学习的 **Android 斗地主实时辅助与 AI 决策系统**（Windows 宿主 + Python），完整跑通 **「投屏采集 → 识牌记牌 → AI 决策 → 实时显示建议」** 全链路。

系统采用 **5 模块可插拔架构**，每个模块之间仅通过强类型数据契约与抽象基类解耦，既可以开箱体验完整闭环，也可以将视觉识别（OpenCV → YOLO）、决策引擎（DouZero → PerfectDou / MCTS）或采集源（`scrcpy` → 摄像头）单独拆出来做专项学习与替换。

---

## 核心特性

- **USB + WiFi 无线投屏 & 穿透遮挡抓帧**：集成 `scrcpy`（自动左右分屏布局），Windows 下优先使用 `PrintWindow` 直接抓取底层渲染帧，即使把悬浮窗拖到投屏上方也不会影响识别。
- **零门槛新机型可视化适配**：无需手动改代码或区分截图类型，内置 **「适配」向导**（支持 **ADB 预览拉取手机最近截图** 与 **投屏 `F9` 实时截帧**，带缩略图/大图预览与自由勾选），自动测算新手机缩放比例并生成专属配置与原生模板。
- **独立 54 张记牌器 & 实时出牌历史**：不依赖游戏内记牌器道具，基于「己方回合快照提交」状态机自动追踪三家出牌、剩余张数与完整本局出牌日志，免疫自定义付费闹钟皮肤与炸弹动画干扰。
- **CPU 毫秒级 DouZero AI 决策**：直接加载开源 DouZero WP 预训练权重，普通电脑 CPU 单步推理约 **55ms**，实时给出最佳出牌组合、预估胜率、Top-3 备选打法与叫地主强度评分。
- **本地录屏离线回放**：支持直接载入 MP4 录屏跑完整管线，无真机也能调试识别与策略。

### 实机运行效果

**1. 实时投屏 + 独立记牌器 + DouZero 推荐 + 出牌历史（记牌器与三家张数与局内 100% 一致）**

![主悬浮窗与实时投屏演示](docs/images/overlay-demo.png)

**2. 一键「适配」弹窗（自动打开左侧投屏，支持 `F9` 截帧 / ADB 拉取最近截图、缩略图勾选与大图预览）**

![机型可视化自动适配弹窗](docs/images/calibration-demo.png)

---

## 整体框架

```text
[1. CaptureSource] ──Frame──▶ [2. CardRecognizer] ──FrameObservation──▶ [3. GameStateTracker]
  - ScrcpyCapture (USB/WiFi)    - OpenCVTemplateRecognizer (3尺寸模板)      - 己方回合快照 + 独立记牌器
  - VideoFileCapture (MP4)      - 可替换: YOLO 目标检测                            │
  - 可替换: 摄像头采集                                                          GameState
                                                                                  ▼
[5. AssistantObserver] ◀──GameState + 建议── [4. StrategyEngine]
  - PySide6OverlayWindow (置顶悬浮窗)            - DouZeroStrategy (PyTorch CPU ~55ms)
  - 可替换: Web 面板 / 终端 TUI                 - 可替换: PerfectDou / MCTS / 自研规则
```

> **如何开发与替换采集、识别、策略、UI 模块？**  
> 请阅读详细的模块化扩展手册：[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)（含各接口完整替换代码示例）以及面向开发者/AI 协作的规范文档：[AGENTS.md](AGENTS.md)。

---

## 安装方法

### 环境要求
- **操作系统**：Windows 10 / 11
- **Python**：3.11 ~ 3.13
- **手机**：Android（开启「开发者选项」→「USB 调试」或「无线调试」）

### 1. 克隆仓库并安装 Python 依赖
```powershell
git clone https://github.com/shineai-dev/doudizhu-copilot.git
cd doudizhu-copilot

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install pytest numpy mss pywin32 opencv-python PySide6-Essentials
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### 2. 安装 `scrcpy`（内置 `adb`）
```powershell
winget install --id Genymobile.scrcpy
```
> 程序会自动检测 `PATH` 以及 WinGet 默认安装目录，无需手动配置环境变量。

### 3. 下载 DouZero 预训练权重
下载以下 3 个 DouZero WP 模型权重文件并放入 `weights/douzero/` 目录：
- `landlord.ckpt`
- `landlord_down.ckpt`
- `landlord_up.ckpt`

获取途径（任选其一）：
- 官方仓库说明：[kwai/DouZero#pretrained-models](https://github.com/kwai/DouZero#pretrained-models)
- Hugging Face 社区镜像：`palemoky/douzero-baselines`（`checkpoints/douzero_WP/` 目录）

---

## 使用方法

### 1. 启动程序
- **一键启动**：直接双击项目根目录的 `start.bat`。
- **命令行启动**：
  ```powershell
  $env:PYTHONPATH = "src"
  .\.venv\Scripts\python.exe -m doudizhu_copilot.ui.main
  ```

### 2. 连接手机（USB 或 WiFi）
- **USB 有线连接（最稳）**：
  1. 用数据线连电脑，手机通知栏切换为 **「传输文件」**，弹出「允许 USB 调试」点 **始终允许**。
  2. 悬浮窗左上角选 **「USB 投屏 (scrcpy)」** → 点 **「开始分析」**。
- **WiFi 无线连接（Android 11+ 免插线）**：
  1. 手机开启 **开发者选项 → 无线调试**，点 **使用配对码配对设备**；
  2. 首次在电脑终端执行配对：`adb pair <IP>:<配对端口> <6位配对码>`（可用 `adb mdns services` 查看端口）；
  3. 悬浮窗选 **「WiFi 投屏 (ADB)」** → 输入无线调试主页面显示的 `<IP>:<连接端口>` → 点 **「开始分析」**（连接历史会自动保存，下次打开下拉一键直连）。
- **本地录屏测试（无手机）**：
  - 选 **「本地录屏 (MP4)」** → 点击右侧下拉框中的 **`📁 浏览选择本地文件...`** → 点 **「开始分析」**。

### 3. 首次适配你的手机（只需做一次，约 1 分钟）
不同手机屏幕比例（16:9 / 19.5:9 / 20:9 等）下界面坐标略有差异，直接点悬浮窗右上角的 **「适配」** 按钮：
1. 点击 **「适配」** 后会自动在左侧打开实时投屏窗口，并提供两种最省事的采图方式（**不需要给截图分类或改名**）：
   - **从手机最近截图选取 (ADB)**：自动拉取手机最近 8 张截图并展示缩略图与大图预览，直接勾选 3~5 张对局截图导入；
   - **投屏截一帧 (`F9`)**：一边看左侧投屏打一局，在 **叫地主 / 加倍 / 自己出牌 / 对手出牌** 画面随手按 3~5 次 `F9`。
2. 在适配弹窗中预览并勾选要用的截图，点击 **「开始适配所选截图」**，程序会自动测算本机比例并生成专属 `config/layout.json` 与全套原生模板。
3. 关闭适配弹窗，点 **「开始分析」** 即可实时开玩（可勾选 **「调试视图」** 核对识别框）。

---

## 运行单元测试

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
.\.venv\Scripts\pytest.exe -v
```

---

## 免责声明

本项目仅用于**计算机视觉、状态机工程与强化学习博弈算法**的学习与研究。系统为纯只读分析辅助，不包含任何自动点击或操控手机功能。请勿将本项目用于违反游戏服务条款的场景。
