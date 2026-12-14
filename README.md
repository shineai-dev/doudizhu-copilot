# `doudizhu-copilot`

面向学习的 **Android 斗地主实时辅助与 AI 决策系统**（Windows 宿主 + Python），完整跑通 **「投屏采集 → 识牌记牌 → AI 决策 → 实时显示建议」** 全链路。

系统采用 **5 模块可插拔架构**，每个模块之间仅通过强类型数据契约与抽象基类解耦，后续可单独替换任意模块（例如将 OpenCV 模板匹配替换为 YOLO、将 DouZero 替换为 PerfectDou / 自研 MCTS、将投屏输入替换为摄像头实拍），无需改动其余模块。

---

## 架构总览

```text
[1. CaptureSource] ──Frame──▶ [2. CardRecognizer] ──FrameObservation──▶ [3. GameStateTracker]
  - ScrcpyCapture (USB/WiFi)    - OpenCVTemplateRecognizer (3尺寸模板)      - 防抖 + 回合状态机 + 独立记牌器
  - VideoFileCapture (MP4)      - (可扩展: YOLO 目标检测)                         │
                                                                              GameState
                                                                                  ▼
[5. AssistantObserver] ◀──GameState + 建议── [4. StrategyEngine]
  - PySide6OverlayWindow (置顶悬浮窗)            - DouZeroStrategy (PyTorch CPU ~55ms)
  - (可扩展: Web 面板)                          - 叫地主强度评估 (可扩展: PerfectDou / MCTS)
```

---

## 快速开始

### 1. 环境准备
- Windows 10/11 + Python 3.11+（推荐使用 `.venv`）
- 安装依赖：
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\python.exe -m pip install pytest numpy mss pywin32 opencv-python PySide6-Essentials
  .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
  ```
- 安装 `scrcpy`（内置 `adb`，支持 USB 与 WiFi 无线投屏）：
  ```powershell
  winget install --id Genymobile.scrcpy
  ```
- 下载 **DouZero WP 预训练权重**（`landlord.ckpt`、`landlord_down.ckpt`、`landlord_up.ckpt`），放入 `weights/douzero/` 目录（可从 [kwai/DouZero](https://github.com/kwai/DouZero#pretrained-models) 或 Hugging Face 镜像 `palemoky/douzero-baselines` 获取）。

### 2. 启动悬浮窗
- **一键启动**：直接双击项目根目录的 `start.bat`。
- **命令行启动**：
  ```powershell
  $env:PYTHONPATH = "src"
  .\.venv\Scripts\python.exe -m doudizhu_copilot.ui.main
  ```
- `scrcpy` 投屏窗口默认打开在屏幕左侧（960px 宽），悬浮窗自动停靠在右侧，互不遮挡；底层优先使用 `PrintWindow` 穿透抓帧，即使把悬浮窗拖到投屏上方也不会影响识别。

---

## 手机连接方式（USB / WiFi）

1. 手机开启 **设置 → 关于手机 → 连点版本号 7 次** 打开开发者模式，进入 **开发者选项** 开启 **USB 调试**（部分机型需同时开启「USB 调试（安全设置）」）。
2. **USB 有线投屏**：插上数据线 → 通知栏选「传输文件」→ 手机点「始终允许 USB 调试」→ 悬浮窗选 **USB 投屏 (scrcpy)** → 点 **开始分析**。
3. **WiFi 无线投屏（Android 11+）**：
   - 手机开启 **开发者选项 → 无线调试**，点 **使用配对码配对设备**；
   - 在电脑终端配对一次：`adb pair <IP>:<配对端口> <6位配对码>`（也可用 `adb mdns services` 自动发现配对端口与连接端口）；
   - 悬浮窗选 **WiFi 投屏 (ADB)** → 输入无线调试主页面显示的 `<IP>:<连接端口>` → 点 **开始分析**。

---

## 新用户机型适配：4 类截图清单

不同手机屏幕比例（16:9、19.5:9、20:9 等）与皮肤下，牌面坐标和尺寸会有差异。新用户适配自己的手机时，只需在正常玩一两局的过程中随手截齐以下 **4 类游戏截图**（手机系统截图后可通过 `adb pull /sdcard/DCIM/Screenshots/` 拉到电脑，或用录屏 MP4 抽帧），即可完成全套标定与模板生成：

| # | 需要截取的画面 | 用于提取的元素 |
| :--- | :--- | :--- |
| **1** | **叫地主 / 抢地主界面（1 张）** | `叫地主` 按钮模板 + 首批 17 张手牌点数 |
| **2** | **加倍界面（1 张）** | `加倍 / 超级加倍` 按钮模板 + 顶部 3 张底牌坐标与小号模板 + 20 张手牌 |
| **3** | **己方出牌界面（1 张）** | `出牌` 按钮模板 + 己方/对手「地主」徽章 +「不出」提示 |
| **4** | **对手出牌界面（1~2 张）** | 对手出牌区真实缩放比例（`played/` 模板）+ 补齐前面未出现的剩余点数 |

> **提示**：
> - 斗地主只看 15 种逻辑点数（`3~2`、小王、大王）；同一点数只要截到红色或黑色中的任意一种，即可通过红/黑墨色互换自动补齐另一色。
> - 闹钟支持自定义付费皮肤，系统已内置**皮肤无关**的回合检测（己方优先识别固定「出牌」按钮，对手支持前景对比度兜底检测）。
> - 手动微调 ROI 或单张模板可使用内置标定工具：
>   ```powershell
>   $env:PYTHONPATH = "src"
>   .\.venv\Scripts\python.exe -m doudizhu_copilot.tools.calibrate --scrcpy --mode preview
>   ```

---

## 模块替换指南（学习扩展）

所有模块接口定义在 `src/doudizhu_copilot/interfaces.py`，数据契约在 `src/doudizhu_copilot/models.py`：
- **换采集源**（如接入摄像头）：继承 `CaptureSource`，实现 `start() / get_frame() / stop()`。
- **换识牌算法**（如接入 YOLO）：继承 `CardRecognizer`，实现 `recognize(frame) -> FrameObservation`。
- **换决策 AI**（如接入 PerfectDou / 自研 MCTS）：继承 `StrategyEngine`，实现 `recommend(state)` 与 `evaluate_bid(hand)`。
- **换展示界面**（如接入 Web 面板）：继承 `AssistantObserver`，实现 `on_state_update(...)`。

---

## 运行单元测试

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
.\.venv\Scripts\pytest.exe -v
```

*免责声明：本项目仅用于计算机视觉、状态机工程与强化学习博弈算法的学习研究，系统为纯只读分析，不包含任何自动点击或操作手机功能。*
