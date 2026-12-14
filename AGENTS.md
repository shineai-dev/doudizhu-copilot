# AGENTS.md — `doudizhu-copilot` 开发与协作指南

本文件面向参与本项目开发、调试与模块扩展的开发者与 AI Coding Agent，说明项目的整体架构、核心不变量、编码规范与验证标准。

---

## 1. 项目定位与边界

- **目标**：Windows 宿主 + Android 手机的**只读**斗地主实时辅助与学习系统（标准三人 54 张经典玩法），跑通「投屏采集 → 识牌记牌 → AI 决策 → 实时显示建议」全链路。
- **硬边界**：
  - 严禁向手机注入自动点击/滑动/出牌指令（纯只读分析）。
  - 严禁在未通过单元测试的情况下提交修改。
  - 各模块必须通过 `interfaces.py` 与 `models.py` 通信，**禁止跨模块耦合**（例如 `GameStateTracker` 不得导入 OpenCV / PyTorch / PySide6）。

---

## 2. 整体架构与目录映射

```text
CaptureSource ──Frame──▶ CardRecognizer ──FrameObservation──▶ GameStateTracker ──GameState──▶ StrategyEngine
                                                                      │                             │
                                                                      └──────▶ AssistantObserver ◀──┘
```

| 路径 | 职责 | 可替换接口 |
| :--- | :--- | :--- |
| `src/doudizhu_copilot/models.py` | 不可变数据契约（`Rank`, `Seat`, `Role`, `GamePhase`, `Frame`, `FrameObservation`, `PlayRecord`, `GameState`, `MoveRecommendation`, `BidAdvice`, `FULL_DECK`） | 全局共享契约 |
| `src/doudizhu_copilot/interfaces.py` | 4 个核心抽象基类：`CaptureSource`, `CardRecognizer`, `StrategyEngine`, `AssistantObserver` | 插件契约 |
| `src/doudizhu_copilot/rules.py` | 标准 54 张斗地主牌型判定（含多义飞机 `classify_move_candidates`）、大小比较与 DouZero 兼容合法动作生成器 | 规则底座 |
| `src/doudizhu_copilot/capture/` | `ScrcpyCapture`（USB/WiFi ADB + `PrintWindow` 防遮挡抓帧）与 `VideoFileCapture`（离线 MP4 回放） | `CaptureSource` |
| `src/doudizhu_copilot/recognition/` | `LayoutConfig`（归一化 ROI）与 `OpenCVTemplateRecognizer`（3 尺寸左上角字形模板 + NMS + 皮肤无关闹钟检测） | `CardRecognizer` |
| `src/doudizhu_copilot/state/tracker.py` | `GameStateTracker`（己方回合快照提交、多帧防抖、独立 54 张记牌器、地主身份与手牌自纠偏） | 通用状态机 |
| `src/doudizhu_copilot/strategy/` | `DouZeroStrategy`（PyTorch CPU 批量推理 + `LandlordLstmModel`/`FarmerLstmModel`）与 `evaluate_bid_heuristic` | `StrategyEngine` |
| `src/doudizhu_copilot/pipeline.py` | `CopilotPipeline`（后台线程编排、`threading.Lock` 并发保护、推荐结果缓存与错误转发） | 管线编排 |
| `src/doudizhu_copilot/tools/` | `auto_calibrate.py`（无标注多尺度自动标定）、`adb_screenshots.py`（ADB 拉取手机截图）、`calibrate.py`（手动标定工具） | 标定工具 |
| `src/doudizhu_copilot/ui/` | `PySide6OverlayWindow`、`CalibrationDialog`、`PhoneShotPickerDialog`、`main.py` | `AssistantObserver` |
| `src/doudizhu_copilot/assets/baseline_templates/` | 内置 34 张基准模板（28 手牌字形 + 6 图标），供新机型多尺度自动标定使用 | 基准资产 |

详细的模块替换开发教程见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

---

## 3. 核心工程不变量（修改前必读）

1. **状态机采用「己方回合快照提交」（Self-Turn Snapshot）**：
   - 欢乐斗地主在轮到 `SELF` 出牌时，上家和下家的最新出牌或「不出」仍停留在桌面上。
   - `GameStateTracker` 仅在 `SELF` 回合上升沿（或快回合手牌严格减少 / 对手桌面变化）提交一次 `SELF → RIGHT → LEFT` 快照，彻底避免对手快过漏帧、自定义闹钟皮肤干扰和历史乒乓重复。
   - `obs.active_seat != Seat.SELF` 的离场计数 `_not_self_streak` **独立于全帧签名防抖**，确保炸弹/火箭爆炸动画不会锁死 `_on_self_turn`。
2. **地主归属与手牌数硬约束**：
   - 农民手牌绝不可能 `≥ 18` 张；手牌 `≥ 18` 张时强制锁定 `landlord_seat = Seat.SELF`。
   - 每次地主归属自纠偏后必须调用 `_compute_hand_counts()` 按「地主 20 / 两农民各 17」重算三家剩余张数。
3. **Windows 平台专项约束**：
   - `ScrcpyCapture` 调用 `adb` / `scrcpy` 时必须通过 `_adb_env()` 隔离进程级 `TMP/TEMP`，防止多进程争抢 `%TEMP%\adb.log` 报 `Permission denied`。
   - 抓帧优先调用 `PrintWindow(hwnd, dc, PW_CLIENTONLY | PW_RENDERFULLCONTENT)` 防止置顶悬浮窗遮挡，失败或全黑时回退 `mss`。
   - 无头运行 Qt 单元测试前必须设置环境变量 `QT_QPA_PLATFORM=offscreen`。
4. **DouZero 特征与胜率映射**：
   - `LandlordLstmModel` 输入 `z: (B, 5, 162)`, `x: (B, 373)`（特征顺序为 `up_played, down_played, up_cnt, down_cnt`）；`FarmerLstmModel` 输入 `x: (B, 484)`。
   - 自由出牌（`last_move is None` 或 `last_move.seat == Seat.SELF`）时 `last_move_vec` 必须全零，且合法动作列表绝不包含 `PASS`。
   - 胜率映射使用平滑截断线性 `max(0.0, min(1.0, (raw + 1.0) / 2.0))`，禁止在 `±1.0` 处分段跳变。

---

## 4. 编码规范

- **Python 版本与类型标注**：Python 3.11+，所有模块顶部使用 `from __future__ import annotations`，公共函数与类方法必须具备完整类型签名。
- **数据结构不可变优先**：跨模块传递的状态与观测均使用 `@dataclass(frozen=True)`，避免后台线程与 Qt 主线程共享可变状态引发竞态。
- **线程安全**：`CopilotPipeline` 后台线程只能通过 Qt `Signal`（`QtObserverBridge`）更新 `PySide6OverlayWindow`，严禁在工作线程直接操作 Qt 控件。
- **TDD 纪律**：新增功能或修 bug 必须先写能复现问题的失败测试（RED），再写最小实现通过（GREEN），最后跑完整测试套件确认零回归。
- **提交规范**：采用 Conventional Commits（`feat:`, `fix:`, `refactor:`, `docs:`, `chore:`），禁止将大体积权重（`weights/`）、个人录屏（`samples/*.mp4`）、本机标定文件（`config/layout.json`, `config/templates/`, `config/history.json`, `config/calibration_shots/`）提交进 Git。
- **提交前自动安全扫描**：本仓库内置 `.githooks/pre-commit`（自动执行 `gitleaks protect --staged` + GitHub noreply 邮箱校验）与 `.github/workflows/ci.yml`。新克隆仓库后执行 `git config core.hooksPath .githooks` 即可启用本地钩子。

---

## 5. 开发与测试命令

```powershell
# 运行全量单元测试（无头模式）
$env:QT_QPA_PLATFORM = "offscreen"
.\.venv\Scripts\pytest.exe -v

# 启动桌面悬浮窗
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m doudizhu_copilot.ui.main

# 手动单帧调试 / 标定预览
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m doudizhu_copilot.tools.calibrate --scrcpy --mode preview
```
