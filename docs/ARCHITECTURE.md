# 架构设计与模块扩展指南 (`ARCHITECTURE.md`)

`doudizhu-copilot` 的核心设计目标是**高内聚、低耦合、可插拔**——你可以把任何一个模块当成独立的学习实验台，替换其实现而不影响其余 4 个模块。

---

## 1. 整体数据流与职责边界

```text
┌───────────────────┐     Frame     ┌──────────────────────┐  FrameObservation  ┌────────────────────┐
│ 1. CaptureSource  │──────────────▶│  2. CardRecognizer   │───────────────────▶│ 3. GameStateTracker│
│ (投屏/视频/摄像头) │               │ (OpenCV / YOLO / ...)│                    │ (防抖+记牌+回合状态)│
└───────────────────┘               └──────────────────────┘                    └─────────┬──────────┘
                                                                                          │ GameState
                                                                                          ▼
┌───────────────────┐   UI Signal   ┌──────────────────────┐   Recommendation   ┌────────────────────┐
│ 5. AssistantUI    │◀──────────────│   CopilotPipeline    │◀───────────────────│ 4. StrategyEngine  │
│ (PySide6 / Web)   │               │  (后台线程+缓存编排)  │                    │ (DouZero/MCTS/...) │
└───────────────────┘               └──────────────────────┘                    └────────────────────┘
```

### 核心数据契约 (`src/doudizhu_copilot/models.py`)
- **`Frame`**：归一化后的 BGR 图像 (`np.ndarray`)、时间戳、原始分辨率。
- **`FrameObservation`**：单帧视觉解析结果（`my_hand`、`bottom_cards`、`played_cards[Seat]`、`pass_flags[Seat]`、`active_seat`、`landlord_seat`、`ui_phase_hint`、`debug_boxes`）。
- **`GameState`**：经过状态机确认后的全局局势（`phase`、`landlord_seat`、`my_role`、`my_hand`、`remaining_cards`、`hand_counts`、`bottom_cards`、`play_history`、`last_move`、`active_seat`）。
- **`MoveRecommendation` / `BidAdvice`**：推荐出牌组合、预估胜率、Top-K 备选与叫地主评分。

---

## 2. 如何开发与替换「画面采集模块 (`CaptureSource`)」

**接口位置**：`src/doudizhu_copilot/interfaces.py` → `CaptureSource`

**适用场景**：将 `scrcpy` 投屏替换为 **电脑摄像头实拍手机**、**iOS AirPlay 窗口抓帧** 或 **游戏客户端 WebSocket 直连**。

### 开发步骤
1. 在 `src/doudizhu_copilot/capture/` 下新建文件，例如 `camera.py`：
   ```python
   import time
   import cv2
   from doudizhu_copilot.interfaces import CaptureSource
   from doudizhu_copilot.models import Frame

   class CameraCapture(CaptureSource):
       def __init__(self, camera_index: int = 0, target_size: tuple[int, int] = (1280, 720)):
           self.camera_index = camera_index
           self.target_size = target_size
           self._cap = None

       def start(self) -> None:
           self._cap = cv2.VideoCapture(self.camera_index)
           if not self._cap.isOpened():
               raise RuntimeError(f"Cannot open camera {self.camera_index}")

       def get_frame(self) -> Frame | None:
           if self._cap is None:
               return None
           ok, bgr = self._cap.read()
           if not ok:
               return None
           h, w = bgr.shape[:2]
           resized = cv2.resize(bgr, self.target_size)
           return Frame(image=resized, timestamp=time.monotonic(), source_size=(w, h))

       def stop(self) -> None:
           if self._cap is not None:
               self._cap.release()
               self._cap = None
   ```
2. 在 `src/doudizhu_copilot/ui/main.py` 的 `_start()` 中接入你的新 `CaptureSource` 即可，其余模块零改动。

---

## 3. 如何开发与替换「视觉识别模块 (`CardRecognizer`)」

**接口位置**：`src/doudizhu_copilot/interfaces.py` → `CardRecognizer`

**适用场景**：将 v1 的 `OpenCVTemplateRecognizer` 替换为 **YOLOv8 / YOLO11 目标检测模型**（彻底免疫不同手机分辨率、特效遮挡与摄像头透视变化）。

### 开发步骤
1. 在 `src/doudizhu_copilot/recognition/` 下新建 `yolo_recognizer.py`：
   ```python
   from ultralytics import YOLO
   from doudizhu_copilot.interfaces import CardRecognizer
   from doudizhu_copilot.models import DebugBox, Frame, FrameObservation, GamePhase, Rank, Seat

   class YoloCardRecognizer(CardRecognizer):
       def __init__(self, model_path: str, conf: float = 0.45):
           self.model = YOLO(model_path)
           self.conf = conf

       def recognize(self, frame: Frame) -> FrameObservation:
           results = self.model.predict(frame.image, conf=self.conf, verbose=False)[0]
           h, w = frame.image.shape[:2]
           my_hand, bottom, played = [], [], {Seat.SELF: [], Seat.RIGHT: [], Seat.LEFT: []}
           debug_boxes = []

           for box in results.boxes:
               cls_name = self.model.names[int(box.cls)]
               x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
               cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
               rank = Rank.from_str(cls_name)  # 按模型类别名映射到 Rank
               # 按画面区域分流：底部=手牌，顶部=底牌，中左=上家，中右=下家
               if cy > 0.58:
                   my_hand.append((x1, rank))
               elif cy < 0.15:
                   bottom.append((x1, rank))
               elif cx < 0.45:
                   played[Seat.LEFT].append((x1, rank))
               elif cx > 0.55:
                   played[Seat.RIGHT].append((x1, rank))
               debug_boxes.append(DebugBox(cls_name, (x1, y1, x2 - x1, y2 - y1), float(box.conf)))

           return FrameObservation(
               my_hand=tuple(r for _, r in sorted(my_hand)),
               bottom_cards=tuple(r for _, r in sorted(bottom)),
               played_cards={s: tuple(r for _, r in sorted(v)) for s, v in played.items()},
               active_seat=...,      # 检测 btn_play / clock 类别
               landlord_seat=...,    # 检测 landlord 类别
               ui_phase_hint=GamePhase.PLAYING,
               debug_boxes=tuple(debug_boxes),
           )
   ```
2. 在 `src/doudizhu_copilot/ui/main.py` 中将 `OpenCVTemplateRecognizer(...)` 替换为 `YoloCardRecognizer("weights/yolo_cards.pt")` 即可生效；状态机、记牌器、DouZero 和悬浮窗调试框完全复用！

---

## 4. 如何开发与替换「AI 策略模块 (`StrategyEngine`)」

**接口位置**：`src/doudizhu_copilot/interfaces.py` → `StrategyEngine`

**适用场景**：将 v1 的 `DouZeroStrategy` 替换为 **PerfectDou**（网易开源 NeurIPS 2022 斗地主 AI）、**自研蒙特卡洛树搜索（MCTS）** 或 **手写规则启发式引擎**。

### 开发步骤
1. 在 `src/doudizhu_copilot/strategy/` 下新建 `custom_strategy.py`：
   ```python
   from collections.abc import Sequence
   from doudizhu_copilot.interfaces import StrategyEngine
   from doudizhu_copilot.models import BidAdvice, GameState, MoveOption, MoveRecommendation, Rank, Seat
   from doudizhu_copilot.rules import generate_legal_moves
   from doudizhu_copilot.strategy.bidding import evaluate_bid_heuristic

   class HeuristicStrategy(StrategyEngine):
       def evaluate_bid(self, hand: Sequence[Rank]) -> BidAdvice:
           return evaluate_bid_heuristic(hand)

       def recommend(self, state: GameState) -> MoveRecommendation:
           target = (
               state.last_move.cards
               if (state.last_move and state.last_move.seat != Seat.SELF and not state.last_move.is_pass)
               else None
           )
           legal_moves = generate_legal_moves(state.my_hand, target=target)
           # 示例：优先出张数多、点数小的牌（可替换为 PerfectDou / MCTS 打分）
           scored = sorted(
               legal_moves,
               key=lambda m: (len(m) == 0, -len(m), sum(c.douzero_id() for c in m)),
           )
           top = tuple(MoveOption(cards=m, win_rate=0.5, raw_score=0.0) for m in scored[:3])
           return MoveRecommendation(
               best_move=top[0].cards if top else (),
               win_rate=0.5,
               alternatives=top,
               engine_name="heuristic",
           )
   ```
2. 复用现成的 `generate_legal_moves()` 可直接保证输出 100% 合法；在 `main.py` 中替换 `strategy = HeuristicStrategy()` 即可切换引擎。

---

## 5. 如何替换「展示界面 (`AssistantObserver`)」

**接口位置**：`src/doudizhu_copilot/interfaces.py` → `AssistantObserver`

若想将 PySide6 悬浮窗换成 **FastAPI + WebSocket 网页端**、**终端 TUI** 或 **日志回放分析器**，只需继承 `AssistantObserver` 并实现 `on_state_update(state, recommendation, bid_advice, frame, observation)`，传给 `CopilotPipeline` 即可。

---

## 6. 核心设计亮点：为什么状态机这么稳？

1. **己方回合快照机制 (`GameStateTracker`)**：利用游戏界面在轮到己方时仍保留上/下家出牌与「不出」的特性，只在己方回合触发快照提交，一次记录 `己方出牌(手牌差值) → 下家 → 上家`，免疫对手秒出与自定义闹钟皮肤。
2. **无标注多尺度自动标定 (`auto_calibrate.py`)**：打包内置 34 张基准模板，用户只需提供 3~5 张任意顺序截图，通过多尺度匹配自动反推新机型的 X/Y 缩放比、定位所有 ROI、切割原生模板并自动红黑双色互补。
