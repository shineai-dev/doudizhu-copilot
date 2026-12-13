# `doudizhu-copilot` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a modular, CPU-friendly Python real-time Dou Dizhu assistant (`CaptureSource → CardRecognizer → GameStateTracker → StrategyEngine → AssistantUI`) for Android 《欢乐斗地主》 over USB/WiFi `scrcpy` (plus offline MP4 replay), with an interactive ROI/template calibration tool.

**Architecture:** Five decoupled modules communicate exclusively through immutable dataclasses in `models.py` and abstract base classes in `interfaces.py`. Visual recognition uses normalized ROI coordinates (`config/layout.json`) and three scale-specific top-left rank template sets (`hand`, `played`, `bottom`) with NMS; turn progression is driven by debounced countdown-clock (`active_seat`) transitions so consecutive passes and repeated plays never desync the card counter or DouZero's chronological `play_history`.

**Tech Stack:** Python 3.11+ (managed via `uv`), OpenCV (`opencv-python`), NumPy, PyTorch (CPU wheel for DouZero inference), `mss` + `pywin32` (Win32 window capture), PySide6 (always-on-top overlay & calibration UI), `pytest` + `pytest-qt`. External tools: `scrcpy` and `adb`.

**Spec:** `docs/superpowers/specs/2026-12-13-doudizhu-copilot-design.md`

## Global Constraints

- Target OS: Windows PC host + Android phone (`scrcpy` + `adb` over USB or WiFi).
- Read-only assistant: must NOT inject touch/click input back to the phone.
- Game rules: standard 3-player 54-card classic Dou Dizhu (15 logical ranks `3..2, B, R`; landlord 20 cards, peasants 17 cards each; matches DouZero's exact legal move vocabulary).
- CPU-only runtime: v1 must run smoothly on Windows CPU without CUDA, targeting end-to-end latency < 300ms.
- Independent card counter: must compute `remaining_cards` solely from the 54-card deck minus `my_hand` and committed `play_history` (never rely on any in-game card-counter item).
- Pluggable architecture: swapping `CaptureSource`, `CardRecognizer`, `StrategyEngine`, or `AssistantUI` must not require modifying `GameStateTracker` or other modules.

## Review Focus

- **Consecutive `PASS` or identical back-to-back plays across seats:** When `RIGHT` passes and `LEFT` passes (or two seats play the same rank in consecutive turns), `GameStateTracker` must commit each turn on `active_seat` transition without dropping passes or collapsing duplicate plays. *(Tested in Task 5)*
- **Raised/selected hand cards & effect overlays ("顺子") in played areas:** Top-left rank template matching with vertical-tolerant NMS must detect all cards accurately when a hand card pops up vertically or when effect text covers the bottom half of played cards. *(Tested in Task 4)*
- **Single-frame animation flicker during dealing or card flight:** 1–2 frames of transient garbage in `my_hand`, `played_cards`, or `active_seat` must not corrupt `remaining_cards` or trigger false phase transitions. *(Tested in Task 5)*
- **Missing `scrcpy`/`adb` binaries, window resizing, or window closure mid-game:** `ScrcpyCapture` must normalize captured frames to the calibrated reference resolution regardless of window size and raise/report clear actionable errors instead of crashing when tools are missing or the window disappears. *(Tested in Task 3)*
- **Missing DouZero weights or illegal pass when leading a free trick:** `DouZeroStrategy` must never recommend `PASS` when `last_move` is `None` (or belongs to `SELF`) and must surface a clear error/download path if weight files are missing. *(Tested in Task 6)*

---

## File Map

- `pyproject.toml`, `.gitignore` — project metadata, dependencies, pytest config, CLI entrypoints (`doudizhu-copilot`, `doudizhu-calibrate`).
- `config/layout.example.json` — default normalized ROI coordinates for 16:9 《欢乐斗地主》.
- `src/doudizhu_copilot/models.py` — `Rank`, `Seat`, `Role`, `GamePhase`, `Frame`, `DebugBox`, `FrameObservation`, `PlayRecord`, `GameState`, `MoveOption`, `MoveRecommendation`, `BidAdvice`.
- `src/doudizhu_copilot/interfaces.py` — `CaptureSource`, `CardRecognizer`, `StrategyEngine`, `AssistantObserver`.
- `src/doudizhu_copilot/rules.py` — move classification, move comparison, and DouZero-compatible legal move generator.
- `src/doudizhu_copilot/capture/video_file.py` — `VideoFileCapture` (MP4 playback for offline dev/testing).
- `src/doudizhu_copilot/capture/scrcpy.py` — `ScrcpyCapture` (USB/WiFi ADB + `scrcpy` launcher + Win32 window capture via `mss`).
- `src/doudizhu_copilot/recognition/layout.py` — `ROIRect`, `LayoutConfig` load/save and pixel-box projection.
- `src/doudizhu_copilot/recognition/opencv_template.py` — `OpenCVTemplateRecognizer` (3-zone top-left rank templates, NMS, turn-clock & phase/landlord detection).
- `src/doudizhu_copilot/state/tracker.py` — `GameStateTracker` (debounce, clock-driven commits, independent 54-card counter, reset/resync).
- `src/doudizhu_copilot/strategy/bidding.py` — `evaluate_bid_heuristic` (0–100 strength score + `叫地主`/`不叫`).
- `src/doudizhu_copilot/strategy/douzero_model.py` — self-contained DouZero PyTorch network (`LandlordLstmModel`, `FarmerLstmModel`), state feature encoder, and weight loader/downloader.
- `src/doudizhu_copilot/strategy/douzero_strategy.py` — `DouZeroStrategy` implementing `StrategyEngine`.
- `src/doudizhu_copilot/pipeline.py` — `CopilotPipeline` orchestrating `Capture → Recognizer → Tracker → Strategy → Observer`.
- `src/doudizhu_copilot/tools/calibrate.py` — interactive ROI & 3-zone template extractor + dry-run preview.
- `src/doudizhu_copilot/ui/overlay.py` — `PySide6OverlayWindow` always-on-top side panel.
- `src/doudizhu_copilot/ui/main.py` — CLI entrypoints.

---

### Task 1: Project Scaffold, Core Data Models & Module Interfaces

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `src/doudizhu_copilot/__init__.py`
- Create: `src/doudizhu_copilot/models.py`
- Create: `src/doudizhu_copilot/interfaces.py`
- Test: `tests/test_models_and_rules.py`

**Interfaces:**
- Produces:
  - `Rank(Enum)` with 15 members (`THREE="3"`, ..., `TEN="10"`, `J="J"`, `Q="Q"`, `K="K"`, `A="A"`, `TWO="2"`, `BLACK_JOKER="B"`, `RED_JOKER="R"`), `Rank.douzero_id() -> int` (mapping `3..2 -> 3..14, 17`, `B -> 20`, `R -> 30`), `Rank.from_str(s: str) -> Rank`, `FULL_DECK: Counter[Rank]` (54 cards).
  - `Seat(Enum)`: `SELF`, `RIGHT`, `LEFT` with `Seat.next_counterclockwise() -> Seat` (`SELF -> RIGHT -> LEFT -> SELF`).
  - `Role(Enum)`: `LANDLORD`, `LANDLORD_DOWN`, `LANDLORD_UP`.
  - `GamePhase(Enum)`: `IDLE`, `BIDDING`, `DOUBLING`, `PLAYING`, `GAME_OVER`.
  - Dataclasses: `Frame`, `DebugBox`, `FrameObservation`, `PlayRecord`, `GameState`, `MoveOption`, `MoveRecommendation`, `BidAdvice`.
  - ABCs in `interfaces.py`: `CaptureSource`, `CardRecognizer`, `StrategyEngine`, `AssistantObserver`.

- [ ] **Step 1: Initialize git repo, `.gitignore`, and `pyproject.toml` with `uv` virtual environment**

Create `.gitignore` (ignoring `.venv/`, `__pycache__/`, `.pytest_cache/`, `weights/`, `samples/*.mp4`, `config/layout.json`, `config/templates/`) and `pyproject.toml` targeting Python `>=3.11,<3.14` with dependencies: `numpy`, `opencv-python`, `mss`, `PySide6`, `torch` (CPU index), `pywin32; sys_platform == "win32"`, and dev dependency `pytest`. Run:
```powershell
git init
uv venv --python 3.11
uv pip install -e ".[dev]" --extra-index-url https://download.pytorch.org/whl/cpu
```
Expected: `.venv` created and `uv run pytest --version` succeeds.

- [ ] **Step 2: Write failing tests for core models and interfaces**

In `tests/test_models_and_rules.py`:
```python
def test_full_deck_has_54_cards_and_valid_douzero_ids():
    assert sum(FULL_DECK.values()) == 54
    assert FULL_DECK[Rank.BLACK_JOKER] == 1
    assert FULL_DECK[Rank.RED_JOKER] == 1
    assert FULL_DECK[Rank.THREE] == 4
    assert Rank.THREE.douzero_id() == 3
    assert Rank.TWO.douzero_id() == 17
    assert Rank.BLACK_JOKER.douzero_id() == 20
    assert Rank.RED_JOKER.douzero_id() == 30

def test_seat_turn_order():
    assert Seat.SELF.next_counterclockwise() == Seat.RIGHT
    assert Seat.RIGHT.next_counterclockwise() == Seat.LEFT
    assert Seat.LEFT.next_counterclockwise() == Seat.SELF
```

- [ ] **Step 3: Run test to verify it fails**

Run: `uv run pytest tests/test_models_and_rules.py -v`
Expected: FAIL with `ModuleNotFoundError` / `ImportError`.

- [ ] **Step 4: Implement `models.py` and `interfaces.py`**

Implement all enums, dataclasses (`Frame`, `DebugBox`, `FrameObservation`, `PlayRecord`, `GameState`, `MoveOption`, `MoveRecommendation`, `BidAdvice`), and ABCs (`CaptureSource`, `CardRecognizer`, `StrategyEngine`, `AssistantObserver`) in `src/doudizhu_copilot/models.py` and `src/doudizhu_copilot/interfaces.py`.

- [ ] **Step 5: Run tests and commit**

Run: `uv run pytest tests/test_models_and_rules.py -v`
Expected: PASS.
Commit:
```powershell
git add pyproject.toml .gitignore docs/ src/doudizhu_copilot/ tests/test_models_and_rules.py
git commit -m "feat: scaffold project, core data models, and module interfaces"
```

---

### Task 2: Standard Dou Dizhu Rules & Legal Move Generator

**Files:**
- Create: `src/doudizhu_copilot/rules.py`
- Modify: `tests/test_models_and_rules.py`

**Interfaces:**
- Consumes: `Rank` from `doudizhu_copilot.models`.
- Produces:
  - `MoveType(Enum)`: `PASS`, `SINGLE`, `PAIR`, `TRIPLE`, `TRIPLE_SINGLE`, `TRIPLE_PAIR`, `STRAIGHT`, `DOUBLE_STRAIGHT`, `AIRPLANE`, `AIRPLANE_SINGLES`, `AIRPLANE_PAIRS`, `FOUR_TWO_SINGLES`, `FOUR_TWO_PAIRS`, `BOMB`, `ROCKET`.
  - `ParsedMove(move_type: MoveType, main_rank: int, length: int, cards: tuple[Rank, ...])`
  - `classify_move(cards: Sequence[Rank]) -> ParsedMove | None`
  - `can_beat(candidate: Sequence[Rank], target: Sequence[Rank] | None) -> bool`
  - `generate_legal_moves(hand: Counter[Rank], target: Sequence[Rank] | None) -> list[tuple[Rank, ...]]` (returns `()` for PASS only when `target` is non-empty; matches DouZero's exact legal move vocabulary).

- [ ] **Step 1: Write failing tests covering all standard move types and edge cases**

Append to `tests/test_models_and_rules.py`:
- `test_classify_standard_moves`: verifies `SINGLE`, `PAIR`, `TRIPLE`, `TRIPLE_SINGLE`, `TRIPLE_PAIR`, `STRAIGHT` (5+ consecutive, no `2`/Jokers), `DOUBLE_STRAIGHT` (3+ pairs), `AIRPLANE` (+ singles/pairs wings), `FOUR_TWO_SINGLES`, `FOUR_TWO_PAIRS`, `BOMB`, `ROCKET`, and rejects invalid straights containing `2` (`Q-K-A-2-3`).
- `test_can_beat_hierarchy`: verifies bomb beats non-bomb, higher bomb beats lower bomb, rocket beats everything, same-type same-length comparison works, mismatched length fails.
- `test_generate_legal_moves_free_lead_never_includes_pass`: when `target is None`, `()` is NOT in returned moves.
- `test_generate_legal_moves_following_target`: given hand `[3, 3, 4, 4, 5, 5, 2, 2, 2, 2, B, R]` and `target=[K]`, returns `[2]`, `[B]`, `[R]`, `[2,2,2,2]`, `[B,R]`, and `()` (PASS).

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_models_and_rules.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'doudizhu_copilot.rules'`.

- [ ] **Step 3: Implement `src/doudizhu_copilot/rules.py`**

Implement `MoveType`, `ParsedMove`, `classify_move`, `can_beat`, and `generate_legal_moves` covering all 15 DouZero-compatible move types. Keep move representations sorted deterministically by `Rank.douzero_id()`.

- [ ] **Step 4: Run tests and commit**

Run: `uv run pytest tests/test_models_and_rules.py -v`
Expected: PASS.
Commit:
```powershell
git add src/doudizhu_copilot/rules.py tests/test_models_and_rules.py
git commit -m "feat: add standard Dou Dizhu move classifier and legal move generator"
```

---

### Task 3: Capture Sources (`VideoFileCapture` & `ScrcpyCapture`)

**Files:**
- Create: `src/doudizhu_copilot/capture/__init__.py`
- Create: `src/doudizhu_copilot/capture/video_file.py`
- Create: `src/doudizhu_copilot/capture/scrcpy.py`
- Test: `tests/test_capture.py`

**Interfaces:**
- Consumes: `Frame` from `models.py`, `CaptureSource` from `interfaces.py`.
- Produces:
  - `VideoFileCapture(video_path: str | Path, target_size: tuple[int, int] = (1280, 720), sample_fps: float = 5.0, realtime: bool = False)` implementing `CaptureSource` (plus `seek_seconds(sec: float)` and `frame_at(sec: float) -> Frame | None` for calibration/tests).
  - `ScrcpyConnectionConfig(mode: Literal["usb", "wifi"] = "usb", wifi_address: str | None = None, window_title: str = "doudizhu-copilot-scrcpy", target_size: tuple[int, int] = (1280, 720), sample_fps: float = 8.0, scrcpy_path: str | None = None, adb_path: str | None = None)`
  - `ScrcpyCapture(config: ScrcpyConnectionConfig)` implementing `CaptureSource`, raising `CaptureError` with clear actionable message when `scrcpy`/`adb` is missing, WiFi connect fails, or the window closes.

- [ ] **Step 1: Write failing tests for `VideoFileCapture` and `ScrcpyCapture`**

In `tests/test_capture.py`:
- `test_video_file_capture_reads_and_normalizes_sample_mp4`: creates a tiny synthetic MP4 via `cv2.VideoWriter` in `tmp_path` (plus optionally checks `samples/*.mp4` if present), verifies `start()`, `get_frame()` returns `Frame` with shape `(720, 1280, 3)` and monotonic `timestamp`, and `stop()` releases cleanly.
- `test_scrcpy_capture_missing_binary_raises_clear_error`: mocks `shutil.which` returning `None`, asserts `ScrcpyCapture.start()` raises `CaptureError` mentioning `scrcpy`.
- `test_scrcpy_capture_wifi_mode_runs_adb_connect_and_resizes_frame`: mocks `subprocess.run`, `subprocess.Popen`, Win32 window rect lookup, and `mss` grab (returning a `960x540` BGRA buffer), asserts `adb connect 192.168.1.5:5555` is invoked and `get_frame()` normalizes output to `(720, 1280, 3)` BGR.
- `test_scrcpy_capture_window_closed_returns_none_or_raises_cleanly`: mocks window disappearing mid-session, asserts `get_frame()` returns `None` without crashing.

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_capture.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `video_file.py` and `scrcpy.py`**

- `VideoFileCapture`: uses `cv2.VideoCapture`, samples at `sample_fps`, resizes to `target_size` (`cv2.INTER_AREA` / `cv2.INTER_LINEAR`).
- `ScrcpyCapture`: resolves `adb` and `scrcpy` executables (config override or `shutil.which`), runs `adb connect` in WiFi mode, launches `scrcpy --window-title <title> --no-audio`, locates the Win32 client rect via `win32gui.FindWindow` + `GetClientRect`/`ClientToScreen`, captures with `mss`, strips alpha to BGR, and normalizes to `target_size`.

- [ ] **Step 4: Run tests and commit**

Run: `uv run pytest tests/test_capture.py -v`
Expected: PASS.
Commit:
```powershell
git add src/doudizhu_copilot/capture/ tests/test_capture.py
git commit -m "feat: add VideoFileCapture and USB/WiFi ScrcpyCapture sources"
```

---

### Task 4: Layout Config & `OpenCVTemplateRecognizer`

**Files:**
- Create: `config/layout.example.json`
- Create: `src/doudizhu_copilot/recognition/__init__.py`
- Create: `src/doudizhu_copilot/recognition/layout.py`
- Create: `src/doudizhu_copilot/recognition/opencv_template.py`
- Test: `tests/test_recognizer.py`

**Interfaces:**
- Consumes: `Frame`, `FrameObservation`, `DebugBox`, `Rank`, `Seat`, `GamePhase` from `models.py`; `CardRecognizer` from `interfaces.py`.
- Produces:
  - `ROIRect(x: float, y: float, w: float, h: float)` with `to_pixels(width: int, height: int) -> tuple[int, int, int, int]`.
  - `LayoutConfig(reference_size: tuple[int, int], rois: dict[str, ROIRect], thresholds: dict[str, float])` with `LayoutConfig.load(path)` and `save(path)`. Required ROI keys: `my_hand`, `bottom_cards`, `play_self`, `play_right`, `play_left`, `pass_self`, `pass_right`, `pass_left`, `clock_self`, `clock_right`, `clock_left`, `landlord_self`, `landlord_right`, `landlord_left`, `btn_bid`, `btn_double`, `btn_play`.
  - `OpenCVTemplateRecognizer(layout: LayoutConfig, templates_dir: str | Path)` implementing `CardRecognizer`. Expects subdirectories `hand/`, `played/`, `bottom/` (each containing `<RANK>_red.png` / `<RANK>_black.png` or `<RANK>.png` top-left rank glyphs) and `icons/` (`clock.png`, `pass.png`, `landlord.png`, `btn_bid.png`, `btn_double.png`, `btn_play.png`).

- [ ] **Step 1: Write failing tests including raised hand cards and effect-overlay occlusion**

In `tests/test_recognizer.py`:
- `test_layout_config_roundtrip_and_pixel_projection`: saves and reloads `LayoutConfig` via `tmp_path`, verifies `ROIRect(0.1, 0.5, 0.8, 0.3).to_pixels(1280, 720) == (128, 360, 1024, 216)`.
- `test_recognizer_detects_three_scales_and_raised_hand_cards`: builds a synthetic `1280x720` frame with distinct synthetic glyph templates placed in `my_hand` (one card shifted vertically upward by 18px to simulate selection pop-up), `played_left` (with an orange rectangle occluding the bottom 50% of the cards to simulate "顺子" effect text), and `bottom_cards` (smaller scale). Asserts `OpenCVTemplateRecognizer.recognize(frame)` returns exact `my_hand`, `played_cards[Seat.LEFT]`, and `bottom_cards` without double-counting or missing the raised/occluded cards.
- `test_recognizer_detects_active_seat_clock_pass_and_landlord`: places `clock.png` in `clock_right`, `pass.png` in `pass_left`, `landlord.png` in `landlord_self`, and `btn_play.png` absent; asserts `obs.active_seat == Seat.RIGHT`, `obs.pass_flags[Seat.LEFT] is True`, `obs.landlord_seat == Seat.SELF`.

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_recognizer.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `layout.py`, `opencv_template.py`, and `config/layout.example.json`**

- Use `cv2.matchTemplate(..., cv2.TM_CCOEFF_NORMED)` on BGR templates (preserving red vs black distinction for Jokers and suits).
- Apply horizontal-priority NMS (suppressing overlapping detections within `min_dx` of a higher-score match while tolerating vertical pop-up offset in `my_hand`).
- Populate `config/layout.example.json` with reasonable 16:9 normalized ROI defaults matching the observed 《欢乐斗地主》 recording layout.

- [ ] **Step 4: Run tests and commit**

Run: `uv run pytest tests/test_recognizer.py -v`
Expected: PASS.
Commit:
```powershell
git add config/layout.example.json src/doudizhu_copilot/recognition/ tests/test_recognizer.py
git commit -m "feat: add normalized LayoutConfig and 3-scale OpenCVTemplateRecognizer"
```

---

### Task 5: Turn-Clock-Driven `GameStateTracker` & Independent Card Counter

**Files:**
- Create: `src/doudizhu_copilot/state/__init__.py`
- Create: `src/doudizhu_copilot/state/tracker.py`
- Test: `tests/test_state_tracker.py`

**Interfaces:**
- Consumes: `FrameObservation`, `GameState`, `GamePhase`, `PlayRecord`, `Rank`, `Seat`, `Role`, `FULL_DECK` from `models.py`; `classify_move` from `rules.py`.
- Produces:
  - `GameStateTracker(debounce_frames: int = 3)` with:
    - `update(obs: FrameObservation) -> GameState`
    - `reset() -> GameState` (manual "新局重置")
    - `resync_hand(hand: Sequence[Rank]) -> GameState` (manual "重新同步当前手牌")
    - `state` property returning current `GameState`.

- [ ] **Step 1: Write failing tests for debouncing, clock transitions, consecutive passes, duplicate plays, and card counter**

In `tests/test_state_tracker.py`:
- `test_phase_flow_idle_bidding_doubling_playing`: feeds sequences of 3 consistent `FrameObservation`s per phase (`IDLE` → `BIDDING` with 17 cards → `DOUBLING` with `landlord_seat=Seat.SELF`, 20 cards, 3 `bottom_cards` → `PLAYING` with `active_seat=Seat.SELF`); asserts `state.phase == GamePhase.PLAYING`, `state.my_role == Role.LANDLORD`, `state.hand_counts == {SELF: 20, RIGHT: 17, LEFT: 17}`, and `sum(state.remaining_cards.values()) == 34`.
- `test_single_frame_flicker_does_not_corrupt_state`: sends 1–2 corrupted observations (wrong `my_hand` or spurious `active_seat`) surrounded by valid frames; asserts `state.play_history` and `state.remaining_cards` remain unchanged.
- `test_clock_transition_commits_consecutive_passes_and_duplicate_plays`: simulates `SELF` plays `[4]` (`active_seat: SELF -> RIGHT`), `RIGHT` passes (`RIGHT -> LEFT`), `LEFT` passes (`LEFT -> SELF`), `SELF` leads `[4]` again (`SELF -> RIGHT`). Asserts `play_history` has 4 records (`[4]`, `PASS`, `PASS`, `[4]`), `remaining_cards` is exact, `last_move` resets after two consecutive passes, and `hand_counts[SELF]` decremented twice.
- `test_manual_reset_and_resync_hand`: verifies `reset()` returns to `IDLE` with full 54-card deck and `resync_hand(...)` recalculates `remaining_cards` cleanly.

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_state_tracker.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/doudizhu_copilot/state/tracker.py`**

Implement debounced observation smoothing (`debounce_frames`), `IDLE → BIDDING → DOUBLING → PLAYING → GAME_OVER` transitions, `active_seat`-driven turn commits (reading `S_prev`'s `played_cards` or `pass_flags` when `active_seat` transitions away from `S_prev`, including filling intermediate passes if a fast opponent turn was skipped between samples), independent 54-card `remaining_cards` calculation, and `reset()`/`resync_hand()`.

- [ ] **Step 4: Run tests and commit**

Run: `uv run pytest tests/test_state_tracker.py -v`
Expected: PASS.
Commit:
```powershell
git add src/doudizhu_copilot/state/ tests/test_state_tracker.py
git commit -m "feat: add turn-clock-driven GameStateTracker and independent card counter"
```

---

### Task 6: `DouZeroStrategy` & Bidding Heuristic

**Files:**
- Create: `src/doudizhu_copilot/strategy/__init__.py`
- Create: `src/doudizhu_copilot/strategy/bidding.py`
- Create: `src/doudizhu_copilot/strategy/douzero_model.py`
- Create: `src/doudizhu_copilot/strategy/douzero_strategy.py`
- Test: `tests/test_strategy.py`

**Interfaces:**
- Consumes: `GameState`, `MoveRecommendation`, `MoveOption`, `BidAdvice`, `Rank`, `Role`, `Seat` from `models.py`; `StrategyEngine` from `interfaces.py`; `generate_legal_moves` from `rules.py`.
- Produces:
  - `evaluate_bid_heuristic(hand: Sequence[Rank]) -> BidAdvice`
  - `DouZeroStrategy(weights_dir: str | Path = "weights/douzero", top_k: int = 3, device: str = "cpu")` implementing `StrategyEngine` (plus `download_pretrained_weights(weights_dir: Path)` helper to fetch official DouZero WP/ADP checkpoints).

- [ ] **Step 1: Write failing tests for bidding heuristic, DouZero encoder/scoring, and missing-weights handling**

In `tests/test_strategy.py`:
- `test_bidding_heuristic_scores_strong_vs_weak_hand`: rocket + four 2s scores >= 80 and recommends `"叫地主"`; all low disconnected cards (3..9) scores <= 35 and recommends `"不叫"`.
- `test_douzero_encoder_shapes_and_legal_move_scoring`: instantiates `LandlordLstmModel` / `FarmerLstmModel` with random weights saved to `tmp_path` (no internet needed in unit tests), runs `DouZeroStrategy.recommend(state)` for both free-lead (`last_move=None`) and following-move states. Asserts returned `best_move` is in `generate_legal_moves(...)`, `PASS` is never recommended on a free lead, `alternatives` has up to 3 sorted options, and `win_rate` is in `[0.0, 1.0]`.
- `test_douzero_missing_weights_raises_clear_error`: points `DouZeroStrategy` at an empty `tmp_path`, asserts `FileNotFoundError` (or `StrategyError`) with instructions to run the weight download command.

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_strategy.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `bidding.py`, `douzero_model.py`, and `douzero_strategy.py`**

- `douzero_model.py`: implement the exact DouZero LSTM+MLP architecture (`LandlordLstmModel`: `z` shape `(B, 5, 162)`, `x` shape `(B, 373)`; `FarmerLstmModel`: `z` shape `(B, 5, 162)`, `x` shape `(B, 484)`) and feature encoder matching `kwai/DouZero` pretrained WP weights (`landlord.ckpt`, `landlord_down.ckpt`, `landlord_up.ckpt`), plus `download_pretrained_weights()`.
- `douzero_strategy.py`: batch-evaluate all legal actions from `generate_legal_moves(state.my_hand, target)` in a single `torch.no_grad()` forward pass on CPU, convert raw WP values to `[0.0, 1.0]` win rates, and return `MoveRecommendation` with `best_move` and `top_k` `MoveOption`s.

- [ ] **Step 4: Run tests and commit**

Run: `uv run pytest tests/test_strategy.py -v`
Expected: PASS.
Commit:
```powershell
git add src/doudizhu_copilot/strategy/ tests/test_strategy.py
git commit -m "feat: add DouZero CPU strategy engine and bidding strength heuristic"
```

---

### Task 7: `CopilotPipeline`, Calibration Tool & `PySide6OverlayWindow`

**Files:**
- Create: `src/doudizhu_copilot/pipeline.py`
- Create: `src/doudizhu_copilot/tools/__init__.py`
- Create: `src/doudizhu_copilot/tools/calibrate.py`
- Create: `src/doudizhu_copilot/ui/__init__.py`
- Create: `src/doudizhu_copilot/ui/overlay.py`
- Create: `src/doudizhu_copilot/ui/main.py`
- Test: `tests/test_pipeline.py`
- Test: `tests/test_ui_and_calibrate.py`

**Interfaces:**
- Consumes: `CaptureSource`, `CardRecognizer`, `StrategyEngine`, `AssistantObserver` from `interfaces.py`; `GameStateTracker` from `state/tracker.py`; `LayoutConfig` from `recognition/layout.py`.
- Produces:
  - `CopilotPipeline(capture: CaptureSource, recognizer: CardRecognizer, tracker: GameStateTracker, strategy: StrategyEngine, observer: AssistantObserver)` with `step() -> bool`, `start_background()`, `stop()`, `reset_round()`, `resync_hand()`.
  - `save_template_crop(frame_bgr: np.ndarray, rect_px: tuple[int, int, int, int], output_path: Path)` and interactive calibration CLI `doudizhu-calibrate` (accepts `--video <mp4>` or `--scrcpy`, lets user select ROIs, crop `hand`/`played`/`bottom`/`icons` templates, and preview live recognition).
  - `PySide6OverlayWindow` implementing `AssistantObserver` (always-on-top side panel with USB/WiFi/MP4 source selector, Start/Pause, Reset, Debug View toggle, 15-rank card counter grid, opponent role & remaining counts, and Top-3 AI recommendation card).
  - CLI entrypoint `doudizhu-copilot` in `ui/main.py`.

- [ ] **Step 1: Write failing tests for `CopilotPipeline`, calibration helper, and headless PySide6 overlay**

In `tests/test_pipeline.py`:
- `test_pipeline_wires_capture_recognizer_tracker_strategy_and_observer`: wires stub `CaptureSource`, stub `CardRecognizer`, real `GameStateTracker`, stub `StrategyEngine`, and recording `AssistantObserver`; steps through `BIDDING → DOUBLING → PLAYING` (when `active_seat == Seat.SELF`) and asserts observer receives `BidAdvice` during `BIDDING` and `MoveRecommendation` during `PLAYING` on `SELF`'s turn only.

In `tests/test_ui_and_calibrate.py`:
- `test_save_template_crop_writes_expected_png`: crops a synthetic frame region and verifies saved PNG dimensions and pixel values.
- `test_overlay_window_updates_card_counter_and_advice_headless`: runs with `QT_QPA_PLATFORM=offscreen`, constructs `PySide6OverlayWindow`, calls `on_state_update(state, rec, bid_advice)`, and asserts the card-counter labels, opponent count labels, and recommended move text update cleanly without raising.

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_pipeline.py tests/test_ui_and_calibrate.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `pipeline.py`, `tools/calibrate.py`, `ui/overlay.py`, and `ui/main.py`**

- `pipeline.py`: runs `capture.get_frame() → recognizer.recognize() → tracker.update()`; triggers `strategy.evaluate_bid()` when entering `BIDDING` (once per hand) and `strategy.recommend()` when in `PLAYING` and `active_seat == Seat.SELF` (caching by `(play_history_len, my_hand)` so it doesn't recompute redundantly on identical frames).
- `tools/calibrate.py`: OpenCV/PySide6 interactive ROI & template cropper supporting `samples/*.mp4` frame scrubbing (seek by second) or live `scrcpy` snapshots, writing `config/layout.json` and `config/templates/{hand,played,bottom,icons}/`, plus a dry-run preview overlay.
- `ui/overlay.py` & `ui/main.py`: clean, compact, always-on-top PySide6 side panel with thread-safe Qt Signals bridging background `CopilotPipeline` to the GUI thread, plus debug preview window showing ROI boxes and recognized ranks. Wire `doudizhu-copilot` and `doudizhu-calibrate` scripts in `pyproject.toml`.

- [ ] **Step 4: Run full test suite and commit**

Run: `uv run pytest -v`
Expected: All tests across all 7 test files PASS.
Commit:
```powershell
git add src/doudizhu_copilot/pipeline.py src/doudizhu_copilot/tools/ src/doudizhu_copilot/ui/ pyproject.toml tests/test_pipeline.py tests/test_ui_and_calibrate.py
git commit -m "feat: add CopilotPipeline, calibration tool, and PySide6 overlay UI"
```

---

## Self-Review Checklist

- **Spec coverage:** All 5 modules (`CaptureSource` USB/WiFi + MP4, `OpenCVTemplateRecognizer` 3-scale top-left + clock/phase, `GameStateTracker` debounced clock-driven + independent 54-card counter + reset/resync, `DouZeroStrategy` CPU + bidding heuristic, `PySide6OverlayWindow` always-on-top + debug view) plus the Calibration Tool are covered across Tasks 1–7.
- **Type consistency:** `Rank`, `Seat`, `Role`, `GamePhase`, `Frame`, `FrameObservation`, `PlayRecord`, `GameState`, `MoveOption`, `MoveRecommendation`, `BidAdvice` are defined once in Task 1 and consumed consistently in Tasks 2–7.
- **Review Focus:** All 5 high-risk failure modes are listed in Review Focus and pinned to concrete unit tests in Tasks 3–6.
