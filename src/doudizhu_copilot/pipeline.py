from __future__ import annotations

from collections.abc import Sequence
import threading
import time

from doudizhu_copilot.interfaces import (
    AssistantObserver,
    CaptureSource,
    CardRecognizer,
    StrategyEngine,
)
from doudizhu_copilot.models import (
    BidAdvice,
    GamePhase,
    MoveRecommendation,
    Rank,
    Seat,
)
from doudizhu_copilot.state.tracker import GameStateTracker


class CopilotPipeline:
    """Orchestrates Capture -> Recognizer -> GameStateTracker -> Strategy -> Observer."""

    def __init__(
        self,
        capture: CaptureSource,
        recognizer: CardRecognizer,
        tracker: GameStateTracker,
        strategy: StrategyEngine,
        observer: AssistantObserver,
    ) -> None:
        self.capture = capture
        self.recognizer = recognizer
        self.tracker = tracker
        self.strategy = strategy
        self.observer = observer

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_bid_key: tuple[Rank, ...] | None = None
        self._last_rec_key: tuple | None = None
        self._cached_bid: BidAdvice | None = None
        self._cached_rec: MoveRecommendation | None = None

    def reset_round(self) -> None:
        with self._lock:
            self._last_bid_key = None
            self._last_rec_key = None
            self._cached_bid = None
            self._cached_rec = None
            state = self.tracker.reset()
        self.observer.on_state_update(state, None, None)

    def resync_hand(self, hand: Sequence[Rank]) -> None:
        with self._lock:
            self._last_rec_key = None
            state = self.tracker.resync_hand(hand)
            rec = self._cached_rec if state.active_seat == Seat.SELF else None
            bid = self._cached_bid
        self.observer.on_state_update(state, rec, bid)

    def pause(self) -> None:
        self._pause_event.set()

    def resume(self) -> None:
        self._pause_event.clear()

    def step(self) -> bool:
        frame = self.capture.get_frame()
        if frame is None:
            return False

        obs = self.recognizer.recognize(frame)
        with self._lock:
            state = self.tracker.update(obs)

            if state.phase == GamePhase.BIDDING and state.my_hand:
                bid_key = tuple(sorted(state.my_hand.elements(), key=lambda r: r.douzero_id()))
                if bid_key != self._last_bid_key:
                    try:
                        self._cached_bid = self.strategy.evaluate_bid(bid_key)
                        self._last_bid_key = bid_key
                    except Exception as exc:
                        self.observer.on_error(f"Bidding evaluation failed: {exc}")

            if state.phase == GamePhase.PLAYING and state.active_seat == Seat.SELF:
                hand_key = tuple(sorted(state.my_hand.elements(), key=lambda r: r.douzero_id()))
                rec_key = (len(state.play_history), hand_key, state.last_move)
                if rec_key != self._last_rec_key:
                    try:
                        self._cached_rec = self.strategy.recommend(state)
                        self._last_rec_key = rec_key
                    except Exception as exc:
                        self.observer.on_error(f"Strategy recommendation failed: {exc}")
                rec_to_emit = self._cached_rec
            else:
                if state.phase in (GamePhase.IDLE, GamePhase.GAME_OVER):
                    self._cached_rec = None
                    self._last_rec_key = None
                rec_to_emit = None
            bid_to_emit = self._cached_bid

        self.observer.on_state_update(
            state,
            rec_to_emit,
            bid_to_emit,
            frame=frame,
            observation=obs,
        )
        return True

    def start_background(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._pause_event.clear()

        def _loop() -> None:
            try:
                self.capture.start()
                while not self._stop_event.is_set():
                    if self._pause_event.is_set():
                        time.sleep(0.1)
                        continue
                    if not self.step():
                        break
            except Exception as exc:
                self.observer.on_error(str(exc))
            finally:
                self.capture.stop()
                self.observer.on_stopped()

        self._thread = threading.Thread(target=_loop, name="copilot-pipeline", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            if not self._thread.is_alive():
                self._thread = None
        else:
            self.capture.stop()
