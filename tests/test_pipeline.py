from collections import Counter

import numpy as np

from doudizhu_copilot.interfaces import (
    AssistantObserver,
    CaptureSource,
    CardRecognizer,
    StrategyEngine,
)
from doudizhu_copilot.models import (
    BidAdvice,
    Frame,
    FrameObservation,
    GamePhase,
    GameState,
    MoveOption,
    MoveRecommendation,
    Rank,
    Seat,
)
from doudizhu_copilot.pipeline import CopilotPipeline
from doudizhu_copilot.state.tracker import GameStateTracker


class _StubCapture(CaptureSource):
    def __init__(self, count: int) -> None:
        self.count = count
        self.idx = 0

    def start(self) -> None:
        pass

    def get_frame(self) -> Frame | None:
        if self.idx >= self.count:
            return None
        self.idx += 1
        return Frame(image=np.zeros((720, 1280, 3), dtype=np.uint8), timestamp=float(self.idx), source_size=(1280, 720))

    def stop(self) -> None:
        pass


class _StubRecognizer(CardRecognizer):
    def __init__(self, observations: list[FrameObservation]) -> None:
        self._obs = observations
        self._idx = 0

    def recognize(self, frame: Frame) -> FrameObservation:
        obs = self._obs[min(self._idx, len(self._obs) - 1)]
        self._idx += 1
        return obs


class _StubStrategy(StrategyEngine):
    def __init__(self) -> None:
        self.recommend_calls = 0
        self.bid_calls = 0

    def recommend(self, state: GameState) -> MoveRecommendation:
        self.recommend_calls += 1
        return MoveRecommendation(
            best_move=(Rank.FOUR,),
            win_rate=0.68,
            alternatives=(MoveOption((Rank.FOUR,), 0.68, 0.36),),
        )

    def evaluate_bid(self, hand) -> BidAdvice:
        self.bid_calls += 1
        return BidAdvice(score=75, action="叫地主 / 抢地主", reason="王炸")


class _RecordingObserver(AssistantObserver):
    def __init__(self) -> None:
        self.updates: list[tuple[GameState, MoveRecommendation | None, BidAdvice | None]] = []
        self.errors: list[str] = []

    def on_state_update(self, state, recommendation, bid_advice, frame=None, observation=None) -> None:
        self.updates.append((state, recommendation, bid_advice))

    def on_error(self, message: str) -> None:
        self.errors.append(message)


def test_pipeline_wires_capture_recognizer_tracker_strategy_and_observer():
    hand17 = (Rank.A,) * 4 + (Rank.K,) * 4 + (Rank.Q,) * 4 + (Rank.J,) * 4 + (Rank.FOUR,)
    hand20 = hand17 + (Rank.EIGHT, Rank.SEVEN, Rank.SEVEN)

    obs_list = [
        # 2 frames BIDDING (debounce=2)
        FrameObservation(my_hand=hand17, ui_phase_hint=GamePhase.BIDDING),
        FrameObservation(my_hand=hand17, ui_phase_hint=GamePhase.BIDDING),
        # 2 frames PLAYING on RIGHT's turn (should NOT call recommend)
        FrameObservation(
            my_hand=hand20,
            bottom_cards=(Rank.EIGHT, Rank.SEVEN, Rank.SEVEN),
            landlord_seat=Seat.SELF,
            active_seat=Seat.RIGHT,
            ui_phase_hint=GamePhase.PLAYING,
        ),
        FrameObservation(
            my_hand=hand20,
            bottom_cards=(Rank.EIGHT, Rank.SEVEN, Rank.SEVEN),
            landlord_seat=Seat.SELF,
            active_seat=Seat.RIGHT,
            ui_phase_hint=GamePhase.PLAYING,
        ),
        # 2 frames PLAYING on SELF's turn (should call recommend ONCE, cached on 3rd identical frame)
        FrameObservation(
            my_hand=hand20,
            bottom_cards=(Rank.EIGHT, Rank.SEVEN, Rank.SEVEN),
            landlord_seat=Seat.SELF,
            active_seat=Seat.SELF,
            ui_phase_hint=GamePhase.PLAYING,
        ),
        FrameObservation(
            my_hand=hand20,
            bottom_cards=(Rank.EIGHT, Rank.SEVEN, Rank.SEVEN),
            landlord_seat=Seat.SELF,
            active_seat=Seat.SELF,
            ui_phase_hint=GamePhase.PLAYING,
        ),
        FrameObservation(
            my_hand=hand20,
            bottom_cards=(Rank.EIGHT, Rank.SEVEN, Rank.SEVEN),
            landlord_seat=Seat.SELF,
            active_seat=Seat.SELF,
            ui_phase_hint=GamePhase.PLAYING,
        ),
    ]

    strategy = _StubStrategy()
    observer = _RecordingObserver()
    pipeline = CopilotPipeline(
        capture=_StubCapture(len(obs_list)),
        recognizer=_StubRecognizer(obs_list),
        tracker=GameStateTracker(debounce_frames=2),
        strategy=strategy,
        observer=observer,
    )

    while pipeline.step():
        pass

    assert strategy.bid_calls == 1
    assert strategy.recommend_calls == 1  # cached across duplicate SELF frames
    assert any(bid is not None for _, _, bid in observer.updates)
    assert any(rec is not None and rec.best_move == (Rank.FOUR,) for _, rec, _ in observer.updates)
    assert observer.errors == []
