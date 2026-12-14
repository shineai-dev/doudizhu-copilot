from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from doudizhu_copilot.models import (
    BidAdvice,
    Frame,
    FrameObservation,
    GameState,
    MoveRecommendation,
    Rank,
)


class CaptureSource(ABC):
    @abstractmethod
    def start(self) -> None:
        """Initialize the capture source."""

    @abstractmethod
    def get_frame(self) -> Frame | None:
        """Return the next normalized BGR frame, or None when unavailable/ended."""

    @abstractmethod
    def stop(self) -> None:
        """Release underlying capture resources."""


class CardRecognizer(ABC):
    @abstractmethod
    def recognize(self, frame: Frame) -> FrameObservation:
        """Extract card detections and UI phase signals from a single frame."""


class StrategyEngine(ABC):
    @abstractmethod
    def recommend(self, state: GameState) -> MoveRecommendation:
        """Recommend the best legal move for SELF given the current GameState."""

    @abstractmethod
    def evaluate_bid(self, hand: Sequence[Rank]) -> BidAdvice:
        """Evaluate hand strength during the bidding phase."""


class AssistantObserver(ABC):
    @abstractmethod
    def on_state_update(
        self,
        state: GameState,
        recommendation: MoveRecommendation | None,
        bid_advice: BidAdvice | None,
        frame: Frame | None = None,
        observation: FrameObservation | None = None,
    ) -> None:
        """Receive live updates from CopilotPipeline."""

    def on_error(self, message: str) -> None:
        """Optional hook for surfacing runtime errors to the UI."""

    def on_stopped(self) -> None:
        """Optional hook called when the background pipeline loop exits."""
