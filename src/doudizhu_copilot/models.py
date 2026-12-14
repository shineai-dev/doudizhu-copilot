from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class Rank(Enum):
    THREE = "3"
    FOUR = "4"
    FIVE = "5"
    SIX = "6"
    SEVEN = "7"
    EIGHT = "8"
    NINE = "9"
    TEN = "10"
    J = "J"
    Q = "Q"
    K = "K"
    A = "A"
    TWO = "2"
    BLACK_JOKER = "B"
    RED_JOKER = "R"

    def douzero_id(self) -> int:
        return _RANK_TO_DOUZERO_ID[self]

    @classmethod
    def from_str(cls, raw: str) -> Rank:
        key = raw.strip().upper()
        if key in _STR_TO_RANK:
            return _STR_TO_RANK[key]
        raise ValueError(f"Unknown card rank: {raw!r}")

    @classmethod
    def from_douzero_id(cls, card_id: int) -> Rank:
        if card_id in _DOUZERO_ID_TO_RANK:
            return _DOUZERO_ID_TO_RANK[card_id]
        raise ValueError(f"Unknown DouZero card id: {card_id!r}")


_RANK_TO_DOUZERO_ID: dict[Rank, int] = {
    Rank.THREE: 3,
    Rank.FOUR: 4,
    Rank.FIVE: 5,
    Rank.SIX: 6,
    Rank.SEVEN: 7,
    Rank.EIGHT: 8,
    Rank.NINE: 9,
    Rank.TEN: 10,
    Rank.J: 11,
    Rank.Q: 12,
    Rank.K: 13,
    Rank.A: 14,
    Rank.TWO: 17,
    Rank.BLACK_JOKER: 20,
    Rank.RED_JOKER: 30,
}
_DOUZERO_ID_TO_RANK: dict[int, Rank] = {v: k for k, v in _RANK_TO_DOUZERO_ID.items()}
_STR_TO_RANK: dict[str, Rank] = {
    **{r.value: r for r in Rank},
    "T": Rank.TEN,
    "X": Rank.BLACK_JOKER,
    "D": Rank.RED_JOKER,
    "SJ": Rank.BLACK_JOKER,
    "BJ": Rank.RED_JOKER,
}

RANK_ORDER: tuple[Rank, ...] = tuple(Rank)
RANK_DESC_ORDER: tuple[Rank, ...] = tuple(reversed(RANK_ORDER))

FULL_DECK: Counter[Rank] = Counter(
    {
        rank: (1 if rank in (Rank.BLACK_JOKER, Rank.RED_JOKER) else 4)
        for rank in RANK_ORDER
    }
)


class Seat(Enum):
    SELF = "self"
    RIGHT = "right"
    LEFT = "left"

    def next_counterclockwise(self) -> Seat:
        order = {
            Seat.SELF: Seat.RIGHT,
            Seat.RIGHT: Seat.LEFT,
            Seat.LEFT: Seat.SELF,
        }
        return order[self]


class Role(Enum):
    LANDLORD = "landlord"
    LANDLORD_DOWN = "landlord_down"
    LANDLORD_UP = "landlord_up"


class GamePhase(Enum):
    IDLE = "idle"
    BIDDING = "bidding"
    DOUBLING = "doubling"
    PLAYING = "playing"
    GAME_OVER = "game_over"


@dataclass(frozen=True)
class Frame:
    image: np.ndarray
    timestamp: float
    source_size: tuple[int, int]


@dataclass(frozen=True)
class DebugBox:
    label: str
    rect_px: tuple[int, int, int, int]
    score: float = 1.0
    color_bgr: tuple[int, int, int] = (0, 255, 0)


@dataclass(frozen=True)
class FrameObservation:
    my_hand: tuple[Rank, ...] = ()
    bottom_cards: tuple[Rank, ...] = ()
    played_cards: dict[Seat, tuple[Rank, ...]] = field(
        default_factory=lambda: {Seat.SELF: (), Seat.RIGHT: (), Seat.LEFT: ()}
    )
    pass_flags: dict[Seat, bool] = field(
        default_factory=lambda: {Seat.SELF: False, Seat.RIGHT: False, Seat.LEFT: False}
    )
    active_seat: Seat | None = None
    landlord_seat: Seat | None = None
    ui_phase_hint: GamePhase = GamePhase.IDLE
    debug_boxes: tuple[DebugBox, ...] = ()


@dataclass(frozen=True)
class PlayRecord:
    seat: Seat
    cards: tuple[Rank, ...] = ()

    @property
    def is_pass(self) -> bool:
        return len(self.cards) == 0


@dataclass(frozen=True)
class GameState:
    phase: GamePhase = GamePhase.IDLE
    landlord_seat: Seat | None = None
    my_role: Role | None = None
    my_hand: Counter[Rank] = field(default_factory=Counter)
    remaining_cards: Counter[Rank] = field(default_factory=lambda: Counter(FULL_DECK))
    hand_counts: dict[Seat, int] = field(
        default_factory=lambda: {Seat.SELF: 0, Seat.RIGHT: 0, Seat.LEFT: 0}
    )
    bottom_cards: tuple[Rank, ...] = ()
    play_history: tuple[PlayRecord, ...] = ()
    last_move: PlayRecord | None = None
    active_seat: Seat | None = None


@dataclass(frozen=True)
class MoveOption:
    cards: tuple[Rank, ...]
    win_rate: float
    raw_score: float


@dataclass(frozen=True)
class MoveRecommendation:
    best_move: tuple[Rank, ...]
    win_rate: float
    alternatives: tuple[MoveOption, ...] = ()
    engine_name: str = "douzero"


@dataclass(frozen=True)
class BidAdvice:
    score: int
    action: str
    reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
