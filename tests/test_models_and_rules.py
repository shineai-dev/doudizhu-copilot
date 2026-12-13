from doudizhu_copilot.models import (
    FULL_DECK,
    BidAdvice,
    DebugBox,
    Frame,
    FrameObservation,
    GamePhase,
    GameState,
    MoveOption,
    MoveRecommendation,
    PlayRecord,
    Rank,
    Role,
    Seat,
)
from doudizhu_copilot.interfaces import (
    AssistantObserver,
    CaptureSource,
    CardRecognizer,
    StrategyEngine,
)


def test_full_deck_has_54_cards_and_valid_douzero_ids():
    assert sum(FULL_DECK.values()) == 54
    assert FULL_DECK[Rank.BLACK_JOKER] == 1
    assert FULL_DECK[Rank.RED_JOKER] == 1
    assert FULL_DECK[Rank.THREE] == 4
    assert Rank.THREE.douzero_id() == 3
    assert Rank.TWO.douzero_id() == 17
    assert Rank.BLACK_JOKER.douzero_id() == 20
    assert Rank.RED_JOKER.douzero_id() == 30
    assert Rank.from_str("10") == Rank.TEN
    assert Rank.from_str("B") == Rank.BLACK_JOKER
    assert Rank.from_str("R") == Rank.RED_JOKER


def test_seat_turn_order():
    assert Seat.SELF.next_counterclockwise() == Seat.RIGHT
    assert Seat.RIGHT.next_counterclockwise() == Seat.LEFT
    assert Seat.LEFT.next_counterclockwise() == Seat.SELF


def test_interfaces_are_abstract_base_classes():
    for cls in (CaptureSource, CardRecognizer, StrategyEngine, AssistantObserver):
        assert hasattr(cls, "__abstractmethods__")
        assert len(cls.__abstractmethods__) > 0
