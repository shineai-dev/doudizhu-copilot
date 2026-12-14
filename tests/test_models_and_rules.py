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


def test_classify_standard_moves():
    from collections import Counter
    from doudizhu_copilot.rules import MoveType, classify_move

    assert classify_move([]).move_type == MoveType.PASS
    assert classify_move([Rank.THREE]).move_type == MoveType.SINGLE
    assert classify_move([Rank.FOUR, Rank.FOUR]).move_type == MoveType.PAIR
    assert classify_move([Rank.FIVE, Rank.FIVE, Rank.FIVE]).move_type == MoveType.TRIPLE
    assert classify_move([Rank.FIVE, Rank.FIVE, Rank.FIVE, Rank.THREE]).move_type == MoveType.TRIPLE_SINGLE
    assert classify_move([Rank.FIVE, Rank.FIVE, Rank.FIVE, Rank.THREE, Rank.THREE]).move_type == MoveType.TRIPLE_PAIR
    assert classify_move([Rank.THREE, Rank.FOUR, Rank.FIVE, Rank.SIX, Rank.SEVEN]).move_type == MoveType.STRAIGHT
    assert classify_move([Rank.Q, Rank.K, Rank.A, Rank.TWO, Rank.THREE]) is None
    assert classify_move([Rank.THREE, Rank.THREE, Rank.FOUR, Rank.FOUR, Rank.FIVE, Rank.FIVE]).move_type == MoveType.DOUBLE_STRAIGHT
    assert classify_move([Rank.THREE] * 3 + [Rank.FOUR] * 3).move_type == MoveType.AIRPLANE
    assert classify_move([Rank.THREE] * 3 + [Rank.FOUR] * 3 + [Rank.SEVEN, Rank.EIGHT]).move_type == MoveType.AIRPLANE_SINGLES
    assert classify_move([Rank.THREE] * 3 + [Rank.FOUR] * 3 + [Rank.SEVEN, Rank.SEVEN, Rank.EIGHT, Rank.EIGHT]).move_type == MoveType.AIRPLANE_PAIRS
    assert classify_move([Rank.SIX] * 4 + [Rank.THREE, Rank.FOUR]).move_type == MoveType.FOUR_TWO_SINGLES
    assert classify_move([Rank.SIX] * 4 + [Rank.THREE, Rank.THREE, Rank.FOUR, Rank.FOUR]).move_type == MoveType.FOUR_TWO_PAIRS
    assert classify_move([Rank.SEVEN] * 4).move_type == MoveType.BOMB
    assert classify_move([Rank.BLACK_JOKER, Rank.RED_JOKER]).move_type == MoveType.ROCKET


def test_can_beat_hierarchy():
    from doudizhu_copilot.rules import can_beat

    assert can_beat([Rank.FIVE], [Rank.FOUR])
    assert not can_beat([Rank.FOUR], [Rank.FIVE])
    assert can_beat([Rank.THREE] * 4, [Rank.RED_JOKER])
    assert can_beat([Rank.FOUR] * 4, [Rank.THREE] * 4)
    assert not can_beat([Rank.THREE] * 4, [Rank.FOUR] * 4)
    assert can_beat([Rank.BLACK_JOKER, Rank.RED_JOKER], [Rank.TWO] * 4)
    assert not can_beat([Rank.TWO] * 4, [Rank.BLACK_JOKER, Rank.RED_JOKER])
    assert not can_beat([Rank.FOUR, Rank.FIVE, Rank.SIX, Rank.SEVEN, Rank.EIGHT, Rank.NINE], [Rank.THREE, Rank.FOUR, Rank.FIVE, Rank.SIX, Rank.SEVEN])


def test_generate_legal_moves_free_lead_never_includes_pass():
    from collections import Counter
    from doudizhu_copilot.rules import generate_legal_moves

    hand = Counter([Rank.THREE, Rank.THREE, Rank.FOUR, Rank.FIVE, Rank.SIX, Rank.SEVEN])
    moves = generate_legal_moves(hand, target=None)
    assert () not in moves
    assert (Rank.THREE,) in moves
    assert (Rank.THREE, Rank.THREE) in moves
    assert (Rank.THREE, Rank.FOUR, Rank.FIVE, Rank.SIX, Rank.SEVEN) in moves


def test_generate_legal_moves_following_target():
    from collections import Counter
    from doudizhu_copilot.rules import generate_legal_moves

    hand = Counter(
        [Rank.THREE, Rank.THREE, Rank.FOUR, Rank.FOUR, Rank.FIVE, Rank.FIVE]
        + [Rank.TWO] * 4
        + [Rank.BLACK_JOKER, Rank.RED_JOKER]
    )
    moves = set(generate_legal_moves(hand, target=[Rank.K]))
    assert () in moves
    assert (Rank.TWO,) in moves
    assert (Rank.BLACK_JOKER,) in moves
    assert (Rank.RED_JOKER,) in moves
    assert (Rank.TWO, Rank.TWO, Rank.TWO, Rank.TWO) in moves
    assert (Rank.BLACK_JOKER, Rank.RED_JOKER) in moves
    assert (Rank.THREE,) not in moves


def test_four_triple_airplane_can_beat_three_triple_with_singles():
    from doudizhu_copilot.rules import can_beat, classify_move, generate_legal_moves
    from collections import Counter

    four_triples = [Rank.THREE] * 3 + [Rank.FOUR] * 3 + [Rank.FIVE] * 3 + [Rank.SIX] * 3
    target = [Rank.THREE] * 3 + [Rank.FOUR] * 3 + [Rank.FIVE] * 3 + [Rank.SEVEN, Rank.EIGHT, Rank.NINE]
    assert can_beat(four_triples, target)
    assert tuple(sorted(four_triples, key=lambda r: r.douzero_id())) in set(
        generate_legal_moves(Counter(four_triples), target=target)
    )
    # Chain-rank kicker (4444 inside 333444+5) should be rejected to match generator
    assert classify_move([Rank.THREE] * 3 + [Rank.FOUR] * 4 + [Rank.FIVE]) is None
