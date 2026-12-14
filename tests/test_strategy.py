from collections import Counter
from pathlib import Path

import pytest
import torch

from doudizhu_copilot.models import (
    FULL_DECK,
    GamePhase,
    GameState,
    PlayRecord,
    Rank,
    Role,
    Seat,
)
from doudizhu_copilot.rules import generate_legal_moves
from doudizhu_copilot.strategy.bidding import evaluate_bid_heuristic
from doudizhu_copilot.strategy.douzero_model import FarmerLstmModel, LandlordLstmModel
from doudizhu_copilot.strategy.douzero_strategy import DouZeroStrategy, StrategyError


def _write_dummy_weights(weights_dir: Path) -> None:
    weights_dir.mkdir(parents=True, exist_ok=True)
    torch.save(LandlordLstmModel().state_dict(), weights_dir / "landlord.ckpt")
    torch.save(FarmerLstmModel().state_dict(), weights_dir / "landlord_down.ckpt")
    torch.save(FarmerLstmModel().state_dict(), weights_dir / "landlord_up.ckpt")


def test_bidding_heuristic_scores_strong_vs_weak_hand():
    strong_hand = [
        Rank.RED_JOKER, Rank.BLACK_JOKER,
        Rank.TWO, Rank.TWO, Rank.TWO, Rank.TWO,
        Rank.A, Rank.A, Rank.A, Rank.K, Rank.K,
        Rank.Q, Rank.J, Rank.TEN, Rank.NINE, Rank.EIGHT, Rank.SEVEN,
    ]
    weak_hand = [
        Rank.THREE, Rank.FOUR, Rank.FOUR, Rank.FIVE, Rank.SIX,
        Rank.SIX, Rank.SEVEN, Rank.EIGHT, Rank.NINE, Rank.NINE,
        Rank.TEN, Rank.J, Rank.J, Rank.Q, Rank.THREE, Rank.FIVE, Rank.SEVEN,
    ]
    strong_advice = evaluate_bid_heuristic(strong_hand)
    weak_advice = evaluate_bid_heuristic(weak_hand)

    assert strong_advice.score >= 80
    assert "叫" in strong_advice.action
    assert weak_advice.score <= 35
    assert "不叫" in weak_advice.action


def test_douzero_encoder_shapes_and_legal_move_scoring(tmp_path: Path):
    _write_dummy_weights(tmp_path)
    strategy = DouZeroStrategy(weights_dir=tmp_path, top_k=3, device="cpu")

    hand = Counter([Rank.THREE, Rank.FOUR, Rank.FIVE, Rank.SIX, Rank.SEVEN, Rank.A, Rank.TWO, Rank.RED_JOKER])
    rem = Counter(FULL_DECK)
    rem.subtract(hand)

    # Free lead as landlord
    state_lead = GameState(
        phase=GamePhase.PLAYING,
        landlord_seat=Seat.SELF,
        my_role=Role.LANDLORD,
        my_hand=hand,
        remaining_cards=rem,
        hand_counts={Seat.SELF: 8, Seat.RIGHT: 10, Seat.LEFT: 10},
        bottom_cards=(Rank.EIGHT, Rank.SEVEN, Rank.SEVEN),
        play_history=(),
        last_move=None,
        active_seat=Seat.SELF,
    )
    rec_lead = strategy.recommend(state_lead)
    legal_lead = set(generate_legal_moves(hand, target=None))
    assert rec_lead.best_move in legal_lead
    assert rec_lead.best_move != ()  # PASS never recommended on free lead
    assert 0.0 <= rec_lead.win_rate <= 1.0
    assert 1 <= len(rec_lead.alternatives) <= 3

    # Following a move as farmer (landlord_down)
    state_follow = GameState(
        phase=GamePhase.PLAYING,
        landlord_seat=Seat.LEFT,
        my_role=Role.LANDLORD_DOWN,
        my_hand=hand,
        remaining_cards=rem,
        hand_counts={Seat.SELF: 8, Seat.RIGHT: 10, Seat.LEFT: 9},
        bottom_cards=(Rank.EIGHT, Rank.SEVEN, Rank.SEVEN),
        play_history=(PlayRecord(seat=Seat.LEFT, cards=(Rank.K,)),),
        last_move=PlayRecord(seat=Seat.LEFT, cards=(Rank.K,)),
        active_seat=Seat.SELF,
    )
    rec_follow = strategy.recommend(state_follow)
    legal_follow = set(generate_legal_moves(hand, target=(Rank.K,)))
    assert rec_follow.best_move in legal_follow
    assert 0.0 <= rec_follow.win_rate <= 1.0


def test_douzero_missing_weights_raises_clear_error(tmp_path: Path):
    strategy = DouZeroStrategy(weights_dir=tmp_path, top_k=3, device="cpu")
    state = GameState(
        phase=GamePhase.PLAYING,
        landlord_seat=Seat.SELF,
        my_role=Role.LANDLORD,
        my_hand=Counter([Rank.THREE, Rank.A]),
        remaining_cards=Counter(FULL_DECK),
        hand_counts={Seat.SELF: 2, Seat.RIGHT: 5, Seat.LEFT: 5},
        active_seat=Seat.SELF,
    )
    with pytest.raises(StrategyError, match="weights"):
        strategy.recommend(state)


def test_douzero_win_rate_is_continuous_and_none_role_raises(tmp_path: Path):
    _write_dummy_weights(tmp_path)
    strategy = DouZeroStrategy(weights_dir=tmp_path, top_k=3, device="cpu")

    # Continuous monotonic win rate across ±1.0 boundary and extreme values
    assert strategy._raw_to_win_rate(1.01) >= strategy._raw_to_win_rate(1.0)
    assert strategy._raw_to_win_rate(-1.01) <= strategy._raw_to_win_rate(-1.0)
    assert 0.0 <= strategy._raw_to_win_rate(-1000.0) <= 1.0

    # None my_role must raise StrategyError instead of silently assuming LANDLORD
    state_no_role = GameState(
        phase=GamePhase.PLAYING,
        my_role=None,
        my_hand=Counter([Rank.THREE, Rank.A]),
        remaining_cards=Counter(FULL_DECK),
    )
    with pytest.raises(StrategyError, match="role"):
        strategy.recommend(state_no_role)

    # Self's own last_move must encode as zeros in last_move_vec (free lead)
    from doudizhu_copilot.strategy.douzero_model import encode_state_batch

    state_self_last = GameState(
        phase=GamePhase.PLAYING,
        landlord_seat=Seat.SELF,
        my_role=Role.LANDLORD,
        my_hand=Counter([Rank.THREE, Rank.A]),
        remaining_cards=Counter(FULL_DECK),
        last_move=PlayRecord(seat=Seat.SELF, cards=(Rank.K,)),
    )
    _, x_batch = encode_state_batch(state_self_last, [(Rank.THREE,)])
    # last_move_vec occupies indices [108:162]
    assert x_batch[0, 108:162].sum() == 0.0
