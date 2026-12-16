from collections import Counter

from doudizhu_copilot.models import (
    FULL_DECK,
    FrameObservation,
    GamePhase,
    Rank,
    Role,
    Seat,
)
from doudizhu_copilot.state.tracker import GameStateTracker


def _hand_17() -> tuple[Rank, ...]:
    return (
        Rank.RED_JOKER, Rank.BLACK_JOKER,
        Rank.A, Rank.A, Rank.Q, Rank.Q,
        Rank.J, Rank.J, Rank.J, Rank.J,
        Rank.SIX, Rank.SIX, Rank.FIVE, Rank.FIVE,
        Rank.FOUR, Rank.THREE, Rank.THREE,
    )


def _hand_20() -> tuple[Rank, ...]:
    return _hand_17() + (Rank.EIGHT, Rank.SEVEN, Rank.SEVEN)


def _feed(tracker: GameStateTracker, obs: FrameObservation, times: int = 2):
    state = tracker.state
    for _ in range(times):
        state = tracker.update(obs)
    return state


def test_phase_flow_idle_bidding_doubling_playing():
    tracker = GameStateTracker(debounce_frames=2)
    assert tracker.state.phase == GamePhase.IDLE
    assert sum(tracker.state.remaining_cards.values()) == 54

    s = _feed(tracker, FrameObservation(my_hand=_hand_17(), ui_phase_hint=GamePhase.BIDDING))
    assert s.phase == GamePhase.BIDDING
    assert sum(s.my_hand.values()) == 17

    bottom = (Rank.EIGHT, Rank.SEVEN, Rank.SEVEN)
    s = _feed(
        tracker,
        FrameObservation(
            my_hand=_hand_20(),
            bottom_cards=bottom,
            landlord_seat=Seat.SELF,
            ui_phase_hint=GamePhase.DOUBLING,
        ),
    )
    assert s.phase == GamePhase.DOUBLING
    assert s.my_role == Role.LANDLORD
    assert s.bottom_cards == bottom

    s = _feed(
        tracker,
        FrameObservation(
            my_hand=_hand_20(),
            bottom_cards=bottom,
            landlord_seat=Seat.SELF,
            active_seat=Seat.SELF,
            ui_phase_hint=GamePhase.PLAYING,
        ),
    )
    assert s.phase == GamePhase.PLAYING
    assert s.my_role == Role.LANDLORD
    assert s.hand_counts == {Seat.SELF: 20, Seat.RIGHT: 17, Seat.LEFT: 17}
    assert sum(s.remaining_cards.values()) == 34


def test_single_frame_flicker_does_not_corrupt_state():
    tracker = GameStateTracker(debounce_frames=3)
    bottom = (Rank.EIGHT, Rank.SEVEN, Rank.SEVEN)
    base_obs = FrameObservation(
        my_hand=_hand_20(),
        bottom_cards=bottom,
        landlord_seat=Seat.SELF,
        active_seat=Seat.SELF,
        ui_phase_hint=GamePhase.PLAYING,
    )
    s0 = _feed(tracker, base_obs, times=3)
    assert s0.phase == GamePhase.PLAYING

    glitch = FrameObservation(
        my_hand=(Rank.THREE,),
        played_cards={Seat.SELF: (Rank.A, Rank.A), Seat.RIGHT: (), Seat.LEFT: ()},
        active_seat=Seat.RIGHT,
        landlord_seat=Seat.SELF,
        ui_phase_hint=GamePhase.PLAYING,
    )
    tracker.update(glitch)
    s_after_glitch = tracker.update(glitch)
    assert len(s_after_glitch.play_history) == 0
    assert s_after_glitch.active_seat == Seat.SELF
    assert sum(s_after_glitch.remaining_cards.values()) == 34


def test_self_turn_snapshot_commits_once_without_ping_pong():
    tracker = GameStateTracker(debounce_frames=2)
    hand = list(_hand_20())
    bottom = (Rank.EIGHT, Rank.SEVEN, Rank.SEVEN)

    # Turn 0: SELF leads first as landlord
    s0 = _feed(
        tracker,
        FrameObservation(
            my_hand=tuple(hand),
            bottom_cards=bottom,
            landlord_seat=Seat.SELF,
            active_seat=Seat.SELF,
            ui_phase_hint=GamePhase.PLAYING,
        ),
    )
    assert len(s0.play_history) == 0

    # SELF plays [4], turn leaves SELF (active_seat becomes None / RIGHT)
    hand.remove(Rank.FOUR)
    _feed(
        tracker,
        FrameObservation(
            my_hand=tuple(hand),
            bottom_cards=bottom,
            played_cards={Seat.SELF: (Rank.FOUR,), Seat.RIGHT: (), Seat.LEFT: ()},
            landlord_seat=Seat.SELF,
            active_seat=Seat.RIGHT,
            ui_phase_hint=GamePhase.PLAYING,
        ),
    )

    # Turn returns to SELF with RIGHT=[9] and LEFT=[Q] both visible on table!
    turn2_obs = FrameObservation(
        my_hand=tuple(hand),
        bottom_cards=bottom,
        played_cards={Seat.SELF: (), Seat.RIGHT: (Rank.NINE,), Seat.LEFT: (Rank.Q,)},
        pass_flags={Seat.SELF: False, Seat.RIGHT: False, Seat.LEFT: False},
        landlord_seat=Seat.SELF,
        active_seat=Seat.SELF,
        ui_phase_hint=GamePhase.PLAYING,
    )
    # Feed 10 consecutive frames during SELF's turn -> must commit ONCE, NEVER ping-pong!
    s2 = _feed(tracker, turn2_obs, times=10)
    assert len(s2.play_history) == 3
    assert s2.play_history[0].seat == Seat.SELF and s2.play_history[0].cards == (Rank.FOUR,)
    assert s2.play_history[1].seat == Seat.RIGHT and s2.play_history[1].cards == (Rank.NINE,)
    assert s2.play_history[2].seat == Seat.LEFT and s2.play_history[2].cards == (Rank.Q,)
    assert s2.last_move is not None and s2.last_move.seat == Seat.LEFT and s2.last_move.cards == (Rank.Q,)
    assert s2.hand_counts == {Seat.SELF: 19, Seat.RIGHT: 16, Seat.LEFT: 16}

    # SELF plays [A], both opponents pass -> turn leaves SELF then returns with both pass flags
    hand.remove(Rank.A)
    _feed(
        tracker,
        FrameObservation(
            my_hand=tuple(hand),
            bottom_cards=bottom,
            landlord_seat=Seat.SELF,
            active_seat=None,
            ui_phase_hint=GamePhase.PLAYING,
        ),
    )
    s3 = _feed(
        tracker,
        FrameObservation(
            my_hand=tuple(hand),
            bottom_cards=bottom,
            played_cards={Seat.SELF: (), Seat.RIGHT: (), Seat.LEFT: ()},
            pass_flags={Seat.SELF: False, Seat.RIGHT: True, Seat.LEFT: True},
            landlord_seat=Seat.SELF,
            active_seat=Seat.SELF,
            ui_phase_hint=GamePhase.PLAYING,
        ),
        times=5,
    )
    assert len(s3.play_history) == 6
    assert s3.play_history[3].cards == (Rank.A,)
    assert s3.play_history[4].is_pass and s3.play_history[5].is_pass
    assert s3.last_move is None  # free lead!


def test_opponent_landlord_opening_snapshot_and_game_over_recovery():
    tracker = GameStateTracker(debounce_frames=2)
    bottom = (Rank.EIGHT, Rank.SEVEN, Rank.SEVEN)
    _feed(
        tracker,
        FrameObservation(
            my_hand=_hand_17(),
            bottom_cards=bottom,
            landlord_seat=Seat.LEFT,
            ui_phase_hint=GamePhase.DOUBLING,
        ),
    )
    # LEFT is landlord, plays [3], and turn arrives at SELF
    s = _feed(
        tracker,
        FrameObservation(
            my_hand=_hand_17(),
            bottom_cards=bottom,
            played_cards={Seat.SELF: (), Seat.RIGHT: (), Seat.LEFT: (Rank.THREE,)},
            landlord_seat=Seat.LEFT,
            active_seat=Seat.SELF,
            ui_phase_hint=GamePhase.PLAYING,
        ),
    )
    assert s.phase == GamePhase.PLAYING
    assert len(s.play_history) == 1
    assert s.play_history[0].seat == Seat.LEFT and s.play_history[0].cards == (Rank.THREE,)
    assert s.hand_counts == {Seat.SELF: 17, Seat.RIGHT: 17, Seat.LEFT: 19}

    # SELF wins with last card [2]
    tracker.resync_hand([Rank.TWO])
    s_over = _feed(
        tracker,
        FrameObservation(
            my_hand=(),
            bottom_cards=bottom,
            played_cards={Seat.SELF: (Rank.TWO,), Seat.RIGHT: (), Seat.LEFT: (Rank.THREE,)},
            landlord_seat=Seat.LEFT,
            active_seat=None,
            ui_phase_hint=GamePhase.PLAYING,
        ),
    )
    assert s_over.phase == GamePhase.GAME_OVER
    assert s_over.hand_counts[Seat.SELF] == 0

    # New round starts cleanly
    s_new = _feed(tracker, FrameObservation(my_hand=_hand_17(), ui_phase_hint=GamePhase.BIDDING))
    assert s_new.phase == GamePhase.BIDDING
    assert len(s_new.play_history) == 0


def test_tracker_recovers_stale_hand_and_corrects_wrong_landlord_seat():
    tracker = GameStateTracker(debounce_frames=2)
    partial_hand = (Rank.A, Rank.K, Rank.Q, Rank.J, Rank.TEN, Rank.NINE, Rank.EIGHT, Rank.SEVEN, Rank.SIX, Rank.FIVE)
    s0 = _feed(
        tracker,
        FrameObservation(
            my_hand=partial_hand,
            landlord_seat=None,
            active_seat=Seat.RIGHT,
            ui_phase_hint=GamePhase.PLAYING,
        ),
    )
    assert s0.landlord_seat == Seat.RIGHT
    assert s0.remaining_cards[Rank.A] == 3

    full_hand = (Rank.A, Rank.A, Rank.A) + _hand_17()[4:] + (Rank.EIGHT, Rank.SEVEN, Rank.SEVEN)
    s1 = _feed(
        tracker,
        FrameObservation(
            my_hand=full_hand,
            landlord_seat=Seat.SELF,
            active_seat=Seat.SELF,
            ui_phase_hint=GamePhase.PLAYING,
        ),
    )
    assert s1.my_hand[Rank.A] == 3
    assert s1.remaining_cards[Rank.A] == 1
    assert s1.landlord_seat == Seat.SELF
    assert s1.my_role == Role.LANDLORD
    assert s1.hand_counts[Seat.RIGHT] == 17
    assert s1.hand_counts[Seat.LEFT] == 17


def test_manual_reset_and_resync_hand():
    tracker = GameStateTracker(debounce_frames=2)
    _feed(
        tracker,
        FrameObservation(
            my_hand=_hand_20(),
            bottom_cards=(Rank.EIGHT, Rank.SEVEN, Rank.SEVEN),
            landlord_seat=Seat.SELF,
            active_seat=Seat.SELF,
            ui_phase_hint=GamePhase.PLAYING,
        ),
    )
    s_resync = tracker.resync_hand([Rank.RED_JOKER, Rank.TWO])
    assert s_resync.my_hand == Counter([Rank.RED_JOKER, Rank.TWO])
    assert s_resync.remaining_cards[Rank.RED_JOKER] == 0
    assert s_resync.remaining_cards[Rank.TWO] == 3

    s_reset = tracker.reset()
    assert s_reset.phase == GamePhase.IDLE
    assert s_reset.remaining_cards == Counter(FULL_DECK)
    assert len(s_reset.play_history) == 0


def test_turn0_left_landlord_inferred_from_table_cards_even_without_badge():
    tracker = GameStateTracker(debounce_frames=2)
    # SELF has 17 cards, LEFT played [6, 6], landlord badge missed (None), turn already on SELF
    s = _feed(
        tracker,
        FrameObservation(
            my_hand=_hand_17(),
            bottom_cards=(Rank.EIGHT, Rank.SEVEN, Rank.SEVEN),
            played_cards={Seat.SELF: (), Seat.RIGHT: (), Seat.LEFT: (Rank.SIX, Rank.SIX)},
            landlord_seat=None,
            active_seat=Seat.SELF,
            ui_phase_hint=GamePhase.PLAYING,
        ),
    )
    assert s.landlord_seat == Seat.LEFT
    assert s.my_role == Role.LANDLORD_DOWN
    assert len(s.play_history) == 1
    assert s.play_history[0].seat == Seat.LEFT
    assert s.play_history[0].cards == (Rank.SIX, Rank.SIX)
    assert s.last_move is not None and s.last_move.cards == (Rank.SIX, Rank.SIX)


def test_fast_double_pass_commits_self_play_even_without_leaving_self_turn():
    tracker = GameStateTracker(debounce_frames=2)
    hand = list(_hand_20())
    _feed(
        tracker,
        FrameObservation(
            my_hand=tuple(hand),
            bottom_cards=(Rank.EIGHT, Rank.SEVEN, Rank.SEVEN),
            landlord_seat=Seat.SELF,
            active_seat=Seat.SELF,
            ui_phase_hint=GamePhase.PLAYING,
        ),
    )
    # SELF plays [5, 5, 6, 6, 7, 7], both opponents auto-pass so fast active_seat stays SELF
    for r in (Rank.FIVE, Rank.FIVE, Rank.SIX, Rank.SIX, Rank.SEVEN, Rank.SEVEN):
        hand.remove(r)
    s = _feed(
        tracker,
        FrameObservation(
            my_hand=tuple(hand),
            bottom_cards=(Rank.EIGHT, Rank.SEVEN, Rank.SEVEN),
            pass_flags={Seat.SELF: False, Seat.RIGHT: True, Seat.LEFT: True},
            landlord_seat=Seat.SELF,
            active_seat=Seat.SELF,
            ui_phase_hint=GamePhase.PLAYING,
        ),
    )
    assert len(s.play_history) == 3
    assert s.play_history[0].seat == Seat.SELF
    assert s.play_history[0].cards == (Rank.FIVE, Rank.FIVE, Rank.SIX, Rank.SIX, Rank.SEVEN, Rank.SEVEN)
    assert s.play_history[1].is_pass and s.play_history[2].is_pass
    assert s.last_move is None
    assert sum(s.my_hand.values()) == 14


def test_playing_to_doubling_resets_for_new_round_when_bidding_missed():
    tracker = GameStateTracker(debounce_frames=2)
    # Round 1 in PLAYING
    _feed(
        tracker,
        FrameObservation(
            my_hand=_hand_20(),
            bottom_cards=(Rank.EIGHT, Rank.SEVEN, Rank.SEVEN),
            landlord_seat=Seat.SELF,
            active_seat=Seat.SELF,
            ui_phase_hint=GamePhase.PLAYING,
        ),
    )
    # Round 2 enters DOUBLING directly (e.g. '抢地主' button skipped BIDDING)
    s_dbl = _feed(
        tracker,
        FrameObservation(
            my_hand=_hand_17(),
            bottom_cards=(Rank.TWO, Rank.THREE, Rank.THREE),
            landlord_seat=Seat.RIGHT,
            ui_phase_hint=GamePhase.DOUBLING,
        ),
    )
    assert s_dbl.phase == GamePhase.DOUBLING
    assert s_dbl.landlord_seat == Seat.RIGHT
    assert len(s_dbl.play_history) == 0

    # Round 2 PLAYING: RIGHT played 6662, LEFT played AAA6, now SELF's first turn
    s_play = _feed(
        tracker,
        FrameObservation(
            my_hand=_hand_17(),
            bottom_cards=(Rank.TWO, Rank.THREE, Rank.THREE),
            played_cards={
                Seat.SELF: (),
                Seat.RIGHT: (Rank.SIX, Rank.SIX, Rank.SIX, Rank.TWO),
                Seat.LEFT: (Rank.A, Rank.A, Rank.A, Rank.SIX),
            },
            landlord_seat=Seat.RIGHT,
            active_seat=Seat.SELF,
            ui_phase_hint=GamePhase.PLAYING,
        ),
    )
    assert s_play.phase == GamePhase.PLAYING
    assert s_play.my_role == Role.LANDLORD_UP
    assert len(s_play.play_history) == 2
    assert s_play.last_move is not None and s_play.last_move.seat == Seat.LEFT


def test_self_pass_followed_by_opponent_bomb_animation_commits_new_turn():
    tracker = GameStateTracker(debounce_frames=2)
    hand6 = (Rank.TWO, Rank.A, Rank.A, Rank.A, Rank.A, Rank.EIGHT)

    # Turn 1 (k60_bugB): LEFT(landlord) played [2], RIGHT passed, active_seat=SELF
    s1 = _feed(
        tracker,
        FrameObservation(
            my_hand=hand6,
            played_cards={Seat.SELF: (), Seat.RIGHT: (), Seat.LEFT: (Rank.TWO,)},
            pass_flags={Seat.SELF: False, Seat.RIGHT: True, Seat.LEFT: False},
            landlord_seat=Seat.LEFT,
            active_seat=Seat.SELF,
            ui_phase_hint=GamePhase.PLAYING,
        ),
    )
    assert len(s1.play_history) == 1
    assert s1.last_move is not None and s1.last_move.cards == (Rank.TWO,)

    # SELF clicks PASS; during bomb explosion every frame differs slightly (breaks full signature debounce!)
    tracker.update(
        FrameObservation(
            my_hand=hand6,
            played_cards={Seat.SELF: (), Seat.RIGHT: (Rank.TEN,), Seat.LEFT: (Rank.TWO,)},
            landlord_seat=Seat.LEFT,
            active_seat=Seat.RIGHT,
            ui_phase_hint=GamePhase.PLAYING,
        )
    )
    tracker.update(
        FrameObservation(
            my_hand=hand6,
            played_cards={Seat.SELF: (), Seat.RIGHT: (Rank.TEN, Rank.TEN), Seat.LEFT: ()},
            landlord_seat=Seat.LEFT,
            active_seat=Seat.LEFT,
            ui_phase_hint=GamePhase.PLAYING,
        )
    )

    # Turn 2 (k60_bugA): RIGHT played [10,10,10,10], LEFT passed, active_seat=SELF, hand still 6 cards!
    s2 = _feed(
        tracker,
        FrameObservation(
            my_hand=hand6,
            played_cards={Seat.SELF: (), Seat.RIGHT: (Rank.TEN, Rank.TEN, Rank.TEN, Rank.TEN), Seat.LEFT: ()},
            pass_flags={Seat.SELF: False, Seat.RIGHT: False, Seat.LEFT: True},
            landlord_seat=Seat.LEFT,
            active_seat=Seat.SELF,
            ui_phase_hint=GamePhase.PLAYING,
        ),
    )
    assert len(s2.play_history) == 4
    assert s2.play_history[1].seat == Seat.SELF and s2.play_history[1].is_pass
    assert s2.play_history[2].seat == Seat.RIGHT and s2.play_history[2].cards == (Rank.TEN,) * 4
    assert s2.play_history[3].seat == Seat.LEFT and s2.play_history[3].is_pass
    assert s2.last_move is not None and s2.last_move.seat == Seat.RIGHT and s2.last_move.cards == (Rank.TEN,) * 4


def test_opponent_rocket_auto_pass_is_committed_immediately():
    tracker = GameStateTracker(debounce_frames=2)
    # SELF is peasant (17 cards), LEFT is landlord (20 cards)
    hand17 = _hand_17()[2:] + (Rank.NINE, Rank.TEN)  # 17 cards without Jokers
    _feed(
        tracker,
        FrameObservation(
            my_hand=hand17,
            bottom_cards=(Rank.EIGHT, Rank.SEVEN, Rank.SEVEN),
            landlord_seat=Seat.LEFT,
            active_seat=Seat.LEFT,
            ui_phase_hint=GamePhase.PLAYING,
        ),
    )

    # LEFT plays ROCKET [B, R]; rocket animation flickers my_hand slightly across 2 frames,
    # and game auto-passes SELF & RIGHT without active_seat ever becoming SELF.
    tracker.update(
        FrameObservation(
            my_hand=hand17[:-1],  # rocket nozzle temporarily occludes 1 hand card
            played_cards={Seat.SELF: (), Seat.RIGHT: (), Seat.LEFT: (Rank.BLACK_JOKER, Rank.RED_JOKER)},
            landlord_seat=Seat.LEFT,
            active_seat=None,
            ui_phase_hint=GamePhase.PLAYING,
        )
    )
    s_rocket = tracker.update(
        FrameObservation(
            my_hand=hand17,
            played_cards={Seat.SELF: (), Seat.RIGHT: (), Seat.LEFT: (Rank.BLACK_JOKER, Rank.RED_JOKER)},
            landlord_seat=Seat.LEFT,
            active_seat=Seat.LEFT,
            ui_phase_hint=GamePhase.PLAYING,
        )
    )
    assert s_rocket.remaining_cards[Rank.BLACK_JOKER] == 0
    assert s_rocket.remaining_cards[Rank.RED_JOKER] == 0
    assert s_rocket.hand_counts[Seat.LEFT] == 18
    assert len(s_rocket.play_history) == 3
    assert s_rocket.play_history[0].seat == Seat.LEFT
    assert s_rocket.play_history[0].cards == (Rank.BLACK_JOKER, Rank.RED_JOKER)
    assert s_rocket.play_history[1].is_pass and s_rocket.play_history[2].is_pass

    # LEFT immediately leads [3, 3] and turn arrives at SELF for the first time
    s_self = _feed(
        tracker,
        FrameObservation(
            my_hand=hand17,
            played_cards={Seat.SELF: (), Seat.RIGHT: (), Seat.LEFT: (Rank.THREE, Rank.THREE)},
            landlord_seat=Seat.LEFT,
            active_seat=Seat.SELF,
            ui_phase_hint=GamePhase.PLAYING,
        ),
    )
    assert len(s_self.play_history) == 4
    assert s_self.play_history[3].seat == Seat.LEFT
    assert s_self.play_history[3].cards == (Rank.THREE, Rank.THREE)
    assert s_self.hand_counts[Seat.LEFT] == 16
    assert s_self.last_move is not None and s_self.last_move.cards == (Rank.THREE, Rank.THREE)


def test_opponent_unbeatable_bomb_and_high_pair_auto_pass_committed_immediately():
    tracker = GameStateTracker(debounce_frames=2)
    # SELF has weak 17 cards (cannot beat 2-2 or A-A-A-A)
    weak_hand = (
        Rank.K, Rank.Q, Rank.Q, Rank.J, Rank.J, Rank.TEN, Rank.TEN,
        Rank.NINE, Rank.EIGHT, Rank.SEVEN, Rank.SIX, Rank.SIX,
        Rank.FIVE, Rank.FIVE, Rank.FOUR, Rank.THREE, Rank.THREE,
    )
    _feed(
        tracker,
        FrameObservation(
            my_hand=weak_hand,
            bottom_cards=(Rank.A, Rank.TWO, Rank.TWO),
            landlord_seat=Seat.LEFT,
            active_seat=Seat.LEFT,
            ui_phase_hint=GamePhase.PLAYING,
        ),
    )

    # 1. LEFT plays A-A-A-A (Bomb); SELF & RIGHT auto-pass without SELF ever getting btn_play!
    s_bomb = _feed(
        tracker,
        FrameObservation(
            my_hand=weak_hand,
            played_cards={Seat.SELF: (), Seat.RIGHT: (), Seat.LEFT: (Rank.A, Rank.A, Rank.A, Rank.A)},
            landlord_seat=Seat.LEFT,
            active_seat=Seat.RIGHT,
            ui_phase_hint=GamePhase.PLAYING,
        ),
    )
    assert s_bomb.remaining_cards[Rank.A] == 0
    assert s_bomb.hand_counts[Seat.LEFT] == 16
    assert s_bomb.play_history[-1].seat == Seat.LEFT
    assert s_bomb.play_history[-1].cards == (Rank.A, Rank.A, Rank.A, Rank.A)

    # 2. LEFT's play area clears as LEFT starts free lead, then LEFT plays 5-6-7-8-9
    _feed(
        tracker,
        FrameObservation(
            my_hand=weak_hand,
            played_cards={Seat.SELF: (), Seat.RIGHT: (), Seat.LEFT: ()},
            pass_flags={Seat.SELF: True, Seat.RIGHT: True, Seat.LEFT: False},
            landlord_seat=Seat.LEFT,
            active_seat=Seat.LEFT,
            ui_phase_hint=GamePhase.PLAYING,
        ),
    )
    s_straight = _feed(
        tracker,
        FrameObservation(
            my_hand=weak_hand,
            played_cards={
                Seat.SELF: (),
                Seat.RIGHT: (),
                Seat.LEFT: (Rank.FIVE, Rank.SIX, Rank.SEVEN, Rank.EIGHT, Rank.NINE),
            },
            landlord_seat=Seat.LEFT,
            active_seat=Seat.SELF,
            ui_phase_hint=GamePhase.PLAYING,
        ),
    )
    # History must have: LEFT:AAAA -> SELF:PASS -> RIGHT:PASS -> LEFT:56789 (4 records, zero duplicates!)
    assert len(s_straight.play_history) == 4
    assert s_straight.play_history[0].cards == (Rank.A,) * 4
    assert s_straight.play_history[1].seat == Seat.SELF and s_straight.play_history[1].is_pass
    assert s_straight.play_history[2].seat == Seat.RIGHT and s_straight.play_history[2].is_pass
    assert s_straight.play_history[3].seat == Seat.LEFT
    assert s_straight.play_history[3].cards == (Rank.FIVE, Rank.SIX, Rank.SEVEN, Rank.EIGHT, Rank.NINE)
    assert s_straight.hand_counts[Seat.LEFT] == 11
    assert s_straight.last_move is not None and s_straight.last_move.cards == (
        Rank.FIVE, Rank.SIX, Rank.SEVEN, Rank.EIGHT, Rank.NINE
    )
