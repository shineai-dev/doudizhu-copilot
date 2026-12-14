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


def _feed(tracker: GameStateTracker, obs: FrameObservation, times: int = 3):
    state = tracker.state
    for _ in range(times):
        state = tracker.update(obs)
    return state


def test_phase_flow_idle_bidding_doubling_playing():
    tracker = GameStateTracker(debounce_frames=3)
    assert tracker.state.phase == GamePhase.IDLE
    assert sum(tracker.state.remaining_cards.values()) == 54

    # Enter BIDDING
    s = _feed(tracker, FrameObservation(my_hand=_hand_17(), ui_phase_hint=GamePhase.BIDDING))
    assert s.phase == GamePhase.BIDDING
    assert sum(s.my_hand.values()) == 17

    # Enter DOUBLING (SELF becomes landlord with 20 cards and 3 bottom cards)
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

    # Enter PLAYING (SELF acts first)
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

    # Two corrupted frames should be ignored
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


def test_clock_transition_commits_consecutive_passes_and_duplicate_plays():
    tracker = GameStateTracker(debounce_frames=3)
    hand = list(_hand_20())
    bottom = (Rank.EIGHT, Rank.SEVEN, Rank.SEVEN)

    # Start playing on SELF's turn
    _feed(
        tracker,
        FrameObservation(
            my_hand=tuple(hand),
            bottom_cards=bottom,
            landlord_seat=Seat.SELF,
            active_seat=Seat.SELF,
            ui_phase_hint=GamePhase.PLAYING,
        ),
    )

    # 1. SELF plays [4] -> clock moves to RIGHT
    hand.remove(Rank.FOUR)
    s = _feed(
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
    assert len(s.play_history) == 1
    assert s.play_history[0].seat == Seat.SELF
    assert s.play_history[0].cards == (Rank.FOUR,)
    assert s.hand_counts[Seat.SELF] == 19
    assert s.last_move is not None and s.last_move.cards == (Rank.FOUR,)

    # 2. RIGHT passes -> clock moves to LEFT
    s = _feed(
        tracker,
        FrameObservation(
            my_hand=tuple(hand),
            bottom_cards=bottom,
            played_cards={Seat.SELF: (Rank.FOUR,), Seat.RIGHT: (), Seat.LEFT: ()},
            pass_flags={Seat.SELF: False, Seat.RIGHT: True, Seat.LEFT: False},
            landlord_seat=Seat.SELF,
            active_seat=Seat.LEFT,
            ui_phase_hint=GamePhase.PLAYING,
        ),
    )
    assert len(s.play_history) == 2
    assert s.play_history[1].seat == Seat.RIGHT
    assert s.play_history[1].is_pass

    # 3. LEFT passes -> clock moves back to SELF (new free trick!)
    s = _feed(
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
    )
    assert len(s.play_history) == 3
    assert s.play_history[2].seat == Seat.LEFT
    assert s.play_history[2].is_pass
    assert s.last_move is None  # two consecutive passes cleared table

    # 4. SELF leads [3] -> clock moves to RIGHT; then RIGHT plays [3] doesn't happen, say SELF plays [3] and next trick SELF plays [3] again
    hand.remove(Rank.THREE)
    s = _feed(
        tracker,
        FrameObservation(
            my_hand=tuple(hand),
            bottom_cards=bottom,
            played_cards={Seat.SELF: (Rank.THREE,), Seat.RIGHT: (), Seat.LEFT: ()},
            landlord_seat=Seat.SELF,
            active_seat=Seat.RIGHT,
            ui_phase_hint=GamePhase.PLAYING,
        ),
    )
    assert len(s.play_history) == 4
    assert s.play_history[3].cards == (Rank.THREE,)
    assert s.hand_counts[Seat.SELF] == 18
    # Remaining 3s: 4 total - 1 remaining in SELF hand - 1 played = 2
    assert s.remaining_cards[Rank.THREE] == 2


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
        times=2,
    )
    s_resync = tracker.resync_hand([Rank.RED_JOKER, Rank.TWO])
    assert s_resync.my_hand == Counter([Rank.RED_JOKER, Rank.TWO])
    assert s_resync.remaining_cards[Rank.RED_JOKER] == 0
    assert s_resync.remaining_cards[Rank.TWO] == 3

    s_reset = tracker.reset()
    assert s_reset.phase == GamePhase.IDLE
    assert s_reset.remaining_cards == Counter(FULL_DECK)
    assert len(s_reset.play_history) == 0


def test_opening_move_on_doubling_to_playing_and_multiround_game_over_recovery():
    tracker = GameStateTracker(debounce_frames=2)
    bottom = (Rank.EIGHT, Rank.SEVEN, Rank.SEVEN)
    # Enter DOUBLING with LEFT as landlord
    _feed(
        tracker,
        FrameObservation(
            my_hand=_hand_17(),
            bottom_cards=bottom,
            landlord_seat=Seat.LEFT,
            ui_phase_hint=GamePhase.DOUBLING,
        ),
        times=2,
    )
    # Enter PLAYING where LEFT already played [3] and clock is already on SELF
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
        times=2,
    )
    assert s.phase == GamePhase.PLAYING
    assert len(s.play_history) == 1
    assert s.play_history[0].seat == Seat.LEFT
    assert s.play_history[0].cards == (Rank.THREE,)
    assert s.hand_counts[Seat.LEFT] == 19

    # Final winning play when clock disappears (active_seat=None) triggers GAME_OVER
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
        times=2,
    )
    assert s_over.phase == GamePhase.GAME_OVER
    assert s_over.hand_counts[Seat.SELF] == 0

    # New round starts cleanly from GAME_OVER -> BIDDING
    s_new = _feed(
        tracker,
        FrameObservation(my_hand=_hand_17(), ui_phase_hint=GamePhase.BIDDING),
        times=2,
    )
    assert s_new.phase == GamePhase.BIDDING
    assert len(s_new.play_history) == 0


def test_tracker_infers_landlord_from_20_cards_or_first_active_seat_without_badge():
    tracker = GameStateTracker(debounce_frames=2)
    # 20 cards in hand on PLAYING start with landlord_seat=None -> must infer Seat.SELF / LANDLORD
    s = _feed(
        tracker,
        FrameObservation(
            my_hand=_hand_20(),
            bottom_cards=(Rank.EIGHT, Rank.SEVEN, Rank.SEVEN),
            landlord_seat=None,
            active_seat=Seat.SELF,
            ui_phase_hint=GamePhase.PLAYING,
        ),
        times=2,
    )
    assert s.phase == GamePhase.PLAYING
    assert s.landlord_seat == Seat.SELF
    assert s.my_role == Role.LANDLORD

    # 17 cards in hand on PLAYING start with landlord_seat=None, active_seat=RIGHT -> infer RIGHT is landlord (my_role=LANDLORD_UP)
    tracker2 = GameStateTracker(debounce_frames=2)
    s2 = _feed(
        tracker2,
        FrameObservation(
            my_hand=_hand_17(),
            bottom_cards=(Rank.EIGHT, Rank.SEVEN, Rank.SEVEN),
            landlord_seat=None,
            active_seat=Seat.RIGHT,
            ui_phase_hint=GamePhase.PLAYING,
        ),
        times=2,
    )
    assert s2.phase == GamePhase.PLAYING
    assert s2.landlord_seat == Seat.RIGHT
    assert s2.my_role == Role.LANDLORD_UP


def test_tracker_resyncs_self_turn_when_opponent_turns_missed():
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
        times=2,
    )
    # Simulate SELF played [4], RIGHT passed, LEFT played [Q], and clock is already back on SELF
    hand.remove(Rank.FOUR)
    s = _feed(
        tracker,
        FrameObservation(
            my_hand=tuple(hand),
            bottom_cards=(Rank.EIGHT, Rank.SEVEN, Rank.SEVEN),
            played_cards={Seat.SELF: (), Seat.RIGHT: (), Seat.LEFT: (Rank.Q,)},
            pass_flags={Seat.SELF: False, Seat.RIGHT: True, Seat.LEFT: False},
            landlord_seat=Seat.SELF,
            active_seat=Seat.SELF,
            ui_phase_hint=GamePhase.PLAYING,
        ),
        times=2,
    )
    assert sum(s.my_hand.values()) == 19
    assert s.last_move is not None
    assert s.last_move.seat == Seat.LEFT
    assert s.last_move.cards == (Rank.Q,)
    assert len(s.play_history) >= 2


def test_tracker_recovers_stale_hand_and_corrects_wrong_landlord_seat():
    tracker = GameStateTracker(debounce_frames=2)
    # Simulate entering PLAYING with an incomplete hand (missing 2 Aces) and wrong fallback landlord (RIGHT)
    partial_hand = (Rank.A, Rank.K, Rank.Q, Rank.J, Rank.TEN, Rank.NINE, Rank.EIGHT, Rank.SEVEN, Rank.SIX, Rank.FIVE)
    s0 = _feed(
        tracker,
        FrameObservation(
            my_hand=partial_hand,
            landlord_seat=None,
            active_seat=Seat.RIGHT,
            ui_phase_hint=GamePhase.PLAYING,
        ),
        times=2,
    )
    assert s0.landlord_seat == Seat.RIGHT
    assert s0.remaining_cards[Rank.A] == 3  # stale because only 1 A was seen initially

    # Next stable frames show full 19-card hand with THREE Aces + SELF landlord badge
    full_hand = (Rank.A, Rank.A, Rank.A) + _hand_17()[4:] + (Rank.EIGHT, Rank.SEVEN, Rank.SEVEN)  # 19 cards, 3 Aces
    s1 = _feed(
        tracker,
        FrameObservation(
            my_hand=full_hand,
            landlord_seat=Seat.SELF,
            active_seat=Seat.SELF,
            ui_phase_hint=GamePhase.PLAYING,
        ),
        times=2,
    )
    assert s1.my_hand[Rank.A] == 3
    assert s1.remaining_cards[Rank.A] == 1  # 4 - 3 = 1 (never 3!)
    assert s1.landlord_seat == Seat.SELF
    assert s1.my_role == Role.LANDLORD
    assert s1.hand_counts[Seat.RIGHT] == 17
    assert s1.hand_counts[Seat.LEFT] == 17
