from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from doudizhu_copilot.models import (
    FULL_DECK,
    FrameObservation,
    GamePhase,
    GameState,
    PlayRecord,
    Rank,
    Role,
    Seat,
)
from doudizhu_copilot.rules import can_beat


def _seat_to_role(landlord_seat: Seat | None) -> Role | None:
    if landlord_seat is None:
        return None
    if landlord_seat == Seat.SELF:
        return Role.LANDLORD
    if landlord_seat == Seat.LEFT:
        return Role.LANDLORD_DOWN
    return Role.LANDLORD_UP


def _obs_signature(obs: FrameObservation) -> tuple:
    return (
        obs.ui_phase_hint,
        obs.landlord_seat,
        obs.active_seat,
        tuple(sorted(obs.my_hand, key=lambda r: r.douzero_id())),
        tuple(sorted(obs.bottom_cards, key=lambda r: r.douzero_id())),
        tuple(
            (s, tuple(sorted(obs.played_cards.get(s, ()), key=lambda r: r.douzero_id())))
            for s in (Seat.SELF, Seat.RIGHT, Seat.LEFT)
        ),
        tuple((s, bool(obs.pass_flags.get(s, False))) for s in (Seat.SELF, Seat.RIGHT, Seat.LEFT)),
    )


class GameStateTracker:
    """Debounced, turn-clock-driven game state machine and independent 54-card counter."""

    def __init__(self, debounce_frames: int = 3) -> None:
        self.debounce_frames = max(1, int(debounce_frames))
        self._last_sig: tuple | None = None
        self._sig_streak: int = 0
        self._state: GameState = GameState()

    @property
    def state(self) -> GameState:
        return self._state

    def reset(self) -> GameState:
        self._last_sig = None
        self._sig_streak = 0
        self._state = GameState()
        return self._state

    def _compute_hand_counts(
        self,
        landlord_seat: Seat | None,
        my_hand: Counter[Rank],
        play_history: Sequence[PlayRecord],
    ) -> dict[Seat, int]:
        played_counts = {Seat.SELF: 0, Seat.RIGHT: 0, Seat.LEFT: 0}
        for rec in play_history:
            if not rec.is_pass:
                played_counts[rec.seat] += len(rec.cards)
        return {
            Seat.SELF: sum(my_hand.values()),
            Seat.RIGHT: max(0, (20 if landlord_seat == Seat.RIGHT else 17) - played_counts[Seat.RIGHT]),
            Seat.LEFT: max(0, (20 if landlord_seat == Seat.LEFT else 17) - played_counts[Seat.LEFT]),
        }

    def _compute_remaining(
        self,
        my_hand: Counter[Rank],
        play_history: Sequence[PlayRecord],
    ) -> Counter[Rank]:
        rem = Counter(FULL_DECK)
        rem.subtract(my_hand)
        for rec in play_history:
            if not rec.is_pass:
                rem.subtract(rec.cards)
        return Counter({r: max(0, c) for r, c in rem.items()})

    def resync_hand(self, hand: Sequence[Rank]) -> GameState:
        new_hand = Counter(hand)
        counts = dict(self._state.hand_counts)
        counts[Seat.SELF] = sum(new_hand.values())
        rem = self._compute_remaining(new_hand, self._state.play_history)
        self._state = GameState(
            phase=self._state.phase,
            landlord_seat=self._state.landlord_seat,
            my_role=self._state.my_role,
            my_hand=new_hand,
            remaining_cards=rem,
            hand_counts=counts,
            bottom_cards=self._state.bottom_cards,
            play_history=self._state.play_history,
            last_move=self._state.last_move,
            active_seat=self._state.active_seat,
        )
        return self._state

    def _compute_last_move(self, history: Sequence[PlayRecord]) -> PlayRecord | None:
        if not history:
            return None
        # Two consecutive passes clear the active target move
        if len(history) >= 2 and history[-1].is_pass and history[-2].is_pass:
            return None
        for rec in reversed(history):
            if not rec.is_pass:
                return rec
        return None

    def _initialize_playing_state(self, obs: FrameObservation) -> GameState:
        my_hand = Counter(obs.my_hand) if obs.my_hand else Counter(self._state.my_hand)
        # Mathematical invariant: a peasant NEVER holds >= 18 cards
        if sum(my_hand.values()) >= 18:
            ll: Seat | None = Seat.SELF
        else:
            ll = obs.landlord_seat or self._state.landlord_seat
            if ll is None and obs.active_seat is not None:
                ll = obs.active_seat
        my_role = _seat_to_role(ll)
        bottom = obs.bottom_cards if len(obs.bottom_cards) == 3 else self._state.bottom_cards
        hand_counts = {
            Seat.SELF: 20 if ll == Seat.SELF else 17,
            Seat.RIGHT: 20 if ll == Seat.RIGHT else 17,
            Seat.LEFT: 20 if ll == Seat.LEFT else 17,
        }
        rem = self._compute_remaining(my_hand, ())
        base_state = GameState(
            phase=GamePhase.PLAYING,
            landlord_seat=ll,
            my_role=my_role,
            my_hand=my_hand,
            remaining_cards=rem,
            hand_counts=hand_counts,
            bottom_cards=bottom,
            play_history=(),
            last_move=None,
            active_seat=ll or obs.active_seat,
        )
        # If Landlord already acted before PLAYING frames stabilized, commit the opening turn(s)
        if ll is not None and obs.active_seat is not None and obs.active_seat != ll:
            self._state = base_state
            return self._commit_turn_transition(ll, obs.active_seat, obs)
        return base_state

    def _commit_turn_transition(
        self,
        prev_seat: Seat,
        next_seat: Seat,
        obs: FrameObservation,
    ) -> GameState:
        history = list(self._state.play_history)
        counts = dict(self._state.hand_counts)
        my_hand = Counter(self._state.my_hand)

        # Walk counter-clockwise from prev_seat until next_seat (usually 1 step, at most 2 if a fast pass was skipped)
        cursor = prev_seat
        steps = 0
        while cursor != next_seat and steps < 3:
            played = tuple(sorted(obs.played_cards.get(cursor, ()), key=lambda r: r.douzero_id()))
            passed = bool(obs.pass_flags.get(cursor, False))
            running_last = self._compute_last_move(history)
            target_cards = (
                running_last.cards
                if (running_last is not None and running_last.seat != cursor and not running_last.is_pass)
                else None
            )
            valid_play = bool(played) and not passed and can_beat(played, target_cards)
            if not valid_play:
                record = PlayRecord(seat=cursor, cards=())
            else:
                record = PlayRecord(seat=cursor, cards=played)
                counts[cursor] = max(0, counts.get(cursor, 0) - len(played))
                if cursor == Seat.SELF:
                    my_hand.subtract(played)
                    my_hand = Counter({r: c for r, c in my_hand.items() if c > 0})
                    if obs.my_hand and len(obs.my_hand) == counts[Seat.SELF]:
                        my_hand = Counter(obs.my_hand)
            history.append(record)
            cursor = cursor.next_counterclockwise()
            steps += 1

        bottom = obs.bottom_cards if len(obs.bottom_cards) == 3 else self._state.bottom_cards
        phase = GamePhase.GAME_OVER if any(c <= 0 for c in counts.values()) else GamePhase.PLAYING
        last_move = self._compute_last_move(history)
        rem = self._compute_remaining(my_hand, history)

        return GameState(
            phase=phase,
            landlord_seat=self._state.landlord_seat,
            my_role=self._state.my_role,
            my_hand=my_hand,
            remaining_cards=rem,
            hand_counts=counts,
            bottom_cards=bottom,
            play_history=tuple(history),
            last_move=last_move,
            active_seat=next_seat if phase == GamePhase.PLAYING else None,
        )

    def update(self, obs: FrameObservation) -> GameState:
        sig = _obs_signature(obs)
        if sig == self._last_sig:
            self._sig_streak += 1
        else:
            self._last_sig = sig
            self._sig_streak = 1

        if self._sig_streak < self.debounce_frames:
            return self._state

        cur = self._state
        hint = obs.ui_phase_hint

        if cur.phase == GamePhase.IDLE:
            if hint == GamePhase.PLAYING and (
                obs.landlord_seat is not None or len(obs.my_hand) == 20 or obs.active_seat is not None
            ):
                self._state = self._initialize_playing_state(obs)
            elif hint == GamePhase.BIDDING or len(obs.my_hand) == 17:
                my_hand = Counter(obs.my_hand)
                self._state = GameState(
                    phase=GamePhase.BIDDING,
                    my_hand=my_hand,
                    remaining_cards=self._compute_remaining(my_hand, ()),
                    hand_counts={Seat.SELF: sum(my_hand.values()), Seat.RIGHT: 17, Seat.LEFT: 17},
                )
            return self._state

        if cur.phase == GamePhase.BIDDING:
            if hint == GamePhase.DOUBLING or (obs.landlord_seat is not None and hint != GamePhase.PLAYING):
                ll = obs.landlord_seat
                my_hand = Counter(obs.my_hand) if obs.my_hand else cur.my_hand
                bottom = obs.bottom_cards if len(obs.bottom_cards) == 3 else cur.bottom_cards
                self._state = GameState(
                    phase=GamePhase.DOUBLING,
                    landlord_seat=ll,
                    my_role=_seat_to_role(ll),
                    my_hand=my_hand,
                    remaining_cards=self._compute_remaining(my_hand, ()),
                    hand_counts={
                        Seat.SELF: sum(my_hand.values()),
                        Seat.RIGHT: 20 if ll == Seat.RIGHT else 17,
                        Seat.LEFT: 20 if ll == Seat.LEFT else 17,
                    },
                    bottom_cards=bottom,
                )
            elif hint == GamePhase.PLAYING and (
                obs.landlord_seat is not None
                or cur.landlord_seat is not None
                or len(obs.my_hand) == 20
                or obs.active_seat is not None
            ):
                self._state = self._initialize_playing_state(obs)
            elif obs.my_hand and len(obs.my_hand) >= 17:
                my_hand = Counter(obs.my_hand)
                self._state = GameState(
                    phase=GamePhase.BIDDING,
                    my_hand=my_hand,
                    remaining_cards=self._compute_remaining(my_hand, ()),
                    hand_counts={Seat.SELF: sum(my_hand.values()), Seat.RIGHT: 17, Seat.LEFT: 17},
                )
            return self._state

        if cur.phase == GamePhase.DOUBLING:
            if hint == GamePhase.PLAYING and obs.active_seat is not None:
                self._state = self._initialize_playing_state(obs)
            else:
                ll = obs.landlord_seat or cur.landlord_seat
                my_hand = Counter(obs.my_hand) if obs.my_hand else cur.my_hand
                bottom = obs.bottom_cards if len(obs.bottom_cards) == 3 else cur.bottom_cards
                self._state = GameState(
                    phase=GamePhase.DOUBLING,
                    landlord_seat=ll,
                    my_role=_seat_to_role(ll),
                    my_hand=my_hand,
                    remaining_cards=self._compute_remaining(my_hand, ()),
                    hand_counts=cur.hand_counts,
                    bottom_cards=bottom,
                )
            return self._state

        if cur.phase == GamePhase.PLAYING:
            if hint == GamePhase.BIDDING:
                my_hand = Counter(obs.my_hand)
                self._state = GameState(
                    phase=GamePhase.BIDDING,
                    my_hand=my_hand,
                    remaining_cards=self._compute_remaining(my_hand, ()),
                    hand_counts={Seat.SELF: sum(my_hand.values()), Seat.RIGHT: 17, Seat.LEFT: 17},
                )
                return self._state

            if hint == GamePhase.GAME_OVER:
                self._state = GameState(
                    phase=GamePhase.GAME_OVER,
                    landlord_seat=cur.landlord_seat,
                    my_role=cur.my_role,
                    my_hand=cur.my_hand,
                    remaining_cards=cur.remaining_cards,
                    hand_counts=cur.hand_counts,
                    bottom_cards=cur.bottom_cards,
                    play_history=cur.play_history,
                    last_move=cur.last_move,
                    active_seat=None,
                )
                return self._state

            # Live self-correction for landlord role & recovered/settled hand cards
            corrected_ll = cur.landlord_seat
            if len(obs.my_hand) >= 18:
                corrected_ll = Seat.SELF
            elif obs.landlord_seat is not None:
                corrected_ll = obs.landlord_seat

            corrected_hand = cur.my_hand
            corrected_counts = dict(cur.hand_counts)
            if obs.my_hand:
                obs_hand_counter = Counter(obs.my_hand)
                cur_hand_len = sum(cur.my_hand.values())
                # Always accept recovered fuller hand (>= cur_hand_len) or clean same-size correction
                if len(obs.my_hand) >= cur_hand_len and obs_hand_counter != cur.my_hand:
                    corrected_hand = obs_hand_counter
                    corrected_counts[Seat.SELF] = len(obs.my_hand)

            if corrected_ll != cur.landlord_seat or corrected_hand != cur.my_hand:
                corrected_counts = self._compute_hand_counts(corrected_ll, corrected_hand, cur.play_history)
                cur = GameState(
                    phase=cur.phase,
                    landlord_seat=corrected_ll,
                    my_role=_seat_to_role(corrected_ll),
                    my_hand=corrected_hand,
                    remaining_cards=self._compute_remaining(corrected_hand, cur.play_history),
                    hand_counts=corrected_counts,
                    bottom_cards=obs.bottom_cards if len(obs.bottom_cards) == 3 else cur.bottom_cards,
                    play_history=cur.play_history,
                    last_move=cur.last_move,
                    active_seat=cur.active_seat,
                )
                self._state = cur

            if (
                obs.active_seat is not None
                and cur.active_seat is not None
                and obs.active_seat != cur.active_seat
            ):
                self._state = self._commit_turn_transition(cur.active_seat, obs.active_seat, obs)
            elif obs.active_seat == Seat.SELF and cur.active_seat == Seat.SELF:
                # Fallback if opponent turns completed faster than debounce (SELF -> RIGHT -> LEFT -> SELF):
                # sync shrunken hand and any newly visible opponent target move so AI re-recommends.
                new_hand = cur.my_hand
                counts = dict(cur.hand_counts)
                history = list(cur.play_history)
                changed = False

                if obs.my_hand and len(obs.my_hand) < sum(cur.my_hand.values()):
                    obs_hand = Counter(obs.my_hand)
                    diff = cur.my_hand - obs_hand
                    if diff and sum(diff.values()) == sum(cur.my_hand.values()) - len(obs.my_hand):
                        played_self = tuple(sorted(diff.elements(), key=lambda r: r.douzero_id()))
                        history.append(PlayRecord(seat=Seat.SELF, cards=played_self))
                        new_hand = obs_hand
                        counts[Seat.SELF] = len(obs.my_hand)
                        changed = True

                # Check opponent plays visible on table (RIGHT then LEFT)
                for opp in (Seat.RIGHT, Seat.LEFT):
                    opp_cards = tuple(sorted(obs.played_cards.get(opp, ()), key=lambda r: r.douzero_id()))
                    opp_pass = bool(obs.pass_flags.get(opp, False))
                    if opp_cards and not opp_pass:
                        already_recorded = cur.last_move is not None and cur.last_move.seat == opp and cur.last_move.cards == opp_cards
                        if not already_recorded:
                            history.append(PlayRecord(seat=opp, cards=opp_cards))
                            counts[opp] = max(0, counts.get(opp, 0) - len(opp_cards))
                            changed = True

                if changed:
                    last_move = self._compute_last_move(history)
                    # If both opponents passed after our play, table is free for SELF
                    if obs.pass_flags.get(Seat.RIGHT) and obs.pass_flags.get(Seat.LEFT):
                        last_move = None
                    self._state = GameState(
                        phase=cur.phase,
                        landlord_seat=cur.landlord_seat,
                        my_role=cur.my_role,
                        my_hand=new_hand,
                        remaining_cards=self._compute_remaining(new_hand, history),
                        hand_counts=counts,
                        bottom_cards=obs.bottom_cards if len(obs.bottom_cards) == 3 else cur.bottom_cards,
                        play_history=tuple(history),
                        last_move=last_move,
                        active_seat=Seat.SELF,
                    )
            elif obs.active_seat is None and cur.active_seat is not None:
                # Winning play: turn clock vanishes when active player empties their hand
                final_played = tuple(sorted(obs.played_cards.get(cur.active_seat, ()), key=lambda r: r.douzero_id()))
                if final_played and len(final_played) == cur.hand_counts.get(cur.active_seat, -1):
                    self._state = self._commit_turn_transition(
                        cur.active_seat, cur.active_seat.next_counterclockwise(), obs
                    )
            elif obs.active_seat is not None and cur.active_seat is None:
                self._state = GameState(
                    phase=cur.phase,
                    landlord_seat=cur.landlord_seat,
                    my_role=cur.my_role,
                    my_hand=cur.my_hand,
                    remaining_cards=cur.remaining_cards,
                    hand_counts=cur.hand_counts,
                    bottom_cards=obs.bottom_cards if len(obs.bottom_cards) == 3 else cur.bottom_cards,
                    play_history=cur.play_history,
                    last_move=cur.last_move,
                    active_seat=obs.active_seat,
                )
            return self._state

        if cur.phase == GamePhase.GAME_OVER:
            if hint == GamePhase.BIDDING or len(obs.my_hand) == 17:
                my_hand = Counter(obs.my_hand)
                self._state = GameState(
                    phase=GamePhase.BIDDING,
                    my_hand=my_hand,
                    remaining_cards=self._compute_remaining(my_hand, ()),
                    hand_counts={Seat.SELF: sum(my_hand.values()), Seat.RIGHT: 17, Seat.LEFT: 17},
                )
            return self._state

        return self._state
