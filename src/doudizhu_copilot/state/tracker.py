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
        obs.active_seat == Seat.SELF,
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
    """Debounced Self-Turn Snapshot state machine and independent 54-card counter.

    Because Happy Dou Dizhu keeps both opponents' latest played cards / '不出'
    visible on the table when it becomes SELF's turn, committing the previous
    round snapshot once on each `is_my_turn` (False -> True) rising edge avoids
    opponent-clock-skin noise, missed fast plays, and play-history ping-ponging.
    """

    def __init__(self, debounce_frames: int = 2) -> None:
        self.debounce_frames = max(1, int(debounce_frames))
        self._last_sig: tuple | None = None
        self._sig_streak: int = 0
        self._state: GameState = GameState()
        self._on_self_turn: bool = False
        self._not_self_streak: int = 0
        self._last_self_turn_hand: Counter[Rank] | None = None
        self._last_self_turn_table: tuple | None = None
        self._rocket_committed: bool = False
        self._rocket_seat: Seat | None = None
        self._rocket_streak: int = 0

    @staticmethod
    def _opponent_table_sig(obs: FrameObservation) -> tuple:
        return (
            tuple(sorted(obs.played_cards.get(Seat.RIGHT, ()), key=lambda r: r.douzero_id())),
            bool(obs.pass_flags.get(Seat.RIGHT, False)),
            tuple(sorted(obs.played_cards.get(Seat.LEFT, ()), key=lambda r: r.douzero_id())),
            bool(obs.pass_flags.get(Seat.LEFT, False)),
        )

    @property
    def state(self) -> GameState:
        return self._state

    def reset(self) -> GameState:
        self._last_sig = None
        self._sig_streak = 0
        self._state = GameState()
        self._on_self_turn = False
        self._not_self_streak = 0
        self._last_self_turn_hand = None
        self._last_self_turn_table = None
        self._rocket_committed = False
        self._rocket_seat = None
        self._rocket_streak = 0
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
        counts = self._compute_hand_counts(self._state.landlord_seat, new_hand, self._state.play_history)
        rem = self._compute_remaining(new_hand, self._state.play_history)
        if self._on_self_turn:
            self._last_self_turn_hand = Counter(new_hand)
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
        if len(history) >= 2 and history[-1].is_pass and history[-2].is_pass:
            return None
        for rec in reversed(history):
            if not rec.is_pass:
                return rec
        return None

    def _make_opponent_record(
        self,
        seat: Seat,
        obs: FrameObservation,
        history: Sequence[PlayRecord],
    ) -> PlayRecord:
        played = tuple(sorted(obs.played_cards.get(seat, ()), key=lambda r: r.douzero_id()))
        passed = bool(obs.pass_flags.get(seat, False))
        if passed or not played:
            return PlayRecord(seat=seat, cards=())
        if self._rocket_committed and set(played) == {Rank.BLACK_JOKER, Rank.RED_JOKER}:
            return PlayRecord(seat=seat, cards=())
        running_last = self._compute_last_move(history)
        target = (
            running_last.cards
            if (running_last is not None and running_last.seat != seat and not running_last.is_pass)
            else None
        )
        if not can_beat(played, target):
            return PlayRecord(seat=seat, cards=())
        return PlayRecord(seat=seat, cards=played)

    def _commit_self_turn_snapshot(self, cur: GameState, obs: FrameObservation) -> GameState:
        """Commit previous round actions once on the rising edge of SELF's turn."""
        history = list(cur.play_history)
        cur_hand = Counter(obs.my_hand) if obs.my_hand else Counter(cur.my_hand)
        ll = cur.landlord_seat
        if sum(cur_hand.values()) >= 18:
            ll = Seat.SELF
        elif obs.landlord_seat is not None:
            ll = obs.landlord_seat

        if self._last_self_turn_hand is None:
            # First time SELF's turn arrives in this round:
            # If landlord wasn't detected yet (or wrongly assumed SELF on 17 cards), infer from table cards!
            has_right_table = bool(obs.played_cards.get(Seat.RIGHT)) or bool(obs.pass_flags.get(Seat.RIGHT))
            has_left_table = bool(obs.played_cards.get(Seat.LEFT)) or bool(obs.pass_flags.get(Seat.LEFT))
            if sum(cur_hand.values()) <= 17 and (ll is None or ll == Seat.SELF):
                if has_right_table:
                    ll = Seat.RIGHT
                elif has_left_table:
                    ll = Seat.LEFT

            if ll == Seat.RIGHT:
                history.append(self._make_opponent_record(Seat.RIGHT, obs, history))
                history.append(self._make_opponent_record(Seat.LEFT, obs, history))
            elif ll == Seat.LEFT:
                history.append(self._make_opponent_record(Seat.LEFT, obs, history))
            # If ll == Seat.SELF, SELF leads first -> no opponent moves yet
        else:
            # Subsequent SELF turns: commit SELF's previous move (hand diff), then RIGHT, then LEFT
            prev_len = sum(self._last_self_turn_hand.values())
            cur_len = sum(cur_hand.values())
            if cur_len < prev_len:
                diff = self._last_self_turn_hand - cur_hand
                played_self = tuple(sorted(diff.elements(), key=lambda r: r.douzero_id()))
                if set(played_self) == {Rank.BLACK_JOKER, Rank.RED_JOKER}:
                    self._rocket_committed = True
                history.append(PlayRecord(seat=Seat.SELF, cards=played_self))
            else:
                history.append(PlayRecord(seat=Seat.SELF, cards=()))

            history.append(self._make_opponent_record(Seat.RIGHT, obs, history))
            history.append(self._make_opponent_record(Seat.LEFT, obs, history))

        self._last_self_turn_hand = Counter(cur_hand)
        self._last_self_turn_table = self._opponent_table_sig(obs)
        self._on_self_turn = True
        self._not_self_streak = 0

        counts = self._compute_hand_counts(ll, cur_hand, history)
        phase = GamePhase.GAME_OVER if any(c <= 0 for c in counts.values()) else GamePhase.PLAYING
        last_move = self._compute_last_move(history)
        if obs.pass_flags.get(Seat.RIGHT) and obs.pass_flags.get(Seat.LEFT):
            last_move = None

        return GameState(
            phase=phase,
            landlord_seat=ll,
            my_role=_seat_to_role(ll),
            my_hand=cur_hand,
            remaining_cards=self._compute_remaining(cur_hand, history),
            hand_counts=counts,
            bottom_cards=obs.bottom_cards if len(obs.bottom_cards) == 3 else cur.bottom_cards,
            play_history=tuple(history),
            last_move=last_move,
            active_seat=Seat.SELF if phase == GamePhase.PLAYING else None,
        )

    def _commit_opponent_rocket(self, opp: Seat, obs: FrameObservation) -> GameState:
        """Immediately commit an opponent's Rocket + 2 auto-passes before it vanishes."""
        cur = self._state
        history = list(cur.play_history)
        next1 = opp.next_counterclockwise()
        next2 = next1.next_counterclockwise()
        history.append(PlayRecord(seat=opp, cards=(Rank.BLACK_JOKER, Rank.RED_JOKER)))
        history.append(PlayRecord(seat=next1, cards=()))
        history.append(PlayRecord(seat=next2, cards=()))
        self._rocket_committed = True
        self._rocket_seat = None
        self._rocket_streak = 0

        counts = self._compute_hand_counts(cur.landlord_seat, cur.my_hand, history)
        phase = GamePhase.GAME_OVER if any(c <= 0 for c in counts.values()) else GamePhase.PLAYING
        return GameState(
            phase=phase,
            landlord_seat=cur.landlord_seat,
            my_role=cur.my_role,
            my_hand=cur.my_hand,
            remaining_cards=self._compute_remaining(cur.my_hand, history),
            hand_counts=counts,
            bottom_cards=obs.bottom_cards if len(obs.bottom_cards) == 3 else cur.bottom_cards,
            play_history=tuple(history),
            last_move=None,
            active_seat=opp if phase == GamePhase.PLAYING else None,
        )

    def _initialize_playing_state(self, obs: FrameObservation) -> GameState:
        self._on_self_turn = False
        self._not_self_streak = 0
        self._last_self_turn_hand = None
        self._last_self_turn_table = None
        self._rocket_committed = False
        self._rocket_seat = None
        self._rocket_streak = 0
        my_hand = Counter(obs.my_hand) if obs.my_hand else Counter(self._state.my_hand)
        if sum(my_hand.values()) >= 18:
            ll: Seat | None = Seat.SELF
        else:
            ll = obs.landlord_seat or self._state.landlord_seat
            if ll is None and obs.active_seat is not None:
                ll = obs.active_seat
        my_role = _seat_to_role(ll)
        bottom = obs.bottom_cards if len(obs.bottom_cards) == 3 else self._state.bottom_cards
        counts = self._compute_hand_counts(ll, my_hand, ())
        base = GameState(
            phase=GamePhase.PLAYING,
            landlord_seat=ll,
            my_role=my_role,
            my_hand=my_hand,
            remaining_cards=self._compute_remaining(my_hand, ()),
            hand_counts=counts,
            bottom_cards=bottom,
            play_history=(),
            last_move=None,
            active_seat=obs.active_seat or ll,
        )
        if obs.active_seat == Seat.SELF:
            return self._commit_self_turn_snapshot(base, obs)
        return base

    def _start_bidding_state(self, obs: FrameObservation) -> GameState:
        self._on_self_turn = False
        self._not_self_streak = 0
        self._last_self_turn_hand = None
        self._last_self_turn_table = None
        self._rocket_committed = False
        self._rocket_seat = None
        self._rocket_streak = 0
        my_hand = Counter(obs.my_hand)
        return GameState(
            phase=GamePhase.BIDDING,
            my_hand=my_hand,
            remaining_cards=self._compute_remaining(my_hand, ()),
            hand_counts={Seat.SELF: sum(my_hand.values()), Seat.RIGHT: 17, Seat.LEFT: 17},
        )

    def update(self, obs: FrameObservation) -> GameState:
        # Track leaving SELF's turn independently of full-frame debounce so
        # bomb/rocket animations between turns cannot pin _on_self_turn=True.
        was_on_self_turn = self._on_self_turn
        if self._state.phase == GamePhase.PLAYING:
            if obs.active_seat != Seat.SELF:
                self._not_self_streak += 1
                if self._not_self_streak >= self.debounce_frames:
                    self._on_self_turn = False
            else:
                self._not_self_streak = 0

            # Rocket (王炸) auto-passes both other seats immediately without giving SELF a turn;
            # detect it independently of full-frame debounce so rocket animation never hides it.
            if not self._rocket_committed:
                rocket_opp: Seat | None = None
                for opp in (Seat.RIGHT, Seat.LEFT):
                    cards_set = set(obs.played_cards.get(opp, ()))
                    if Rank.BLACK_JOKER in cards_set and Rank.RED_JOKER in cards_set:
                        rocket_opp = opp
                        break
                if rocket_opp is not None:
                    if rocket_opp == self._rocket_seat:
                        self._rocket_streak += 1
                    else:
                        self._rocket_seat = rocket_opp
                        self._rocket_streak = 1
                    if self._rocket_streak >= self.debounce_frames:
                        self._state = self._commit_opponent_rocket(rocket_opp, obs)
                        return self._state
                else:
                    self._rocket_seat = None
                    self._rocket_streak = 0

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
                obs.landlord_seat is not None or len(obs.my_hand) >= 18 or obs.active_seat is not None
            ):
                self._state = self._initialize_playing_state(obs)
            elif hint == GamePhase.BIDDING or len(obs.my_hand) == 17:
                self._state = self._start_bidding_state(obs)
            return self._state

        if cur.phase == GamePhase.BIDDING:
            if hint == GamePhase.DOUBLING or (obs.landlord_seat is not None and hint != GamePhase.PLAYING):
                ll = Seat.SELF if len(obs.my_hand) >= 18 else obs.landlord_seat
                my_hand = Counter(obs.my_hand) if obs.my_hand else cur.my_hand
                bottom = obs.bottom_cards if len(obs.bottom_cards) == 3 else cur.bottom_cards
                self._state = GameState(
                    phase=GamePhase.DOUBLING,
                    landlord_seat=ll,
                    my_role=_seat_to_role(ll),
                    my_hand=my_hand,
                    remaining_cards=self._compute_remaining(my_hand, ()),
                    hand_counts=self._compute_hand_counts(ll, my_hand, ()),
                    bottom_cards=bottom,
                )
            elif hint == GamePhase.PLAYING and (
                obs.landlord_seat is not None
                or cur.landlord_seat is not None
                or len(obs.my_hand) >= 18
                or obs.active_seat is not None
            ):
                self._state = self._initialize_playing_state(obs)
            elif obs.my_hand and len(obs.my_hand) >= 17:
                self._state = self._start_bidding_state(obs)
            return self._state

        if cur.phase == GamePhase.DOUBLING:
            if hint == GamePhase.PLAYING and obs.active_seat is not None:
                self._state = self._initialize_playing_state(obs)
            else:
                ll = Seat.SELF if len(obs.my_hand) >= 18 else (obs.landlord_seat or cur.landlord_seat)
                my_hand = Counter(obs.my_hand) if obs.my_hand else cur.my_hand
                bottom = obs.bottom_cards if len(obs.bottom_cards) == 3 else cur.bottom_cards
                self._state = GameState(
                    phase=GamePhase.DOUBLING,
                    landlord_seat=ll,
                    my_role=_seat_to_role(ll),
                    my_hand=my_hand,
                    remaining_cards=self._compute_remaining(my_hand, ()),
                    hand_counts=self._compute_hand_counts(ll, my_hand, ()),
                    bottom_cards=bottom,
                )
            return self._state

        if cur.phase == GamePhase.PLAYING:
            if hint == GamePhase.BIDDING:
                self._state = self._start_bidding_state(obs)
                return self._state

            if hint == GamePhase.DOUBLING:
                # New round entered DOUBLING even if BIDDING (e.g. '抢地主') was missed
                self._on_self_turn = False
                self._not_self_streak = 0
                self._last_self_turn_hand = None
                self._last_self_turn_table = None
                self._rocket_committed = False
                self._rocket_seat = None
                self._rocket_streak = 0
                ll = Seat.SELF if len(obs.my_hand) >= 18 else obs.landlord_seat
                my_hand = Counter(obs.my_hand)
                self._state = GameState(
                    phase=GamePhase.DOUBLING,
                    landlord_seat=ll,
                    my_role=_seat_to_role(ll),
                    my_hand=my_hand,
                    remaining_cards=self._compute_remaining(my_hand, ()),
                    hand_counts=self._compute_hand_counts(ll, my_hand, ()),
                    bottom_cards=obs.bottom_cards if len(obs.bottom_cards) == 3 else (),
                )
                return self._state

            if hint == GamePhase.GAME_OVER:
                self._on_self_turn = False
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

            # Check if SELF won on their last play (hand emptied, turn clock vanished)
            if obs.active_seat != Seat.SELF and was_on_self_turn:
                self._on_self_turn = False
                if (
                    obs.active_seat is None
                    and self._last_self_turn_hand is not None
                    and len(obs.my_hand) == 0
                    and obs.played_cards.get(Seat.SELF)
                ):
                    played_self = tuple(
                        sorted(obs.played_cards[Seat.SELF], key=lambda r: r.douzero_id())
                    )
                    history = list(cur.play_history) + [PlayRecord(seat=Seat.SELF, cards=played_self)]
                    empty_hand: Counter[Rank] = Counter()
                    counts = self._compute_hand_counts(cur.landlord_seat, empty_hand, history)
                    self._state = GameState(
                        phase=GamePhase.GAME_OVER,
                        landlord_seat=cur.landlord_seat,
                        my_role=cur.my_role,
                        my_hand=empty_hand,
                        remaining_cards=self._compute_remaining(empty_hand, history),
                        hand_counts=counts,
                        bottom_cards=cur.bottom_cards,
                        play_history=tuple(history),
                        last_move=self._compute_last_move(history),
                        active_seat=None,
                    )
                    return self._state

            # Live self-correction for landlord role & recovered fuller hand
            corrected_ll = cur.landlord_seat
            if len(obs.my_hand) >= 18:
                corrected_ll = Seat.SELF
            elif obs.landlord_seat is not None:
                corrected_ll = obs.landlord_seat

            corrected_hand = cur.my_hand
            if obs.my_hand:
                obs_counter = Counter(obs.my_hand)
                if len(obs.my_hand) >= sum(cur.my_hand.values()) and obs_counter != cur.my_hand:
                    corrected_hand = obs_counter
                    if self._on_self_turn:
                        self._last_self_turn_hand = Counter(corrected_hand)

            if corrected_ll != cur.landlord_seat or corrected_hand != cur.my_hand:
                cur = GameState(
                    phase=cur.phase,
                    landlord_seat=corrected_ll,
                    my_role=_seat_to_role(corrected_ll),
                    my_hand=corrected_hand,
                    remaining_cards=self._compute_remaining(corrected_hand, cur.play_history),
                    hand_counts=self._compute_hand_counts(corrected_ll, corrected_hand, cur.play_history),
                    bottom_cards=obs.bottom_cards if len(obs.bottom_cards) == 3 else cur.bottom_cards,
                    play_history=cur.play_history,
                    last_move=cur.last_move,
                    active_seat=obs.active_seat,
                )
                self._state = cur

            # Rising edge of SELF's turn: commit previous round snapshot ONCE!
            if obs.active_seat == Seat.SELF and not self._on_self_turn:
                self._state = self._commit_self_turn_snapshot(cur, obs)
                return self._state

            # Fast-cycle fallback: even if active_seat stayed SELF across a very fast round,
            # detect either a strict hand shrink OR a changed opponent table snapshot!
            if (
                obs.active_seat == Seat.SELF
                and self._on_self_turn
                and self._last_self_turn_hand is not None
            ):
                hand_shrank = bool(obs.my_hand) and len(obs.my_hand) < sum(self._last_self_turn_hand.values())
                strict_subset = hand_shrank and not (Counter(obs.my_hand) - self._last_self_turn_hand)
                table_changed = (
                    self._last_self_turn_table is not None
                    and self._opponent_table_sig(obs) != self._last_self_turn_table
                )
                if strict_subset or table_changed:
                    self._state = self._commit_self_turn_snapshot(cur, obs)
                    return self._state

            # While waiting on opponents (not SELF's turn), just reflect active_seat without duplicating history
            if obs.active_seat != cur.active_seat:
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
                self._state = self._start_bidding_state(obs)
            return self._state

        return self._state
