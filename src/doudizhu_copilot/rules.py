from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from itertools import combinations, combinations_with_replacement

from doudizhu_copilot.models import Rank

_STRAIGHT_LIMIT = 14  # Ace (douzero_id=14); 2 (17) and Jokers (20, 30) cannot be in sequences


class MoveType(Enum):
    PASS = "pass"
    SINGLE = "single"
    PAIR = "pair"
    TRIPLE = "triple"
    TRIPLE_SINGLE = "triple_single"
    TRIPLE_PAIR = "triple_pair"
    STRAIGHT = "straight"
    DOUBLE_STRAIGHT = "double_straight"
    AIRPLANE = "airplane"
    AIRPLANE_SINGLES = "airplane_singles"
    AIRPLANE_PAIRS = "airplane_pairs"
    FOUR_TWO_SINGLES = "four_two_singles"
    FOUR_TWO_PAIRS = "four_two_pairs"
    BOMB = "bomb"
    ROCKET = "rocket"


@dataclass(frozen=True)
class ParsedMove:
    move_type: MoveType
    main_rank: int
    length: int
    cards: tuple[Rank, ...]


def _sort_cards(cards: Sequence[Rank]) -> tuple[Rank, ...]:
    return tuple(sorted(cards, key=lambda r: r.douzero_id()))


def _is_consecutive(ids: list[int]) -> bool:
    if not ids or ids[-1] > _STRAIGHT_LIMIT:
        return False
    return all(ids[i + 1] - ids[i] == 1 for i in range(len(ids) - 1))


def _find_consecutive_runs(ids: list[int], min_len: int) -> list[list[int]]:
    valid = sorted(i for i in ids if i <= _STRAIGHT_LIMIT)
    runs: list[list[int]] = []
    n = len(valid)
    for start in range(n):
        run = [valid[start]]
        for end in range(start + 1, n):
            if valid[end] == run[-1] + 1:
                run.append(valid[end])
                if len(run) >= min_len:
                    runs.append(list(run))
            else:
                break
    return runs


def classify_move(cards: Sequence[Rank]) -> ParsedMove | None:
    sorted_cards = _sort_cards(cards)
    n = len(sorted_cards)
    if n == 0:
        return ParsedMove(MoveType.PASS, 0, 0, ())

    counts = Counter(c.douzero_id() for c in sorted_cards)
    unique_ids = sorted(counts.keys())
    freq_groups: dict[int, list[int]] = {1: [], 2: [], 3: [], 4: []}
    for cid, cnt in counts.items():
        if cnt > 4:
            return None
        freq_groups[cnt].append(cid)
    for k in freq_groups:
        freq_groups[k].sort()

    # Rocket
    if n == 2 and unique_ids == [20, 30]:
        return ParsedMove(MoveType.ROCKET, 30, 1, sorted_cards)
    # Single
    if n == 1:
        return ParsedMove(MoveType.SINGLE, unique_ids[0], 1, sorted_cards)
    # Pair
    if n == 2 and len(unique_ids) == 1:
        return ParsedMove(MoveType.PAIR, unique_ids[0], 1, sorted_cards)
    # Triple
    if n == 3 and len(unique_ids) == 1:
        return ParsedMove(MoveType.TRIPLE, unique_ids[0], 1, sorted_cards)
    # Bomb
    if n == 4 and len(unique_ids) == 1:
        return ParsedMove(MoveType.BOMB, unique_ids[0], 1, sorted_cards)
    # Triple + Single
    if n == 4 and len(freq_groups[3]) == 1 and len(freq_groups[1]) == 1:
        return ParsedMove(MoveType.TRIPLE_SINGLE, freq_groups[3][0], 1, sorted_cards)
    # Triple + Pair
    if n == 5 and len(freq_groups[3]) == 1 and len(freq_groups[2]) == 1:
        return ParsedMove(MoveType.TRIPLE_PAIR, freq_groups[3][0], 1, sorted_cards)
    # Straight (5+ singles)
    if n >= 5 and len(freq_groups[1]) == n and _is_consecutive(unique_ids):
        return ParsedMove(MoveType.STRAIGHT, unique_ids[0], n, sorted_cards)
    # Double straight (3+ pairs)
    if n >= 6 and n % 2 == 0 and len(freq_groups[2]) == n // 2 and _is_consecutive(unique_ids):
        return ParsedMove(MoveType.DOUBLE_STRAIGHT, unique_ids[0], n // 2, sorted_cards)
    # Four with two singles (4 + 2)
    if n == 6 and len(freq_groups[4]) == 1:
        return ParsedMove(MoveType.FOUR_TWO_SINGLES, freq_groups[4][0], 1, sorted_cards)
    # Four with two pairs (4 + 2 + 2)
    if n == 8 and len(freq_groups[4]) == 1 and (
        len(freq_groups[2]) == 2 or len(freq_groups[4]) == 2
    ):
        return ParsedMove(MoveType.FOUR_TWO_PAIRS, freq_groups[4][0], 1, sorted_cards)
    if n == 8 and len(freq_groups[4]) == 2:
        return ParsedMove(MoveType.FOUR_TWO_PAIRS, freq_groups[4][-1], 1, sorted_cards)

    # Airplanes: find consecutive triple chains (count >= 3, id <= 14)
    triple_candidates = sorted(cid for cid, cnt in counts.items() if cnt >= 3 and cid <= _STRAIGHT_LIMIT)
    runs = _find_consecutive_runs(triple_candidates, min_len=2)
    # Check longest chains first
    for chain in sorted(runs, key=lambda r: (len(r), r[0]), reverse=True):
        k = len(chain)
        # Pure airplane
        if n == 3 * k:
            return ParsedMove(MoveType.AIRPLANE, chain[0], k, sorted_cards)
        # Airplane + k singles
        if n == 4 * k:
            return ParsedMove(MoveType.AIRPLANE_SINGLES, chain[0], k, sorted_cards)
        # Airplane + k pairs
        if n == 5 * k:
            rem = Counter(counts)
            for cid in chain:
                rem[cid] -= 3
                if rem[cid] == 0:
                    del rem[cid]
            if all(cnt % 2 == 0 for cnt in rem.values()):
                return ParsedMove(MoveType.AIRPLANE_PAIRS, chain[0], k, sorted_cards)

    return None


def can_beat(candidate: Sequence[Rank], target: Sequence[Rank] | None) -> bool:
    cand = classify_move(candidate)
    if cand is None:
        return False
    if target is None or len(target) == 0:
        return cand.move_type != MoveType.PASS
    tgt = classify_move(target)
    if tgt is None:
        return False
    if cand.move_type == MoveType.PASS:
        return False
    if tgt.move_type == MoveType.ROCKET:
        return False
    if cand.move_type == MoveType.ROCKET:
        return True
    if cand.move_type == MoveType.BOMB and tgt.move_type != MoveType.BOMB:
        return True
    return (
        cand.move_type == tgt.move_type
        and cand.length == tgt.length
        and cand.main_rank > tgt.main_rank
    )


def _ids_to_ranks(ids: Sequence[int]) -> tuple[Rank, ...]:
    return tuple(Rank.from_douzero_id(cid) for cid in sorted(ids))


def _generate_all_moves(hand: Counter[Rank]) -> list[tuple[Rank, ...]]:
    counts: Counter[int] = Counter({r.douzero_id(): c for r, c in hand.items() if c > 0})
    moves: set[tuple[Rank, ...]] = set()
    all_ids = sorted(counts.keys())

    singles = [cid for cid in all_ids if counts[cid] >= 1]
    pairs = [cid for cid in all_ids if counts[cid] >= 2]
    triples = [cid for cid in all_ids if counts[cid] >= 3]
    quads = [cid for cid in all_ids if counts[cid] >= 4]

    # Singles, pairs, triples, bombs
    for cid in singles:
        moves.add(_ids_to_ranks([cid]))
    for cid in pairs:
        moves.add(_ids_to_ranks([cid, cid]))
    for cid in triples:
        moves.add(_ids_to_ranks([cid, cid, cid]))
    for cid in quads:
        moves.add(_ids_to_ranks([cid, cid, cid, cid]))
    if counts[20] >= 1 and counts[30] >= 1:
        moves.add((Rank.BLACK_JOKER, Rank.RED_JOKER))

    # Triple + 1 and Triple + 2
    for cid in triples:
        for s in singles:
            if s != cid:
                moves.add(_ids_to_ranks([cid, cid, cid, s]))
        for p in pairs:
            if p != cid:
                moves.add(_ids_to_ranks([cid, cid, cid, p, p]))

    # Straights (5+) and Double Straights (3+ pairs)
    for run in _find_consecutive_runs(singles, min_len=5):
        moves.add(_ids_to_ranks(run))
    for run in _find_consecutive_runs(pairs, min_len=3):
        moves.add(_ids_to_ranks(run + run))

    # Four + 2 singles / Four + 2 pairs
    for q in quads:
        rem_singles = [cid for cid in all_ids if cid != q for _ in range(counts[cid])]
        if len(rem_singles) >= 2:
            for k1, k2 in set(combinations(rem_singles, 2)):
                moves.add(_ids_to_ranks([q, q, q, q, k1, k2]))
        rem_pairs = [cid for cid in pairs if cid != q for _ in range(counts[cid] // 2)]
        if len(rem_pairs) >= 2:
            for p1, p2 in set(combinations(rem_pairs, 2)):
                moves.add(_ids_to_ranks([q, q, q, q, p1, p1, p2, p2]))

    # Airplanes (pure, + k singles, + k pairs)
    for chain in _find_consecutive_runs(triples, min_len=2):
        k = len(chain)
        base = [cid for cid in chain for _ in range(3)]
        moves.add(_ids_to_ranks(base))

        rem = Counter(counts)
        for cid in chain:
            rem[cid] -= 3
            if rem[cid] <= 0:
                del rem[cid]

        # k singles (exclude choosing same rank as chain if it forms quad in some variants,
        # keep distinct kickers consistent with DouZero)
        rem_single_pool = [cid for cid, cnt in sorted(rem.items()) if cid not in chain for _ in range(cnt)]
        if len(rem_single_pool) >= k:
            for kickers in set(combinations(rem_single_pool, k)):
                moves.add(_ids_to_ranks(base + list(kickers)))

        rem_pair_pool = [cid for cid, cnt in sorted(rem.items()) if cid not in chain and cnt >= 2 for _ in range(cnt // 2)]
        if len(rem_pair_pool) >= k:
            for pair_kickers in set(combinations(rem_pair_pool, k)):
                flat_pairs = [p for p in pair_kickers for _ in range(2)]
                moves.add(_ids_to_ranks(base + flat_pairs))

    return sorted(moves, key=lambda m: (len(m), tuple(c.douzero_id() for c in m)))


def generate_legal_moves(
    hand: Counter[Rank],
    target: Sequence[Rank] | None = None,
) -> list[tuple[Rank, ...]]:
    all_moves = _generate_all_moves(hand)
    if target is None or len(target) == 0:
        return all_moves
    legal = [m for m in all_moves if can_beat(m, target)]
    legal.append(())
    return legal
