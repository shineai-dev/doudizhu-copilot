from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from doudizhu_copilot.models import BidAdvice, Rank


def evaluate_bid_heuristic(hand: Sequence[Rank]) -> BidAdvice:
    """Lightweight hand-strength evaluator (0-100) for 叫地主 / 抢地主."""
    counts = Counter(hand)
    score = 0
    reasons: list[str] = []

    has_big = counts[Rank.RED_JOKER] > 0
    has_small = counts[Rank.BLACK_JOKER] > 0
    if has_big and has_small:
        score += 36
        reasons.append("王炸")
    else:
        if has_big:
            score += 18
            reasons.append("大王")
        if has_small:
            score += 12
            reasons.append("小王")

    twos = counts[Rank.TWO]
    if twos:
        score += twos * 10
        reasons.append(f"{twos}张2")

    aces = counts[Rank.A]
    if aces:
        score += aces * 5
        reasons.append(f"{aces}张A")

    kings = counts[Rank.K]
    if kings >= 2:
        score += kings * 2

    bombs = [r for r, c in counts.items() if c == 4]
    if bombs:
        score += len(bombs) * 18
        reasons.append(f"{len(bombs)}个炸弹")

    # Small penalty for excessive isolated low singletons (3..9)
    low_singles = sum(
        1
        for r in (Rank.THREE, Rank.FOUR, Rank.FIVE, Rank.SIX, Rank.SEVEN, Rank.EIGHT, Rank.NINE)
        if counts[r] == 1
    )
    score -= max(0, low_singles - 3) * 3

    score = max(0, min(100, score))
    if score >= 62:
        action = "叫地主 / 抢地主"
    elif score >= 45:
        action = "可叫地主（视局势）"
    else:
        action = "不叫"

    return BidAdvice(
        score=score,
        action=action,
        reason="、".join(reasons) if reasons else "大牌与控制张偏少",
    )
