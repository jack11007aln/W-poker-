"""7-card poker hand evaluation (best 5 of 7), used by table_state.py.

score5 / best_hand return (category, tiebreak) tuples that compare correctly against
each other: category is 0..8 (high card .. straight flush) and tiebreak is the usual
rank sequence, so max() over combos gives the true best hand.
"""
import itertools
from collections import Counter

RV = {"2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9, "10": 10, "j": 11, "q": 12, "k": 13, "a": 14}
HAND_NAME = ["high card", "one pair", "two pair", "three of a kind", "straight",
             "flush", "full house", "four of a kind", "straight flush"]


def score5(cs):
    ranks = sorted((r for r, _ in cs), reverse=True)
    cnt = Counter(ranks)
    uniq = sorted(cnt, reverse=True)
    flush = len({s for _, s in cs}) == 1
    hi = 0
    if len(cnt) == 5:
        if uniq[0] - uniq[4] == 4:
            hi = uniq[0]
        elif uniq == [14, 5, 4, 3, 2]:
            hi = 5                                   # the wheel A-2-3-4-5
    # Ranks grouped by multiplicity, each sorted high to low. Never take uniq[i] as a
    # proxy for the quad/trip/pair rank: a lone ace outranks a set of nines.
    quad = [r for r in uniq if cnt[r] == 4]
    trip = [r for r in uniq if cnt[r] == 3]
    pair = [r for r in uniq if cnt[r] == 2]
    kick = [r for r in uniq if cnt[r] == 1]
    if flush and hi:
        return (8, (hi,))
    if quad:
        return (7, tuple(quad) + tuple(kick))
    if trip and pair:
        return (6, tuple(trip) + tuple(pair))
    if flush:
        return (5, tuple(ranks))
    if hi:
        return (4, (hi,))
    if trip:
        return (3, tuple(trip) + tuple(kick))
    if len(pair) == 2:
        return (2, tuple(pair) + tuple(kick))
    if pair:
        return (1, tuple(pair) + tuple(kick))
    return (0, tuple(ranks))


def best_hand(cards):
    """cards: [(rank_value, suit)] — any size >= 5. Returns (category, tiebreak) or None."""
    if len(cards) < 5:
        return None
    return max((score5(c) for c in itertools.combinations(cards, 5)), key=lambda t: t)


def hand_name(cards):
    b = best_hand(cards)
    return HAND_NAME[b[0]] if b else None
