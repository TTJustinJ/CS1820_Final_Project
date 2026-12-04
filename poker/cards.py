from collections import Counter
from functools import lru_cache

DECK = tuple(range(52))
RANKS = '23456789TJQKA'
SUITS = 'cdhs'


def card(text):
    return SUITS.index(text[1].lower()) * 13 + RANKS.index(text[0].upper())


def label(c):
    return RANKS[c % 13] + SUITS[c // 13]


def rank(c):
    return c % 13 + 2


def suit(c):
    return c // 13


def straight_high(ranks):
    ranks = set(ranks)
    if 14 in ranks:
        ranks.add(1)
    for high in range(14, 4, -1):
        if all(r in ranks for r in range(high - 4, high + 1)):
            return high
    return 0


def rank_hand(cards):
    if not 5 <= len(cards) <= 7 or len(set(cards)) != len(cards):
        raise ValueError('expected 5-7 distinct cards')
    ranks = [rank(c) for c in cards]
    counts = Counter(ranks)
    ordered = sorted(counts, reverse=True)
    by_suit = [sorted((rank(c) for c in cards if suit(c) == s), reverse=True) for s in range(4)]
    flushes = [r for r in by_suit if len(r) >= 5]

    if flushes:
        straight_flush = max(straight_high(r) for r in flushes)
        if straight_flush:
            return (8, straight_flush)
    quads = [r for r in ordered if counts[r] == 4]
    if quads:
        return (7, quads[0], next(r for r in ordered if r != quads[0]))
    trips = [r for r in ordered if counts[r] >= 3]
    if trips:
        full = [r for r in ordered if r != trips[0] and counts[r] >= 2]
        if full:
            return (6, trips[0], full[0])
    if flushes:
        return (5, *max(tuple(r[:5]) for r in flushes))
    straight = straight_high(ranks)
    if straight:
        return (4, straight)
    if trips:
        return (3, trips[0], *[r for r in ordered if r != trips[0]][:2])
    pairs = [r for r in ordered if counts[r] == 2]
    if len(pairs) >= 2:
        return (2, *pairs[:2], next(r for r in ordered if r not in pairs[:2]))
    if pairs:
        return (1, pairs[0], *[r for r in ordered if r != pairs[0]][:3])
    return (0, *ordered[:5])


try:
    from treys import Card, Evaluator
    evaluator = Evaluator()
    treys_cards = [Card.new(label(c)) for c in DECK]
except ImportError:
    evaluator = None


def compare(hand0, hand1, board):
    if evaluator is not None:
        public = [treys_cards[c] for c in board]
        score0 = evaluator.evaluate(public, [treys_cards[c] for c in hand0])
        score1 = evaluator.evaluate(public, [treys_cards[c] for c in hand1])
        return (score1 > score0) - (score1 < score0)
    score0 = rank_hand((*hand0, *board))
    score1 = rank_hand((*hand1, *board))
    return (score0 > score1) - (score0 < score1)


@lru_cache(maxsize=65536)
def strength(hole, board):
    high, low = sorted((rank(c) for c in hole), reverse=True)
    if not board:
        if high == low:
            return .48 + .035 * (high - 2)
        suited = suit(hole[0]) == suit(hole[1])
        return min(.88, .15 + .033 * (high - 2) + .018 * (low - 2) + .07 * suited + .05 * (high - low <= 2))

    category, *kickers = rank_hand((*hole, *board))
    values = (.20, .46, .65, .76, .83, .89, .94, .98, 1.)
    bonus = .08 * (kickers[0] - 2) / 12
    if len(board) < 5:
        cards = (*hole, *board)
        if max(Counter(suit(c) for c in cards).values()) == 4:
            bonus += .08
        ranks = {rank(c) for c in cards}
        if 14 in ranks:
            ranks.add(1)
        if any(len(ranks.intersection(range(i, i + 5))) == 4 for i in range(1, 11)):
            bonus += .05
    return min(.99, values[category] + bonus)
