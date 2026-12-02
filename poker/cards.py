"""Cards are integers 0..51 (rank = card % 13 + 2, suit = card // 13)."""
from collections import Counter
from itertools import combinations
from functools import lru_cache

DECK = tuple(range(52))
RANKS = '23456789TJQKA'
SUITS = 'cdhs'

def card(s):
    return SUITS.index(s[1].lower()) * 13 + RANKS.index(s[0].upper())

def label(c):
    return RANKS[c % 13] + SUITS[c // 13]

def straight_high(ranks):
    r = set(ranks)
    if 14 in r:
        r.add(1)
    return next((h for h in range(14, 4, -1) if all(x in r for x in range(h-4,h+1))), 0)

def rank_hand(cards):
    """Exact best-five ranking for 5–7 distinct cards; larger tuple wins."""
    if not 5 <= len(cards) <= 7 or len(set(cards)) != len(cards):
        raise ValueError('expected 5–7 distinct cards')
    ranks = [c % 13 + 2 for c in cards]
    counts = Counter(ranks)
    ordered = sorted(counts, reverse=True)
    suited = [[c % 13 + 2 for c in cards if c // 13 == s] for s in range(4)]
    flushes = [sorted(r, reverse=True) for r in suited if len(r) >= 5]
    if flushes:
        sf = max(straight_high(r) for r in flushes)
        if sf: return (8, sf)
    quads = [r for r in ordered if counts[r] == 4]
    if quads: return (7, quads[0], next(r for r in ordered if r != quads[0]))
    trips = [r for r in ordered if counts[r] >= 3]
    if trips:
        pairs = [r for r in ordered if r != trips[0] and counts[r] >= 2]
        if pairs: return (6, trips[0], pairs[0])
    if flushes: return (5, *max(tuple(r[:5]) for r in flushes))
    st = straight_high(ranks)
    if st: return (4, st)
    if trips: return (3, trips[0], *[r for r in ordered if r != trips[0]][:2])
    pairs = [r for r in ordered if counts[r] == 2]
    if len(pairs) >= 2: return (2, *pairs[:2], next(r for r in ordered if r not in pairs[:2]))
    if pairs: return (1, pairs[0], *[r for r in ordered if r != pairs[0]][:3])
    return (0, *ordered[:5])

try:
    from treys import Card, Evaluator
    _evaluator = Evaluator()
    _treys_cards = [Card.new(label(c)) for c in DECK]
except ImportError:
    _evaluator = None

def compare(h0, h1, board):
    """Return 1 if h0 wins, 0 if tied, -1 otherwise; use Treys if installed."""
    if _evaluator is not None:
        b = [_treys_cards[c] for c in board]
        a = _evaluator.evaluate(b, [_treys_cards[c] for c in h0])
        d = _evaluator.evaluate(b, [_treys_cards[c] for c in h1])
        return (d > a) - (d < a)
    a, d = rank_hand((*h0,*board)), rank_hand((*h1,*board))
    return (a > d) - (a < d)

@lru_cache(maxsize=65536)
def strength(hole, board):
    """Cheap heuristic score in [0,1], NOT calibrated showdown equity."""
    a,b = sorted((c % 13 + 2 for c in hole), reverse=True)
    if not board:
        if a == b: return .48 + .035*(a-2)
        return min(.88, .15 + .033*(a-2) + .018*(b-2) + .07*(hole[0]//13==hole[1]//13) + .05*(a-b<=2))
    category,*kickers = rank_hand((*hole,*board))
    # Avoid counting a strong public board as entirely private strength.
    values = (.20,.46,.65,.76,.83,.89,.94,.98,1.)
    bonus = .08*(kickers[0]-2)/12
    cards = (*hole,*board)
    if len(board)<5:
        suits = Counter(c//13 for c in cards)
        if max(suits.values()) == 4: bonus += .08
        ranks = {c%13+2 for c in cards}
        if 14 in ranks: ranks.add(1)
        if any(len(ranks.intersection(range(i,i+5))) == 4 for i in range(1,11)): bonus += .05
    return min(.99, values[category]+bonus)
