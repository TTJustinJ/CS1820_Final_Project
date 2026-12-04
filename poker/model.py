from itertools import combinations
from math import exp

from .cards import DECK, strength
from .environment import FOLD, CHECK, CALL, RAISE

ALL_HANDS = tuple(combinations(DECK, 2))
AGGRESSION = {'tight': -.9, 'balanced': 0., 'aggressive': 1.}


def pot_odds(to_call, pot):
    return to_call / (pot + to_call) if to_call else 0.


def action_likelihood(hand, event, style='balanced'):
    if style == 'random':
        return 1.0 / len(event.legal)
    s = strength(hand, event.board)
    odds = pot_odds(event.to_call, event.pot)
    aggression = AGGRESSION[style]
    scores = {
        FOLD: 5 * (odds + .28 - s) - aggression * .4,
        CHECK: 1.2 - 2 * s,
        CALL: 1.1 - 2 * abs(s - .53),
        RAISE: 5 * (s - .55) + aggression,
    }
    weights = {a: exp(scores[a]) for a in event.legal}
    return .98 * weights[event.action] / sum(weights.values()) + .02 / len(weights)


class OpponentModel:
    def __init__(self, style='balanced'):
        self.style = style

    def reset(self, hole):
        self.blocked = set(hole)
        self.weights = {h: 1. for h in ALL_HANDS if not self.blocked.intersection(h)}
        self.normalize()

    def normalize(self):
        total = sum(self.weights.values())
        self.weights = {h: w / total for h, w in self.weights.items()}

    def new_board(self, board):
        fresh = set(board) - self.blocked
        if fresh:
            self.weights = {h: w for h, w in self.weights.items() if not fresh.intersection(h)}
            self.blocked.update(fresh)
            self.normalize()

    def observe(self, event):
        self.new_board(event.board)
        self.weights = {h: w * action_likelihood(h, event, self.style) for h, w in self.weights.items()}
        self.normalize()

    def distribution(self):
        return tuple(self.weights), tuple(self.weights.values())
