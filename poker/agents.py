from random import Random

from .cards import DECK, compare, strength
from .environment import FOLD, CHECK, CALL, RAISE
from .model import OpponentModel, pot_odds

STYLES = ('random', 'tight', 'balanced', 'aggressive')
THRESHOLDS = {'tight': (.48, .76), 'balanced': (.36, .65), 'aggressive': (.20, .48)}


class Agent:
    def __init__(self, seed=0):
        self.rng = Random(seed)

    def reset(self, hole, seat):
        self.hole = hole
        self.seat = seat

    def new_board(self, board):
        pass

    def observe(self, event):
        pass

    def act(self, view):
        raise NotImplementedError


def action_values(view, equity, fold_probability=.20):
    values = {}
    if FOLD in view.legal:
        values[FOLD] = 0.
    if CHECK in view.legal:
        values[CHECK] = equity * view.pot
    if CALL in view.legal:
        values[CALL] = equity * (view.pot + view.to_call) - view.to_call
    if RAISE in view.legal:
        cost, increment = view.raise_cost, view.raise_increment
        values[RAISE] = fold_probability * view.pot + (1 - fold_probability) * (equity * (view.pot + cost + increment) - cost)
    return values


def choose(view, equity, fold_probability=.20):
    values = action_values(view, equity, fold_probability)
    return max(values, key=values.get)


def rule_action(style, view, rng):
    if style == 'random':
        return rng.choice(view.legal)
    s = strength(view.hole, view.board)
    fold_threshold, raise_threshold = THRESHOLDS[style]
    if FOLD in view.legal and s < max(fold_threshold, pot_odds(view.to_call, view.pot)):
        return FOLD
    if RAISE in view.legal and (s > raise_threshold or (style == 'aggressive' and rng.random() < .12)):
        return RAISE
    return CALL if CALL in view.legal else CHECK


class RuleOpponent(Agent):
    def __init__(self, seed=0, style='balanced'):
        super().__init__(seed)
        self.style = style

    def act(self, view):
        return rule_action(self.style, view, self.rng)


class BaselineAgent(Agent):
    def act(self, view):
        return choose(view, strength(view.hole, view.board))


class MonteCarloAgent(Agent):
    def __init__(self, seed=0, samples=100, fold_probability=.20):
        super().__init__(seed)
        self.samples = samples
        self.fold_probability = fold_probability

    def sample_hands(self, unknown):
        return [tuple(self.rng.sample(unknown, 2)) for _ in range(self.samples)]

    def estimate_equity(self, view):
        unknown = [c for c in DECK if c not in view.hole and c not in view.board]
        points = 0.
        for hand in self.sample_hands(unknown):
            runout = self.rng.sample([c for c in unknown if c not in hand], 5 - len(view.board))
            points += (compare(view.hole, hand, (*view.board, *runout)) + 1) / 2
        return points / self.samples

    def act(self, view):
        return choose(view, self.estimate_equity(view), self.fold_probability)


class BayesianAgent(MonteCarloAgent):
    def __init__(self, seed=0, samples=100, fold_probability=.20, style='balanced'):
        super().__init__(seed, samples, fold_probability)
        self.model = OpponentModel(style)

    def reset(self, hole, seat):
        super().reset(hole, seat)
        self.model.reset(hole)

    def new_board(self, board):
        self.model.new_board(board)

    def observe(self, event):
        self.model.observe(event)

    def sample_hands(self, unknown):
        hands, weights = self.model.distribution()
        return self.rng.choices(hands, weights=weights, k=self.samples)
