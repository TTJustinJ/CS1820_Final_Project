from dataclasses import dataclass, replace
from math import log, sqrt

from .agents import Agent, choose, rule_action
from .cards import DECK, compare
from .environment import BOARD_SIZES, CALL, FOLD, RAISE, View, betting_options
from .model import OpponentModel


@dataclass(frozen=True)
class SearchState:
    holes: tuple
    board: tuple
    final_board: tuple
    stacks: tuple
    committed: tuple
    pot: int
    street: int
    actor: int
    pending: frozenset
    raises: int
    button: int
    start_stack: int
    terminal: bool = False
    reward: float = 0.0

    def options(self):
        return betting_options(self.committed, self.stacks, self.actor, self.street, self.raises)

    def legal_actions(self):
        return () if self.terminal else self.options()[1]

    def view(self):
        to_call, legal, raise_cost, raise_increment = self.options()
        return View(self.actor, self.holes[self.actor], self.board, self.street, self.pot,
                    self.stacks[self.actor], self.stacks[1 - self.actor],
                    to_call, raise_cost, raise_increment, legal, (), self.button)

    def public_key(self):
        return (self.board, self.stacks, self.committed, self.pot, self.street,
                self.actor, self.pending, self.raises, self.terminal)

    def settle(self, stacks, **changes):
        return replace(self, stacks=tuple(stacks), pending=frozenset(), terminal=True,
                       reward=stacks[0] - self.start_stack, **changes)

    def showdown(self, stacks, pot):
        result = compare(self.holes[0], self.holes[1], self.final_board)
        if result > 0:
            stacks[0] += pot
        elif result < 0:
            stacks[1] += pot
        else:
            stacks[0] += pot // 2
            stacks[1] += pot - pot // 2
        return self.settle(stacks, board=self.final_board, committed=(0, 0), pot=pot, street=3, raises=0)

    def next_state(self, action):
        if action not in self.legal_actions():
            raise ValueError(f'illegal search action {action}')
        stacks = list(self.stacks)
        if action == FOLD:
            stacks[1 - self.actor] += self.pot
            return self.settle(stacks)

        to_call, _, raise_cost, _ = self.options()
        paid = raise_cost if action == RAISE else to_call if action == CALL else 0
        stacks[self.actor] -= paid
        committed = list(self.committed)
        committed[self.actor] += paid
        pot = self.pot + paid
        pending = {1 - self.actor} if action == RAISE else self.pending - {self.actor}

        if pending:
            return replace(self, stacks=tuple(stacks), committed=tuple(committed), pot=pot,
                           actor=1 - self.actor, pending=frozenset(pending),
                           raises=self.raises + (action == RAISE))
        if self.street == 3 or min(stacks) == 0:
            return self.showdown(stacks, pot)
        street = self.street + 1
        return replace(self, board=self.final_board[:BOARD_SIZES[street]], stacks=tuple(stacks),
                       committed=(0, 0), pot=pot, street=street, actor=1 - self.button,
                       pending=frozenset({0, 1}), raises=0)


class Node:
    def __init__(self, parent=None):
        self.parent = parent
        self.children = {}
        self.visits = 0
        self.value = 0.0

    def totals(self, action):
        children = self.children.get(action, {}).values()
        return sum(c.visits for c in children), sum(c.value for c in children)

    def uct_action(self, legal, exploration):
        def score(action):
            visits, value = self.totals(action)
            return value / visits + exploration * sqrt(log(self.visits) / visits)
        return max(legal, key=score)


def uniform_equity(hole, board, rng, samples=8):
    unknown = [c for c in DECK if c not in hole and c not in board]
    points = 0.0
    for _ in range(samples):
        hand = rng.sample(unknown, 2)
        runout = rng.sample([c for c in unknown if c not in hand], 5 - len(board))
        points += (compare(hole, hand, (*board, *runout)) + 1) / 2
    return points / samples


def rollout(state, style, rng):
    while not state.terminal:
        view = state.view()
        if state.actor == 0:
            action = choose(view, uniform_equity(view.hole, view.board, rng))
        else:
            action = rule_action(style, view, rng)
        state = state.next_state(action)
    return state.reward


def make_state(view, opponent_hand, rng):
    unknown = [c for c in DECK if c not in view.hole and c not in view.board and c not in opponent_hand]
    final_board = view.board + tuple(rng.sample(unknown, 5 - len(view.board)))
    this_street = [e for e in view.history if e.street == view.street]
    return SearchState(
        holes=(view.hole, opponent_hand),
        board=view.board,
        final_board=final_board,
        stacks=(view.stack, view.opponent_stack),
        committed=(0, view.to_call),
        pot=view.pot,
        street=view.street,
        actor=0,
        pending=frozenset({0} if this_street else {0, 1}),
        raises=sum(e.action == RAISE for e in this_street),
        button=0 if view.button == view.seat else 1,
        start_stack=view.stack,
    )


def choose_action(view, hands, weights, rng, iterations, belief_samples, style, exploration):
    root = Node()
    for _ in range(iterations * belief_samples):
        opponent_hand = rng.choices(hands, weights=weights)[0]
        state = make_state(view, opponent_hand, rng)
        node = root
        while not state.terminal:
            legal = state.legal_actions()
            if state.actor == 1:
                action = rule_action(style, state.view(), rng)
            else:
                unexpanded = [a for a in legal if not node.children.get(a)]
                action = rng.choice(unexpanded) if unexpanded else node.uct_action(legal, exploration)
            state = state.next_state(action)
            children = node.children.setdefault(action, {})
            key = state.public_key()
            expanded = key not in children
            if expanded:
                children[key] = Node(node)
            node = children[key]
            if expanded:
                break

        reward = rollout(state, style, rng)
        while node is not None:
            node.visits += 1
            node.value += reward
            node = node.parent

    stats = {}
    for action in view.legal:
        visits, value = root.totals(action)
        stats[action] = {'visits': visits, 'mean_value': value / visits if visits else 0.0}
    best = max(stats, key=lambda a: (stats[a]['visits'], stats[a]['mean_value']))
    return best, stats


class MCTSAgent(Agent):
    def __init__(self, seed=0, iterations=250, belief_samples=4, opponent_style='balanced', exploration=1.4):
        super().__init__(seed)
        self.iterations = iterations
        self.belief_samples = belief_samples
        self.opponent_style = opponent_style
        self.exploration = exploration
        self.model = OpponentModel(opponent_style)

    def reset(self, hole, seat):
        super().reset(hole, seat)
        self.model.reset(hole)
        self.decision_log = []

    def new_board(self, board):
        self.model.new_board(board)

    def observe(self, event):
        self.model.observe(event)

    def act(self, view):
        hands, weights = self.model.distribution()
        action, stats = choose_action(view, hands, weights, self.rng, self.iterations,
                                      self.belief_samples, self.opponent_style, self.exploration)
        self.decision_log.append({'selected_action': action, 'root_stats': stats})
        return action
