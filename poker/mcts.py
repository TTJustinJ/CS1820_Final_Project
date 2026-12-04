"""Information-Set Monte Carlo Tree Search for the restricted Hold'em game."""
from dataclasses import dataclass
from math import log, sqrt

from .cards import DECK, compare, strength
from .environment import CALL, CHECK, FOLD, RAISE


@dataclass(frozen=True)
class SearchState:
    """A compact, fully determined state used only inside one search."""
    holes: tuple
    board: tuple
    final_board: tuple
    stacks: tuple
    contributions: tuple
    pot: int
    street: int
    actor: int
    pending: frozenset
    raises: int
    button: int
    focal_seat: int
    root_stack: int
    terminal: bool = False
    reward: float = 0.0

    def legal_actions(self):
        if self.terminal:
            return ()
        other = 1 - self.actor
        highest = max(self.contributions)
        to_call = highest - self.contributions[self.actor]
        increment = 2 * (1 if self.street < 2 else 2)
        max_target = min(self.contributions[self.actor] + self.stacks[self.actor],
                         self.contributions[other] + self.stacks[other])
        target = min(highest + increment, max_target)
        can_raise = self.raises < 2 and target > highest and self.stacks[other] > 0
        actions = [FOLD, CALL] if to_call else [CHECK]
        if can_raise:
            actions.append(RAISE)
        return tuple(actions)

    def action_view(self):
        other = 1 - self.actor
        highest = max(self.contributions)
        to_call = highest - self.contributions[self.actor]
        increment = 2 * (1 if self.street < 2 else 2)
        max_target = min(self.contributions[self.actor] + self.stacks[self.actor],
                         self.contributions[other] + self.stacks[other])
        target = min(highest + increment, max_target)
        can_raise = self.raises < 2 and target > highest and self.stacks[other] > 0
        return {'hole': self.holes[self.actor], 'board': self.board, 'pot': self.pot,
                'stack': self.stacks[self.actor], 'opponent_stack': self.stacks[other],
                'to_call': to_call, 'raise_cost': target - self.contributions[self.actor] if can_raise else 0,
                'raise_increment': target - highest if can_raise else 0,
                'legal': self.legal_actions()}

    def _finish_fold(self, winner):
        stacks = list(self.stacks)
        stacks[winner] += self.pot
        return SearchState(self.holes, self.board, self.final_board, tuple(stacks), self.contributions,
                           self.pot, self.street, self.actor, frozenset(), self.raises, self.button,
                           self.focal_seat, self.root_stack, True, stacks[0] - self.root_stack)

    def _finish_showdown(self):
        result = compare(self.holes[0], self.holes[1], self.final_board)
        stacks = list(self.stacks)
        if result > 0:
            stacks[0] += self.pot
        elif result < 0:
            stacks[1] += self.pot
        else:
            stacks[0] += self.pot // 2
            stacks[1] += self.pot - self.pot // 2
        return SearchState(self.holes, self.final_board, self.final_board, tuple(stacks), self.contributions,
                           self.pot, self.street, self.actor, frozenset(), self.raises, self.button,
                           self.focal_seat, self.root_stack, True, stacks[0] - self.root_stack)

    def _next_street(self, stacks, pot):
        if self.street == 3 or min(stacks) == 0:
            return SearchState(self.holes, self.final_board, self.final_board, tuple(stacks), (0, 0),
                               pot, 3, self.actor, frozenset(), 0, self.button, self.focal_seat,
                               self.root_stack)._finish_showdown()
        next_street = self.street + 1
        board = self.final_board[:(0, 3, 4, 5)[next_street]]
        # Search indices: 0 is the searching agent. After the flop the
        # non-button player acts first, as in PokerEnv.
        next_actor = 1 - self.button
        return SearchState(self.holes, board, self.final_board, tuple(stacks), (0, 0), pot,
                           next_street, next_actor, frozenset({0, 1}), 0, self.button,
                           self.focal_seat, self.root_stack)

    def next_state(self, action):
        if action not in self.legal_actions():
            raise ValueError(f'illegal search action {action}')
        if action == FOLD:
            return self._finish_fold(1 - self.actor)
        stacks = list(self.stacks)
        contributions = list(self.contributions)
        highest = max(contributions)
        to_call = highest - contributions[self.actor]
        if action == CALL:
            amount = to_call
            stacks[self.actor] -= amount
            contributions[self.actor] += amount
        elif action == RAISE:
            increment = 2 * (1 if self.street < 2 else 2)
            target = min(highest + increment,
                         contributions[self.actor] + stacks[self.actor],
                         contributions[1 - self.actor] + stacks[1 - self.actor])
            amount = target - contributions[self.actor]
            stacks[self.actor] -= amount
            contributions[self.actor] += amount
        pending = set(self.pending)
        if action == RAISE:
            pending = {1 - self.actor}
        else:
            pending.discard(self.actor)
        pot = self.pot + sum(contributions) - sum(self.contributions)
        if not pending:
            return self._next_street(stacks, pot)
        return SearchState(self.holes, self.board, self.final_board, tuple(stacks), tuple(contributions),
                           pot, self.street, 1 - self.actor, frozenset(pending),
                           self.raises + (action == RAISE), self.button, self.focal_seat,
                           self.root_stack)


class _InfoNode:
    def __init__(self, state, parent=None, action=None):
        self.parent, self.action = parent, action
        # Each action can lead to a different public observation, such as a
        # different turn card. Keep those public states separate while sharing
        # statistics across hidden opponent hands.
        self.children = {}
        self.visits = 0
        self.value = 0.0

    def totals(self, action):
        children = self.children.get(action, {}).values()
        return sum(child.visits for child in children), sum(child.value for child in children)


def _public_signature(state):
    """Observable state key; intentionally excludes both private hands."""
    return (state.board, state.stacks, state.contributions, state.pot, state.street,
            state.actor, state.pending, state.raises, state.terminal)


def _uct_action(node, legal, exploration):
    def score(action):
        visits, value = node.totals(action)
        average = value / visits
        return average + exploration * sqrt(log(node.visits) / visits)
    return max(legal, key=score)


def _opponent_action(state, style, rng):
    view = state.action_view()
    legal = view['legal']
    if style == 'random':
        return rng.choice(legal)
    s = strength(view['hole'], view['board'])
    fold_threshold, raise_threshold = {'tight': (.48, .76), 'balanced': (.36, .65),
                                       'aggressive': (.20, .48)}[style]
    odds = view['to_call'] / (view['pot'] + view['to_call']) if view['to_call'] else 0.0
    if FOLD in legal and s < max(fold_threshold, odds):
        return FOLD
    if RAISE in legal and (s > raise_threshold or (style == 'aggressive' and rng.random() < .12)):
        return RAISE
    return CALL if CALL in legal else CHECK


def _rollout(state, root_seat, style, rng):
    while not state.terminal:
        if state.actor == root_seat:
            view = state.action_view()
            equity = _rollout_equity(state, rng)
            values = {FOLD: 0.0} if FOLD in view['legal'] else {}
            if CHECK in view['legal']:
                values[CHECK] = equity * view['pot']
            if CALL in view['legal']:
                values[CALL] = equity * (view['pot'] + view['to_call']) - view['to_call']
            if RAISE in view['legal']:
                c, r = view['raise_cost'], view['raise_increment']
                values[RAISE] = .20 * view['pot'] + .80 * (equity * (view['pot'] + c + r) - c)
            action = max(values, key=values.get)
        else:
            action = _opponent_action(state, style, rng)
        state = state.next_state(action)
    return state.reward


def _rollout_equity(state, rng, samples=8):
    """Estimate focal equity without exposing the sampled opponent hand."""
    unknown = [c for c in DECK if c not in state.holes[0] and c not in state.board]
    points = 0.0
    for _ in range(samples):
        hand = tuple(rng.sample(unknown, 2))
        remaining = [c for c in unknown if c not in hand]
        runout = rng.sample(remaining, 5 - len(state.board))
        result = compare(state.holes[0], hand, (*state.board, *runout))
        points += (result + 1) / 2
    return points / samples


def _make_state(view, opponent_hand, rng):
    unknown = [c for c in DECK if c not in view.hole and c not in view.board and c not in opponent_hand]
    future = tuple(view.board) + tuple(rng.sample(unknown, 5 - len(view.board)))
    highest = view.to_call
    contributions = (0, highest)
    # Search indices are relative to the agent, not table seats: index 0 is
    # always the searching agent (it acts at the root and its reward is
    # backed up), index 1 the opponent. Mapping by table seat put the
    # sampled opponent hand at index 0 whenever the agent sat in seat 1.
    stacks = (view.stack, view.opponent_stack)
    holes = (view.hole, opponent_hand)
    button = 0 if view.button == view.seat else 1
    pending = frozenset({0, 1}) if not any(event.street == view.street for event in view.history) else frozenset({0})
    raises = sum(event.action == RAISE and event.street == view.street for event in view.history)
    return SearchState(holes, tuple(view.board), future, stacks, contributions, view.pot,
                       view.street, 0, pending, raises, button, 0, view.stack)


def choose_action(view, opponent_hands, opponent_weights, rng, iterations, belief_samples,
                  opponent_style, exploration, return_stats=False):
    root = _InfoNode(None)
    for _ in range(iterations * belief_samples):
        opponent_hand = rng.choices(opponent_hands, weights=opponent_weights, k=1)[0]
        state = _make_state(view, opponent_hand, rng)
        node = root
        while not state.terminal:
            legal = state.legal_actions()
            if state.actor == 1:
                # Opponent turns are policy/chance nodes, not adversarial nodes.
                action = _opponent_action(state, opponent_style, rng)
            else:
                unexpanded = [a for a in legal if not node.children.get(a)]
                action = rng.choice(unexpanded) if unexpanded else _uct_action(node, legal, exploration)
            next_state = state.next_state(action)
            signature = _public_signature(next_state)
            action_children = node.children.setdefault(action, {})
            child = action_children.get(signature)
            if child is None:
                child = _InfoNode(next_state, node, action)
                action_children[signature] = child
                state = next_state
                node = child
                break
            state = next_state
            node = child
        reward = _rollout(state, 0, opponent_style, rng)
        while node is not None:
            node.visits += 1
            node.value += reward
            node = node.parent
    totals = {}
    for action in view.legal:
        visits, value = root.totals(action)
        totals[action] = (visits, value / visits if visits else 0.0)
    action = max(totals, key=lambda name: (totals[name][0], totals[name][1]))
    stats = {name: {'visits': values[0], 'mean_value': values[1]}
             for name, values in totals.items()}
    return (action, stats) if return_stats else action
