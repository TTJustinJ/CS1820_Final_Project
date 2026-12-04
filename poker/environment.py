from dataclasses import dataclass
from random import Random
from time import perf_counter

from .cards import DECK, compare

FOLD, CHECK, CALL, RAISE = 'fold', 'check', 'call', 'raise'
STREETS = ('preflop', 'flop', 'turn', 'river')
BOARD_SIZES = (0, 3, 4, 5)


@dataclass(frozen=True)
class View:
    seat: int
    hole: tuple
    board: tuple
    street: int
    pot: int
    stack: int
    opponent_stack: int
    to_call: int
    raise_cost: int
    raise_increment: int
    legal: tuple
    history: tuple
    button: int


@dataclass(frozen=True)
class ActionEvent:
    seat: int
    board: tuple
    street: int
    pot: int
    to_call: int
    legal: tuple
    action: str


@dataclass(frozen=True)
class HandResult:
    net: tuple
    winner: int | None
    history: tuple
    board: tuple
    showdown: bool
    decision_seconds: tuple
    decisions: tuple


def betting_options(committed, stacks, actor, street, raises, big_blind=2, max_raises=2):
    other = 1 - actor
    highest = max(committed)
    to_call = highest - committed[actor]
    target = min(highest + big_blind * (1 if street < 2 else 2),
                 committed[actor] + stacks[actor],
                 committed[other] + stacks[other])
    legal = (FOLD, CALL) if to_call else (CHECK,)
    if raises < max_raises and target > highest and stacks[other] > 0:
        return to_call, legal + (RAISE,), target - committed[actor], target - highest
    return to_call, legal, 0, 0


class PokerEnv:
    def __init__(self, stack=100, small_blind=1, big_blind=2, max_raises=2):
        self.start_stack = stack
        self.sb = small_blind
        self.bb = big_blind
        self.max_raises = max_raises

    def play(self, agents, seed=0, button=0):
        cards = list(DECK)
        Random(seed).shuffle(cards)
        holes = (tuple(sorted(cards[:2])), tuple(sorted(cards[2:4])))
        stacks = [self.start_stack, self.start_stack]
        committed = [0, 0]
        history = []
        board = ()
        elapsed = [0.0, 0.0]
        decisions = [0, 0]

        def timed(seat, method, *args):
            start = perf_counter()
            result = method(*args)
            elapsed[seat] += perf_counter() - start
            return result

        def pot():
            return 2 * self.start_stack - sum(stacks)

        def pay(seat, amount):
            stacks[seat] -= amount
            committed[seat] += amount

        def finish(winner, showdown):
            total = pot()
            if winner is None:
                stacks[0] += total // 2
                stacks[1] += total // 2
                stacks[1 - button] += total % 2
            else:
                stacks[winner] += total
            net = tuple(s - self.start_stack for s in stacks)
            return HandResult(net, winner, tuple(history), board, showdown, tuple(elapsed), tuple(decisions))

        for seat, agent in enumerate(agents):
            timed(seat, agent.reset, holes[seat], seat)
        pay(button, self.sb)
        pay(1 - button, self.bb)

        for street in range(4):
            board = tuple(cards[4:4 + BOARD_SIZES[street]])
            if street > 0:
                committed[:] = [0, 0]
            for seat, agent in enumerate(agents):
                timed(seat, agent.new_board, board)
            if min(stacks) == 0:
                continue

            actor = button if street == 0 else 1 - button
            pending = {0, 1}
            raises = 0
            while pending:
                other = 1 - actor
                to_call, legal, raise_cost, raise_increment = betting_options(
                    committed, stacks, actor, street, raises, self.bb, self.max_raises)
                view = View(actor, holes[actor], board, street, pot(), stacks[actor], stacks[other],
                            to_call, raise_cost, raise_increment, legal, tuple(history), button)
                action = timed(actor, agents[actor].act, view)
                decisions[actor] += 1
                if action not in legal:
                    raise ValueError(f'illegal action {action}; allowed {legal}')
                event = ActionEvent(actor, board, street, view.pot, to_call, legal, action)
                history.append(event)
                timed(other, agents[other].observe, event)

                if action == FOLD:
                    return finish(other, False)
                if action == RAISE:
                    pay(actor, raise_cost)
                    pending = {other}
                    raises += 1
                else:
                    pay(actor, to_call)
                    pending.discard(actor)
                    if min(stacks) == 0:
                        pending.clear()
                actor = other

        outcome = compare(*holes, board)
        return finish(0 if outcome > 0 else 1 if outcome < 0 else None, True)
