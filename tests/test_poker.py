from itertools import combinations
from random import Random

import pytest

from poker.agents import Agent, BayesianAgent, MonteCarloAgent, RuleOpponent, action_values
from poker.cards import DECK, card, compare, rank_hand
from poker.dqn import DQNAgent
from poker.environment import CALL, CHECK, FOLD, RAISE, ActionEvent, PokerEnv, View
from poker.mcts import MCTSAgent, choose_action, make_state
from poker.model import OpponentModel, action_likelihood


def cards(text):
    return tuple(map(card, text.split()))


@pytest.mark.parametrize('hand,expected', [
    ('As Ks Qs Js Ts 2c 3h', (8, 14)),
    ('As Ad Ah Ac Kc 2h 3h', (7, 14, 13)),
    ('As Ad Ah Kc Ks Kd 3h', (6, 14, 13)),
    ('As Js 9s 5s 2s Kd Qh', (5, 14, 11, 9, 5, 2)),
    ('As 2d 3c 4h 5s Kd Qh', (4, 5)),
    ('As Ad Ah Kc Qs 2d 3h', (3, 14, 13, 12)),
    ('As Ad Kc Ks Qs Qd 3h', (2, 14, 13, 12)),
    ('As Ad Kc Qs Js 2d 3h', (1, 14, 13, 12, 11)),
    ('As Kd Qc Js 9s 2d 3h', (0, 14, 13, 12, 11, 9)),
])
def test_ranks(hand, expected):
    assert rank_hand(cards(hand)) == expected


def test_seven_card_matches_best_five():
    rng = Random(42)
    for _ in range(100):
        hand = rng.sample(DECK, 7)
        assert rank_hand(hand) == max(rank_hand(c) for c in combinations(hand, 5))


def test_tie_and_kicker():
    assert compare(cards('2c 3d'), cards('4c 5d'), cards('As Ks Qs Js Ts')) == 0
    assert compare(cards('As Kd'), cards('Ah Qd'), cards('Ac 9s 7d 4c 2h')) == 1


class Passive(Agent):
    def act(self, view):
        assert len(view.board) in (0, 3, 4, 5)
        return CALL if CALL in view.legal else CHECK


class Folder(Agent):
    def act(self, view):
        return FOLD if FOLD in view.legal else CHECK


class Raiser(Agent):
    def act(self, view):
        return RAISE if RAISE in view.legal else CALL if CALL in view.legal else CHECK


class Illegal(Agent):
    def act(self, view):
        return 'illegal'


def test_passive_rounds():
    result = PokerEnv().play([Passive(), Passive()], seed=12)
    assert result.showdown and len(result.board) == 5 and len(result.history) == 8
    assert [e.seat for e in result.history] == [0, 1, 1, 0, 1, 0, 1, 0]
    assert sorted(result.net) in ([-2, 2], [0, 0])


def test_fold_and_conservation():
    result = PokerEnv().play([Folder(), Passive()])
    assert result.net == (-1, 1) and not result.showdown
    for seed in range(20):
        result = PokerEnv(stack=8).play([Raiser(), Raiser()], seed=seed)
        assert sum(result.net) == 0 and max(map(abs, result.net)) <= 8 and result.showdown


def test_illegal_action():
    with pytest.raises(ValueError):
        PokerEnv().play([Illegal(), Passive()])


def test_bayes_posterior():
    model = OpponentModel()
    hole = cards('2c 3d')
    model.reset(hole)
    assert len(model.weights) == 1225 and sum(model.weights.values()) == pytest.approx(1)

    strong = tuple(sorted(cards('As Ah')))
    weak = tuple(sorted(cards('4c 7d')))
    event = ActionEvent(1, (), 0, 3, 1, (FOLD, CALL, RAISE), RAISE)
    model.observe(event)
    assert model.weights[strong] > model.weights[weak]

    total = sum(w * action_likelihood(h, event) for h, w in model.weights.items())
    expected = model.weights[strong] * action_likelihood(strong, event) / total
    model.observe(event)
    assert model.weights[strong] == pytest.approx(expected)

    board = cards('As Kd Qh')
    model.new_board(board)
    assert len(model.weights) == 1081 and strong not in model.weights
    assert sum(model.weights.values()) == pytest.approx(1)
    assert all(not set(h) & set(hole + board) for h in model.weights)


def test_likelihood_normalizes():
    hand = cards('As Ad')
    legal = (FOLD, CALL, RAISE)
    events = [ActionEvent(1, (), 0, 3, 1, legal, a) for a in legal]
    assert sum(action_likelihood(hand, e) for e in events) == pytest.approx(1)
    assert sum(action_likelihood(hand, e, 'random') for e in events) == pytest.approx(1)


def test_action_ev():
    view = View(0, cards('As Ad'), (), 0, 10, 90, 90, 2, 6, 4, (FOLD, CALL, RAISE), (), 0)
    assert action_values(view, .5, 0) == pytest.approx({FOLD: 0, CALL: 4, RAISE: 4})


def test_mc_equity_known_tie():
    view = View(0, cards('2c 3d'), cards('As Ks Qs Js Ts'), 3, 10, 90, 90, 0, 0, 0, (CHECK,), (), 0)
    for agent in (MonteCarloAgent(samples=20), BayesianAgent(samples=20)):
        agent.reset(view.hole, 0)
        agent.new_board(view.board)
        assert agent.estimate_equity(view) == .5


def play_against_random(agent):
    return PokerEnv().play([agent, RuleOpponent(seed=2, style='random')], seed=4)


def test_reproducible():
    a = play_against_random(BayesianAgent(seed=12, samples=15))
    b = play_against_random(BayesianAgent(seed=12, samples=15))
    assert (a.net, a.history, a.board) == (b.net, b.history, b.board)


def test_mcts_reproducible():
    a = play_against_random(MCTSAgent(seed=12, iterations=12, belief_samples=1))
    b = play_against_random(MCTSAgent(seed=12, iterations=12, belief_samples=1))
    assert (a.net, a.history, a.board) == (b.net, b.history, b.board)


def test_mcts_and_dqn_return_legal_actions():
    for agent in (MCTSAgent(seed=12, iterations=8, belief_samples=1), DQNAgent(seed=12, batch_size=2)):
        result = play_against_random(agent)
        assert sum(result.net) == 0
        assert all(e.action in e.legal for e in result.history)


def test_mcts_search_state_is_agent_relative():
    hole, opponent = cards('As Ah'), cards('7c 2d')
    for seat in (0, 1):
        view = View(seat, hole, (), 0, 3, 99, 98, 1, 3, 2, (FOLD, CALL, RAISE), (), 0)
        state = make_state(view, opponent, Random(0))
        assert state.holes == (hole, opponent) and state.stacks == (99, 98) and state.actor == 0
        assert state.button == (0 if seat == 0 else 1)


def test_mcts_postflop_non_button_acts_first():
    for seat in (0, 1):
        history = (ActionEvent(1 - seat, (), 0, 3, 1, (FOLD, CALL, RAISE), CALL),)
        view = View(seat, cards('As Ah'), (), 0, 4, 98, 98, 0, 2, 2, (CHECK, RAISE), history, 0)
        state = make_state(view, cards('7c 2d'), Random(0)).next_state(CHECK)
        assert state.street == 1
        assert state.actor == (1 if view.button == seat else 0)


def test_mcts_decision_uses_own_cards_in_both_seats():
    for seat in (0, 1):
        for hole, good in (('As Ah', True), ('7c 2d', False)):
            hand = cards(hole)
            model = OpponentModel()
            model.reset(hand)
            hands, weights = model.distribution()
            view = View(seat, hand, (), 0, 3, 99, 98, 1, 3, 2, (FOLD, CALL, RAISE), (), 0)
            action, _ = choose_action(view, hands, weights, Random(1), 100, 2, 'balanced', 1.4)
            assert (action != FOLD) == good
