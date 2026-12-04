from itertools import combinations
from random import Random
import pytest
from poker.cards import card,rank_hand,compare,DECK,strength
from poker.environment import PokerEnv,ActionEvent,View,FOLD,CALL,CHECK,RAISE
from poker.model import OpponentModel,action_likelihood
from poker.agents import Agent,RuleOpponent,MonteCarloAgent,BayesianAgent,MCTSAgent,DQNAgent,action_values

def cards(s): return tuple(map(card,s.split()))

@pytest.mark.parametrize('s,expected',[
    ('As Ks Qs Js Ts 2c 3h',(8,14)),('As Ad Ah Ac Kc 2h 3h',(7,14,13)),
    ('As Ad Ah Kc Ks Kd 3h',(6,14,13)),('As Js 9s 5s 2s Kd Qh',(5,14,11,9,5,2)),
    ('As 2d 3c 4h 5s Kd Qh',(4,5)),('As Ad Ah Kc Qs 2d 3h',(3,14,13,12)),
    ('As Ad Kc Ks Qs Qd 3h',(2,14,13,12)),('As Ad Kc Qs Js 2d 3h',(1,14,13,12,11)),
    ('As Kd Qc Js 9s 2d 3h',(0,14,13,12,11,9))])
def test_ranks(s,expected): assert rank_hand(cards(s))==expected

def test_seven_card_matches_best_five():
    rng=Random(42)
    for _ in range(100):
        hand=rng.sample(DECK,7)
        assert rank_hand(hand)==max(rank_hand(c) for c in combinations(hand,5))

def test_tie_and_kicker():
    assert compare(cards('2c 3d'),cards('4c 5d'),cards('As Ks Qs Js Ts'))==0
    assert compare(cards('As Kd'),cards('Ah Qd'),cards('Ac 9s 7d 4c 2h'))==1

class Passive(Agent):
    def act(self,v):
        assert not hasattr(v,'opponent_hole') and len(v.board) in (0,3,4,5)
        return CALL if CALL in v.legal else CHECK
class Folder(Agent):
    def act(self,v): return FOLD if FOLD in v.legal else CHECK
class Raiser(Agent):
    def act(self,v): return RAISE if RAISE in v.legal else CALL if CALL in v.legal else CHECK

def test_passive_rounds():
    r=PokerEnv().play([Passive(),Passive()],seed=12)
    assert r.showdown and len(r.board)==5 and len(r.history)==8
    assert [e.seat for e in r.history]==[0,1,1,0,1,0,1,0]
    assert sorted(r.net) in ([-2,2],[0,0])

def test_fold_and_conservation():
    r=PokerEnv().play([Folder(),Passive()]);assert r.net==(-1,1) and not r.showdown
    for seed in range(20):
        r=PokerEnv(stack=8).play([Raiser(),Raiser()],seed=seed)
        assert sum(r.net)==0 and max(map(abs,r.net))<=8 and r.showdown

def test_illegal_action():
    class Illegal(Agent):
        def act(self,v):return 'illegal'
    with pytest.raises(ValueError):PokerEnv().play([Illegal(),Passive()])

def test_bayes_posterior():
    m=OpponentModel();hole=cards('2c 3d');m.reset(hole)
    assert len(m.weights)==1225 and sum(m.weights.values())==pytest.approx(1)
    strong=tuple(sorted(cards('As Ah')));weak=tuple(sorted(cards('4c 7d')))
    e=ActionEvent(1,(),0,3,1,(FOLD,CALL,RAISE),RAISE)
    m.observe(e);assert m.weights[strong]>m.weights[weak]
    expected=m.weights[strong]*action_likelihood(strong,e)/sum(w*action_likelihood(h,e) for h,w in m.weights.items())
    m.observe(e);assert m.weights[strong]==pytest.approx(expected)
    m.new_board(cards('As Kd Qh'));assert len(m.weights)==1081 and strong not in m.weights
    assert sum(m.weights.values())==pytest.approx(1)
    assert all(not set(h)&set((*hole,*cards('As Kd Qh'))) for h in m.weights)

def test_likelihood_normalizes():
    h=cards('As Ad');legal=(FOLD,CALL,RAISE)
    assert sum(action_likelihood(h,ActionEvent(1,(),0,3,1,legal,a)) for a in legal)==pytest.approx(1)
    assert sum(action_likelihood(h,ActionEvent(1,(),0,3,1,legal,a),'random') for a in legal)==pytest.approx(1)

def test_action_ev():
    v=View(0,cards('As Ad'),(),0,10,90,90,2,6,4,(FOLD,CALL,RAISE),(),0)
    ev=action_values(v,.5,0)
    assert ev==pytest.approx({FOLD:0,CALL:4,RAISE:4})

def test_mc_equity_known_tie():
    v=View(0,cards('2c 3d'),cards('As Ks Qs Js Ts'),3,10,90,90,0,0,0,(CHECK,),(),0)
    for a in (MonteCarloAgent(samples=20),BayesianAgent(samples=20)):
        a.reset(v.hole,0);a.new_board(v.board)
        assert a.estimate_equity(v)==.5

def test_reproducible():
    def play():return PokerEnv().play([BayesianAgent(seed=12,samples=15),RuleOpponent(seed=2,style='random')],seed=4)
    a,b=play(),play();assert (a.net,a.history,a.board)==(b.net,b.history,b.board)

def test_mcts_returns_legal_action():
    class Probe(MCTSAgent):
        def act(self,view):
            action=super().act(view)
            assert action in view.legal
            return action
    r=PokerEnv().play([Probe(seed=12,iterations=8,belief_samples=1),RuleOpponent(seed=2,style='random')],seed=4)
    assert sum(r.net)==0

def test_mcts_reproducible():
    def play():
        return PokerEnv().play([MCTSAgent(seed=12,iterations=12,belief_samples=1),
                                RuleOpponent(seed=2,style='random')],seed=4)
    a,b=play(),play()
    assert (a.net,a.history,a.board)==(b.net,b.history,b.board)

def test_dqn_returns_legal_action():
    class Probe(DQNAgent):
        def act(self,view):
            action=super().act(view)
            assert action in view.legal
            return action
    r=PokerEnv().play([Probe(seed=12,batch_size=2),RuleOpponent(seed=2,style='random')],seed=4)
    assert sum(r.net)==0

def test_mcts_search_state_is_agent_relative():
    from random import Random
    from poker.mcts import _make_state
    hole=cards('As Ah'); opp=cards('7c 2d')
    for seat in (0,1):
        v=View(seat,hole,(),0,3,99,98,1,3,2,(FOLD,CALL,RAISE),(),0)
        s=_make_state(v,opp,Random(0))
        assert s.holes==(hole,opp) and s.stacks==(99,98) and s.actor==0
        assert s.button==(0 if seat==0 else 1)

def test_mcts_postflop_non_button_acts_first():
    from random import Random
    from poker.mcts import _make_state
    for seat in (0,1):
        # Preflop, agent completes action with a call; flop starts next.
        v=View(seat,cards('As Ah'),(),0,4,98,98,0,2,2,(CHECK,RAISE),
               (ActionEvent(1-seat,(),0,3,1,(FOLD,CALL,RAISE),CALL),),0)
        s=_make_state(v,cards('7c 2d'),Random(0)).next_state(CHECK)
        assert s.street==1
        assert s.actor==(1 if v.button==seat else 0)

def test_mcts_decision_uses_own_cards_in_both_seats():
    from random import Random
    from poker.mcts import choose_action
    from poker.model import OpponentModel
    for seat in (0,1):
        for hole,good in (('As Ah',True),('7c 2d',False)):
            h=cards(hole); m=OpponentModel(); m.reset(h); hs,ws=m.distribution()
            v=View(seat,h,(),0,3,99,98,1,3,2,(FOLD,CALL,RAISE),(),0)
            a=choose_action(v,hs,ws,Random(1),100,2,'balanced',1.4)
            assert (a!=FOLD)==good
