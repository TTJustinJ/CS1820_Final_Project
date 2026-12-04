"""Strategies share the same public interface. MC variants differ only in sampling."""
from random import Random
from .cards import DECK, compare, strength
from .environment import FOLD,CHECK,CALL,RAISE
from .model import OpponentModel
from .mcts import choose_action
from .dqn import DQNAgent

class Agent:
    def __init__(self,seed=0): self.rng=Random(seed)
    def reset(self,hole,seat): self.hole=hole; self.seat=seat
    def new_board(self,board): pass
    def observe(self,event): pass
    def act(self,view): raise NotImplementedError

def action_values(view,equity,fold_probability=.20):
    """One-step net chip EV; check/call/raise-call terminate future betting in this approximation."""
    ev={}
    if FOLD in view.legal: ev[FOLD]=0.
    if CHECK in view.legal: ev[CHECK]=equity*view.pot
    if CALL in view.legal: ev[CALL]=equity*(view.pot+view.to_call)-view.to_call
    if RAISE in view.legal:
        c=view.raise_cost; r=view.raise_increment
        ev[RAISE]=fold_probability*view.pot+(1-fold_probability)*(equity*(view.pot+c+r)-c)
    return ev

def choose(view,equity,fold_probability=.20):
    ev=action_values(view,equity,fold_probability)
    # Deterministic tie breaking favors passive play.
    return max(ev,key=ev.get)

class BaselineAgent(Agent):
    def act(self,view):
        return choose(view,strength(view.hole,view.board))

class MonteCarloAgent(Agent):
    def __init__(self,seed=0,samples=100,fold_probability=.20):
        super().__init__(seed)
        if samples<1 or not 0<=fold_probability<=1: raise ValueError('invalid parameters')
        self.samples=samples; self.fold_probability=fold_probability
    def sample_hands(self,view,unknown):
        return [tuple(self.rng.sample(unknown,2)) for _ in range(self.samples)]
    def estimate_equity(self,view):
        unknown=[c for c in DECK if c not in view.hole and c not in view.board]
        hands=self.sample_hands(view,unknown)
        points=0.
        for h in hands:
            runout=self.rng.sample([c for c in unknown if c not in h],5-len(view.board))
            result=compare(view.hole,h,(*view.board,*runout))
            points+=(result+1)/2
        return points/self.samples
    def act(self,view): return choose(view,self.estimate_equity(view),self.fold_probability)

class BayesianAgent(MonteCarloAgent):
    def __init__(self,seed=0,samples=100,fold_probability=.20,style='balanced'):
        super().__init__(seed,samples,fold_probability); self.model=OpponentModel(style)
    def reset(self,hole,seat):
        super().reset(hole,seat); self.model.reset(hole)
    def new_board(self,board): self.model.new_board(board)
    def observe(self,event): self.model.observe(event)
    def sample_hands(self,view,unknown):
        hands,weights=self.model.distribution()
        return self.rng.choices(hands,weights=weights,k=self.samples)

class MCTSAgent(Agent):
    """Belief-sampling MCTS agent with poker-aware rollouts."""
    def __init__(self,seed=0,iterations=250,belief_samples=4,opponent_style='balanced',exploration=1.4):
        super().__init__(seed)
        if iterations<1 or belief_samples<1 or exploration<0 or opponent_style not in ('random','tight','balanced','aggressive'):
            raise ValueError('invalid MCTS parameters')
        self.iterations=iterations; self.belief_samples=belief_samples
        self.opponent_style=opponent_style; self.exploration=exploration
        # Use the same opponent style for belief updates and simulated actions.
        self.model=OpponentModel(opponent_style)
    def reset(self,hole,seat):
        super().reset(hole,seat); self.model.reset(hole); self.decision_log=[]
    def new_board(self,board): self.model.new_board(board)
    def observe(self,event): self.model.observe(event)
    def act(self,view):
        hands,weights=self.model.distribution()
        action,stats=choose_action(view,hands,weights,self.rng,self.iterations,self.belief_samples,
                                    self.opponent_style,self.exploration,return_stats=True)
        self.decision_log.append({'selected_action':action,'root_stats':stats})
        return action

class RuleOpponent(Agent):
    def __init__(self,seed=0,style='balanced'):
        super().__init__(seed); self.style=style
        if style not in ('random','tight','aggressive','balanced'): raise ValueError(style)
    def act(self,view):
        if self.style=='random': return self.rng.choice(view.legal)
        s=strength(view.hole,view.board)
        fold_threshold,raise_threshold={'tight':(.48,.76),'balanced':(.36,.65),'aggressive':(.20,.48)}[self.style]
        odds=view.to_call/(view.pot+view.to_call) if view.to_call else 0.
        if FOLD in view.legal and s<max(fold_threshold,odds): return FOLD
        if RAISE in view.legal and (s>raise_threshold or (self.style=='aggressive' and self.rng.random()<.12)): return RAISE
        return CALL if CALL in view.legal else CHECK
