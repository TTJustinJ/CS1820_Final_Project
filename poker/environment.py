"""Restricted fixed-increment heads-up Hold'em. No hidden cards in agent views."""
from dataclasses import dataclass
from random import Random
from .cards import DECK, compare

FOLD, CHECK, CALL, RAISE = 'fold','check','call','raise'
STREETS = ('preflop','flop','turn','river')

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

class PokerEnv:
    def __init__(self, stack=100, small_blind=1, big_blind=2, max_raises=2):
        if not 0 < small_blind < big_blind < stack or max_raises < 0:
            raise ValueError('invalid configuration')
        self.start_stack, self.sb, self.bb, self.max_raises = stack, small_blind, big_blind, max_raises

    def play(self, agents, seed=0, button=0, deck=None):
        from time import perf_counter
        if button not in (0,1) or len(agents)!=2: raise ValueError('two players required')
        cards = list(DECK if deck is None else deck)
        if len(cards)!=52 or set(cards)!=set(DECK): raise ValueError('invalid deck')
        if deck is None: Random(seed).shuffle(cards)
        holes = (tuple(sorted(cards[:2])), tuple(sorted(cards[2:4])))
        future = cards[4:9]
        stacks = [self.start_stack]*2
        total = [0,0]; history=[]; board=(); elapsed=[0.,0.]; decisions=[0,0]
        for i,a in enumerate(agents):
            start=perf_counter(); a.reset(holes[i], i); elapsed[i]+=perf_counter()-start
        def pay(i,n):
            assert 0 <= n <= stacks[i]
            stacks[i]-=n; total[i]+=n
        def finish(winner, showdown):
            pot=sum(total)
            if winner is None:
                stacks[0]+=pot//2; stacks[1]+=pot//2
                stacks[1-button]+=pot%2
            else: stacks[winner]+=pot
            assert sum(stacks)==2*self.start_stack
            return HandResult(tuple(s-self.start_stack for s in stacks),winner,tuple(history),board,showdown,tuple(elapsed),tuple(decisions))
        pay(button,self.sb); pay(1-button,self.bb)
        for street in range(4):
            board=tuple(future[:(0,3,4,5)[street]])
            if street==0:
                committed=[0,0]; committed[button]=self.sb; committed[1-button]=self.bb
            else: committed=[0,0]
            for i,a in enumerate(agents):
                start=perf_counter(); a.new_board(board); elapsed[i]+=perf_counter()-start
            if min(stacks)==0:
                # Equal effective stacks and capped contributions imply no unmatched all-in at street boundary.
                continue
            actor=button if street==0 else 1-button
            pending={0,1}; raises=0
            while pending:
                other=1-actor
                highest=max(committed); to_call=highest-committed[actor]
                inc=self.bb*(1 if street<2 else 2)
                max_target=min(committed[actor]+stacks[actor], committed[other]+stacks[other])
                target=min(highest+inc,max_target)
                can_raise=raises<self.max_raises and target>highest and stacks[other]>0
                legal=[FOLD,CALL] if to_call else [CHECK]
                if can_raise: legal.append(RAISE)
                view=View(actor,holes[actor],board,street,sum(total),stacks[actor],stacks[other],to_call,
                          target-committed[actor] if can_raise else 0,target-highest if can_raise else 0,
                          tuple(legal),tuple(history),button)
                start=perf_counter(); action=agents[actor].act(view); elapsed[actor]+=perf_counter()-start; decisions[actor]+=1
                if action not in legal: raise ValueError(f'illegal action {action}; allowed {legal}')
                event=ActionEvent(actor,board,street,view.pot,to_call,tuple(legal),action)
                history.append(event)
                start=perf_counter(); agents[other].observe(event); elapsed[other]+=perf_counter()-start
                if action==FOLD: return finish(other,False)
                if action==RAISE:
                    amount=target-committed[actor]; pay(actor,amount); committed[actor]+=amount
                    pending={other}; raises+=1
                else:
                    if action==CALL:
                        assert to_call<=stacks[actor]
                        pay(actor,to_call); committed[actor]+=to_call
                    pending.discard(actor)
                    if min(stacks)==0:
                        assert committed[0]==committed[1]
                        pending.clear()
                actor=other
            assert committed[0]==committed[1]
        outcome=compare(*holes,board)
        return finish(0 if outcome>0 else 1 if outcome<0 else None,True)
