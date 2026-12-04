"""Paired-deal evaluation: identical decks, both seats, fixed opponent style and seeds."""
import argparse
import csv
import json
import math
import random
import statistics
from pathlib import Path
from poker.agents import BaselineAgent, MonteCarloAgent, BayesianAgent, MCTSAgent, DQNAgent, RuleOpponent
from poker.environment import PokerEnv

AGENTS={'baseline':BaselineAgent,'uniform_mc':MonteCarloAgent,'bayesian_mc':BayesianAgent,'mcts':MCTSAgent,'dqn':DQNAgent}
OPPONENTS=('random','tight','balanced','aggressive')

def mean_ci(values):
    m=statistics.mean(values)
    # Approximate normal CI with independent deal pairs as units, not individual seats.
    margin=1.96*statistics.stdev(values)/math.sqrt(len(values)) if len(values)>1 else None
    return m, m-margin if margin is not None else None, m+margin if margin is not None else None

def paired_values(rows,agent,opponent,pairs):
    return [statistics.mean(float(r['net_chips']) for r in rows
                            if r['agent']==agent and r['opponent']==opponent and int(r['pair'])==i)
            for i in range(pairs)]

def train_dqn(agent, env, pairs, style, seed):
    """Train on separate deals before evaluation begins for this style."""
    rng=random.Random(seed)
    for i in range(pairs):
        deal_seed=rng.randrange(2**32); opp_seed=rng.randrange(2**32)
        for seat in (0,1):
            opp=RuleOpponent(seed=opp_seed+seat,style=style)
            players=[agent,opp] if seat==0 else [opp,agent]
            result=env.play(players,seed=deal_seed,button=0)
            agent.finish_hand(result.net[seat])
    agent.set_training(False,epsilon=0.0)

def run(pairs=100,samples=100,seed=2026,output='results',opponents=OPPONENTS,
        mcts_iterations=250,mcts_belief_samples=4,dqn_train_pairs=1000):
    if pairs<1 or samples<1: raise ValueError('positive pairs and samples required')
    if dqn_train_pairs<0: raise ValueError('nonnegative DQN training pairs required')
    out=Path(output); out.mkdir(parents=True,exist_ok=True)
    if mcts_iterations<1 or mcts_belief_samples<1: raise ValueError('positive MCTS budgets required')
    env=PokerEnv(); rows=[]; decision_rows=[]; summaries=[]; comparisons=[]; mcts_comparisons=[]; dqn_comparisons=[]
    rng=random.Random(seed)
    seeds=[(rng.randrange(2**32),rng.randrange(2**32),rng.randrange(2**32)) for _ in range(pairs)]
    for style in opponents:
        # Seed by the style's fixed position so a run over a subset of
        # opponents reproduces the same DQN as the full run.
        style_index=OPPONENTS.index(style)
        dqn_learner=DQNAgent(seed=seed+10000+style_index,training=True)
        if dqn_train_pairs:
            train_dqn(dqn_learner,env,dqn_train_pairs,style,seed+20000+style_index)
        else:
            dqn_learner.set_training(False,epsilon=0.0)
        for name,cls in AGENTS.items():
            group=[]
            for i,(deal_seed,agent_seed,opp_seed) in enumerate(seeds):
                for seat in (0,1):
                    # Same deck and button, focal agent takes each seat once.
                    if name == 'baseline':
                        agent=cls(seed=agent_seed+seat)
                    elif name == 'mcts':
                        agent=cls(seed=agent_seed+seat,iterations=mcts_iterations,
                                  belief_samples=mcts_belief_samples,opponent_style=style)
                    elif name == 'dqn':
                        agent=dqn_learner
                    else:
                        agent=cls(seed=agent_seed+seat,samples=samples)
                    opp=RuleOpponent(seed=opp_seed+seat,style=style)
                    players=[agent,opp] if seat==0 else [opp,agent]
                    res=env.play(players,seed=deal_seed,button=0)
                    row={'agent':name,'opponent':style,'pair':i,'seat':seat,'deal_seed':deal_seed,
                         'net_chips':res.net[seat],'win':int(res.winner==seat),'tie':int(res.winner is None),
                         'showdown':int(res.showdown),'agent_seconds':res.decision_seconds[seat],
                         'decisions':res.decisions[seat]}
                    rows.append(row); group.append(row)
                    if hasattr(agent,'finish_hand'):
                        agent.finish_hand(res.net[seat])
                    events=[event for event in res.history if event.seat==seat]
                    search_log=getattr(agent,'decision_log',[])
                    for decision_index,event in enumerate(events):
                        log_entry=search_log[decision_index] if decision_index<len(search_log) else {}
                        stats=log_entry.get('root_stats',{})
                        q_values=log_entry.get('q_values',{})
                        decision_rows.append({'agent':name,'opponent':style,'pair':i,'seat':seat,
                            'decision':decision_index,'street':event.street,'board':json.dumps(list(event.board)),
                            'pot':event.pot,'to_call':event.to_call,'legal_actions':json.dumps(list(event.legal)),
                            'action':event.action,'root_action_visits':json.dumps({a:s['visits'] for a,s in stats.items()}),
                            'root_action_values':json.dumps({a:round(s['mean_value'],6) for a,s in stats.items()}),
                            'q_values':json.dumps(q_values)})
            paired=[(group[2*i]['net_chips']+group[2*i+1]['net_chips'])/2 for i in range(pairs)]
            m,lo,hi=mean_ci(paired)
            summaries.append({'agent':name,'opponent':style,'hands':len(group),'mean_chips':m,'ci95_low':lo,'ci95_high':hi,
                              'win_rate':statistics.mean(r['win'] for r in group),'tie_rate':statistics.mean(r['tie'] for r in group),
                              'showdown_rate':statistics.mean(r['showdown'] for r in group),
                              'ms_per_decision':1000*sum(r['agent_seconds'] for r in group)/sum(r['decisions'] for r in group) if sum(r['decisions'] for r in group) else 0})
            print(f'{style:10s} {name:12s} chips/hand={m:+.3f} win={summaries[-1]["win_rate"]:.1%}',flush=True)
        uniform=paired_values(rows,'uniform_mc',style,pairs)
        bayes=paired_values(rows,'bayesian_mc',style,pairs)
        delta=[b-u for b,u in zip(bayes,uniform)]
        m,lo,hi=mean_ci(delta)
        comparisons.append({'opponent':style,'pairs':pairs,'bayesian_minus_uniform_chips':m,'ci95_low':lo,'ci95_high':hi})
        mcts_comparison={'opponent':style,'pairs':pairs}
        for other in ('baseline','uniform_mc','bayesian_mc'):
            delta=[m-o for m,o in zip(paired_values(rows,'mcts',style,pairs),paired_values(rows,other,style,pairs))]
            value,low,high=mean_ci(delta)
            mcts_comparison[f'mcts_minus_{other}_chips']=value
            mcts_comparison[f'mcts_minus_{other}_ci95_low']=low
            mcts_comparison[f'mcts_minus_{other}_ci95_high']=high
        mcts_comparisons.append(mcts_comparison)
        dqn_comparison={'opponent':style,'pairs':pairs}
        for other in ('baseline','uniform_mc','bayesian_mc','mcts'):
            delta=[d-o for d,o in zip(paired_values(rows,'dqn',style,pairs),paired_values(rows,other,style,pairs))]
            value,low,high=mean_ci(delta)
            dqn_comparison[f'dqn_minus_{other}_chips']=value
            dqn_comparison[f'dqn_minus_{other}_ci95_low']=low
            dqn_comparison[f'dqn_minus_{other}_ci95_high']=high
        dqn_comparisons.append(dqn_comparison)
    outputs=[('hands.csv',rows),('summary.csv',summaries),('paired_comparison.csv',comparisons),
             ('mcts_comparison.csv',mcts_comparisons),('dqn_comparison.csv',dqn_comparisons),
             ('decisions.csv',decision_rows)]
    for filename,data in outputs:
        with (out/filename).open('w',newline='') as f:
            if data:
                writer=csv.DictWriter(f,fieldnames=list(data[0])); writer.writeheader();writer.writerows(data)
    from poker.cards import _evaluator
    (out/'config.json').write_text(json.dumps({'pairs':pairs,'hands_per_matchup':2*pairs,'samples':samples,
        'mcts_iterations':mcts_iterations,'mcts_belief_samples':mcts_belief_samples,'seed':seed,
        'dqn_train_pairs':dqn_train_pairs,'dqn_evaluation_epsilon':0.0,
        'opponents':list(opponents),'start_stack':env.start_stack,'small_blind':env.sb,'big_blind':env.bb,'max_raises':env.max_raises,
        'evaluator':'treys' if _evaluator is not None else 'builtin','ci':'normal approximation over deal pairs'},indent=2)+'\n')
    return summaries, comparisons

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pairs',type=int,default=100);p.add_argument('--samples',type=int,default=100)
    p.add_argument('--seed',type=int,default=2026);p.add_argument('--output',default='results')
    p.add_argument('--mcts-iterations',type=int,default=250)
    p.add_argument('--mcts-belief-samples',type=int,default=4)
    p.add_argument('--dqn-train-pairs',type=int,default=1000)
    p.add_argument('--opponents',nargs='+',choices=OPPONENTS,default=OPPONENTS)
    a=p.parse_args();run(a.pairs,a.samples,a.seed,a.output,a.opponents,
                          a.mcts_iterations,a.mcts_belief_samples,a.dqn_train_pairs)
