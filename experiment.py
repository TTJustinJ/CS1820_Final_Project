"""Paired-deal evaluation: identical decks, both seats, fixed opponent style and seeds."""
import argparse
import csv
import json
import math
import random
import statistics
from pathlib import Path
from poker.agents import BaselineAgent, MonteCarloAgent, BayesianAgent, RuleOpponent
from poker.environment import PokerEnv

AGENTS={'baseline':BaselineAgent,'uniform_mc':MonteCarloAgent,'bayesian_mc':BayesianAgent}
OPPONENTS=('random','tight','balanced','aggressive')

def mean_ci(values):
    m=statistics.mean(values)
    # Approximate normal CI with independent deal pairs as units, not individual seats.
    margin=1.96*statistics.stdev(values)/math.sqrt(len(values)) if len(values)>1 else None
    return m, m-margin if margin is not None else None, m+margin if margin is not None else None

def run(pairs=100,samples=100,seed=2026,output='results',opponents=OPPONENTS):
    if pairs<1 or samples<1: raise ValueError('positive pairs and samples required')
    out=Path(output); out.mkdir(parents=True,exist_ok=True)
    env=PokerEnv(); rows=[]; summaries=[]; comparisons=[]
    rng=random.Random(seed)
    seeds=[(rng.randrange(2**32),rng.randrange(2**32),rng.randrange(2**32)) for _ in range(pairs)]
    for style in opponents:
        for name,cls in AGENTS.items():
            group=[]
            for i,(deal_seed,agent_seed,opp_seed) in enumerate(seeds):
                for seat in (0,1):
                    # Same deck and button, focal agent takes each seat once.
                    agent=cls(seed=agent_seed+seat,**({'samples':samples} if name!='baseline' else {}))
                    opp=RuleOpponent(seed=opp_seed+seat,style=style)
                    players=[agent,opp] if seat==0 else [opp,agent]
                    res=env.play(players,seed=deal_seed,button=0)
                    row={'agent':name,'opponent':style,'pair':i,'seat':seat,'deal_seed':deal_seed,
                         'net_chips':res.net[seat],'win':int(res.winner==seat),'tie':int(res.winner is None),
                         'showdown':int(res.showdown),'agent_seconds':res.decision_seconds[seat],
                         'decisions':res.decisions[seat]}
                    rows.append(row); group.append(row)
            paired=[(group[2*i]['net_chips']+group[2*i+1]['net_chips'])/2 for i in range(pairs)]
            m,lo,hi=mean_ci(paired)
            summaries.append({'agent':name,'opponent':style,'hands':len(group),'mean_chips':m,'ci95_low':lo,'ci95_high':hi,
                              'win_rate':statistics.mean(r['win'] for r in group),'tie_rate':statistics.mean(r['tie'] for r in group),
                              'showdown_rate':statistics.mean(r['showdown'] for r in group),
                              'ms_per_decision':1000*sum(r['agent_seconds'] for r in group)/sum(r['decisions'] for r in group)})
            print(f'{style:10s} {name:12s} chips/hand={m:+.3f} win={summaries[-1]["win_rate"]:.1%}',flush=True)
        uniform=[r['net_chips'] for r in rows if r['opponent']==style and r['agent']=='uniform_mc']
        bayes=[r['net_chips'] for r in rows if r['opponent']==style and r['agent']=='bayesian_mc']
        delta=[sum(bayes[2*i:2*i+2])/2-sum(uniform[2*i:2*i+2])/2 for i in range(pairs)]
        m,lo,hi=mean_ci(delta)
        comparisons.append({'opponent':style,'pairs':pairs,'bayesian_minus_uniform_chips':m,'ci95_low':lo,'ci95_high':hi})
    for filename,data in [('hands.csv',rows),('summary.csv',summaries),('paired_comparison.csv',comparisons)]:
        with (out/filename).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0])); writer.writeheader();writer.writerows(data)
    from poker.cards import _evaluator
    (out/'config.json').write_text(json.dumps({'pairs':pairs,'hands_per_matchup':2*pairs,'samples':samples,'seed':seed,
        'opponents':list(opponents),'start_stack':env.start_stack,'small_blind':env.sb,'big_blind':env.bb,'max_raises':env.max_raises,
        'evaluator':'treys' if _evaluator is not None else 'builtin','ci':'normal approximation over deal pairs'},indent=2)+'\n')
    return summaries, comparisons

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pairs',type=int,default=100);p.add_argument('--samples',type=int,default=100)
    p.add_argument('--seed',type=int,default=2026);p.add_argument('--output',default='results')
    p.add_argument('--opponents',nargs='+',choices=OPPONENTS,default=OPPONENTS)
    a=p.parse_args();run(a.pairs,a.samples,a.seed,a.output,a.opponents)
