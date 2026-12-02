"""Print results and optionally create plots if matplotlib is installed."""
import argparse,csv
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',default='results');p.add_argument('--plot',action='store_true');a=p.parse_args()
    path=Path(a.input)
    with (path/'summary.csv').open() as f: rows=list(csv.DictReader(f))
    with (path/'paired_comparison.csv').open() as f: comparisons=list(csv.DictReader(f))
    print('Agent performance (chips/hand, win rate, milliseconds/decision)')
    for r in rows: print(f'{r["opponent"]:10} {r["agent"]:12} {float(r["mean_chips"]):+8.3f} {float(r["win_rate"]):7.1%} {float(r["ms_per_decision"]):9.2f}')
    print('\nPaired Bayesian - uniform MC chip difference (approximate 95% CI)')
    for r in comparisons: print(r['opponent'],r['bayesian_minus_uniform_chips'],f'[{r["ci95_low"]}, {r["ci95_high"]}]')
    if a.plot:
        import matplotlib.pyplot as plt
        styles=list(dict.fromkeys(r['opponent'] for r in rows)); agents=list(dict.fromkeys(r['agent'] for r in rows))
        fig,ax=plt.subplots(figsize=(9,5)); width=.25
        for j,agent in enumerate(agents):
            rs=[next(r for r in rows if r['opponent']==s and r['agent']==agent) for s in styles]
            means=[float(r['mean_chips']) for r in rs]; err=[float(r['ci95_high'])-m if r['ci95_high'] else 0 for r,m in zip(rs,means)]
            ax.bar([i+(j-1)*width for i in range(len(styles))],means,width,label=agent,yerr=err,capsize=3)
        ax.set_xticks(range(len(styles)),styles);ax.axhline(0,color='gray',lw=1);ax.set_ylabel('Mean net chips per hand');ax.legend();fig.tight_layout();fig.savefig(path/'performance.png',dpi=160);plt.close(fig)
        fig,ax=plt.subplots(figsize=(8,4)); means=[float(r['bayesian_minus_uniform_chips']) for r in comparisons]
        errors=[float(r['ci95_high'])-m if r['ci95_high'] else 0 for r,m in zip(comparisons,means)]
        ax.errorbar(range(len(comparisons)),means,yerr=errors,fmt='o',capsize=5);ax.axhline(0,color='gray',lw=1);ax.set_xticks(range(len(comparisons)),[r['opponent'] for r in comparisons]);ax.set_ylabel('Bayesian − uniform MC (chips/hand)');fig.tight_layout();fig.savefig(path/'paired_difference.png',dpi=160);plt.close(fig)
if __name__=='__main__':main()
