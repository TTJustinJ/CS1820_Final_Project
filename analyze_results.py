import argparse
import csv
from collections import Counter
from pathlib import Path


def read_csv(path):
    if not path.exists():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def error_bar(row, mean):
    return float(row['ci95_high']) - mean if row['ci95_high'] else 0


def print_differences(rows, agent, others):
    for r in rows:
        parts = []
        for other in others:
            key = f'{agent}_minus_{other}'
            parts.append(f'{agent.upper()}-{other}={float(r[key + "_chips"]):+.3f} '
                         f'[{float(r[key + "_ci95_low"]):+.3f}, {float(r[key + "_ci95_high"]):+.3f}]')
        print(r['opponent'], '; '.join(parts))


def plot(path, summary, comparisons):
    import matplotlib.pyplot as plt

    styles = list(dict.fromkeys(r['opponent'] for r in summary))
    agents = list(dict.fromkeys(r['agent'] for r in summary))
    width = .8 / len(agents)
    fig, ax = plt.subplots(figsize=(9, 5))
    for j, agent in enumerate(agents):
        rows = [next(r for r in summary if r['opponent'] == s and r['agent'] == agent) for s in styles]
        means = [float(r['mean_chips']) for r in rows]
        errors = [error_bar(r, m) for r, m in zip(rows, means)]
        offset = (j - (len(agents) - 1) / 2) * width
        ax.bar([i + offset for i in range(len(styles))], means, width, label=agent, yerr=errors, capsize=3)
    ax.set_xticks(range(len(styles)), styles)
    ax.axhline(0, color='gray', lw=1)
    ax.set_ylabel('Mean net chips per hand')
    ax.legend()
    fig.tight_layout()
    fig.savefig(path / 'performance.png', dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    means = [float(r['bayesian_minus_uniform_chips']) for r in comparisons]
    errors = [error_bar(r, m) for r, m in zip(comparisons, means)]
    ax.errorbar(range(len(comparisons)), means, yerr=errors, fmt='o', capsize=5)
    ax.axhline(0, color='gray', lw=1)
    ax.set_xticks(range(len(comparisons)), [r['opponent'] for r in comparisons])
    ax.set_ylabel('Bayesian − uniform MC (chips/hand)')
    fig.tight_layout()
    fig.savefig(path / 'paired_difference.png', dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='results')
    parser.add_argument('--plot', action='store_true')
    args = parser.parse_args()
    path = Path(args.input)
    summary = read_csv(path / 'summary.csv')
    comparisons = read_csv(path / 'paired_comparison.csv')
    mcts = read_csv(path / 'mcts_comparison.csv')
    dqn = read_csv(path / 'dqn_comparison.csv')
    decisions = read_csv(path / 'decisions.csv')

    print('Agent performance (chips/hand, win rate, milliseconds/decision)')
    for r in summary:
        print(f'{r["opponent"]:10} {r["agent"]:12} {float(r["mean_chips"]):+8.3f} '
              f'{float(r["win_rate"]):7.1%} {float(r["ms_per_decision"]):9.2f}')

    print('\nPaired Bayesian - uniform MC chip difference (approximate 95% CI)')
    for r in comparisons:
        print(r['opponent'], r['bayesian_minus_uniform_chips'], f'[{r["ci95_low"]}, {r["ci95_high"]}]')

    if mcts:
        print('\nPaired MCTS chip differences (approximate 95% CI)')
        print_differences(mcts, 'mcts', ('baseline', 'uniform_mc', 'bayesian_mc'))
    if dqn:
        print('\nPaired DQN chip differences (approximate 95% CI)')
        print_differences(dqn, 'dqn', ('baseline', 'uniform_mc', 'bayesian_mc', 'mcts'))

    if decisions:
        print('\nAction distribution by agent and opponent')
        counts = {}
        for d in decisions:
            counts.setdefault((d['agent'], d['opponent']), Counter())[d['action']] += 1
        for (agent, opponent), actions in sorted(counts.items()):
            total = sum(actions.values())
            rates = ' '.join(f'{a}={n / total:.1%}' for a, n in sorted(actions.items()))
            print(f'{opponent:10} {agent:12} {rates}')

    if args.plot:
        plot(path, summary, comparisons)


if __name__ == '__main__':
    main()
