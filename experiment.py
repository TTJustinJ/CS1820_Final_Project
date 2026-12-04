import argparse
import csv
import json
import math
import random
import statistics
from pathlib import Path

from poker.agents import STYLES, BaselineAgent, BayesianAgent, MonteCarloAgent, RuleOpponent
from poker.cards import evaluator
from poker.dqn import DQNAgent
from poker.environment import PokerEnv
from poker.mcts import MCTSAgent

AGENTS = ('baseline', 'uniform_mc', 'bayesian_mc', 'mcts', 'dqn')


def mean_ci(values):
    mean = statistics.mean(values)
    if len(values) < 2:
        return mean, None, None
    margin = 1.96 * statistics.stdev(values) / math.sqrt(len(values))
    return mean, mean - margin, mean + margin


def play(env, agent, style, seat, deal_seed, opponent_seed):
    opponent = RuleOpponent(seed=opponent_seed + seat, style=style)
    players = [agent, opponent] if seat == 0 else [opponent, agent]
    return env.play(players, seed=deal_seed, button=0)


def train_dqn(env, style, pairs, agent_seed, train_seed):
    agent = DQNAgent(seed=agent_seed)
    rng = random.Random(train_seed)
    for _ in range(pairs):
        deal_seed = rng.randrange(2**32)
        opponent_seed = rng.randrange(2**32)
        for seat in (0, 1):
            agent.finish_hand(play(env, agent, style, seat, deal_seed, opponent_seed).net[seat])
    agent.set_training(False, epsilon=0.0)
    return agent


def make_agent(name, seed, style, samples, mcts_iterations, mcts_belief_samples):
    if name == 'baseline':
        return BaselineAgent(seed=seed)
    if name == 'uniform_mc':
        return MonteCarloAgent(seed=seed, samples=samples)
    if name == 'bayesian_mc':
        return BayesianAgent(seed=seed, samples=samples)
    return MCTSAgent(seed=seed, iterations=mcts_iterations, belief_samples=mcts_belief_samples, opponent_style=style)


def decision_rows(name, style, pair, seat, result, log):
    events = [e for e in result.history if e.seat == seat]
    for i, event in enumerate(events):
        entry = log[i] if i < len(log) else {}
        stats = entry.get('root_stats', {})
        yield {'agent': name, 'opponent': style, 'pair': pair, 'seat': seat, 'decision': i,
               'street': event.street, 'board': json.dumps(list(event.board)),
               'pot': event.pot, 'to_call': event.to_call, 'legal_actions': json.dumps(list(event.legal)),
               'action': event.action,
               'root_action_visits': json.dumps({a: s['visits'] for a, s in stats.items()}),
               'root_action_values': json.dumps({a: round(s['mean_value'], 6) for a, s in stats.items()}),
               'q_values': json.dumps(entry.get('q_values', {}))}


def summarize(name, style, group, paired):
    mean, low, high = mean_ci(paired)
    decisions = sum(r['decisions'] for r in group)
    return {'agent': name, 'opponent': style, 'hands': len(group),
            'mean_chips': mean, 'ci95_low': low, 'ci95_high': high,
            'win_rate': statistics.mean(r['win'] for r in group),
            'tie_rate': statistics.mean(r['tie'] for r in group),
            'showdown_rate': statistics.mean(r['showdown'] for r in group),
            'ms_per_decision': 1000 * sum(r['agent_seconds'] for r in group) / decisions if decisions else 0}


def differences(paired, style, agent, others, pairs):
    row = {'opponent': style, 'pairs': pairs}
    for other in others:
        mean, low, high = mean_ci([a - b for a, b in zip(paired[agent, style], paired[other, style])])
        row[f'{agent}_minus_{other}_chips'] = mean
        row[f'{agent}_minus_{other}_ci95_low'] = low
        row[f'{agent}_minus_{other}_ci95_high'] = high
    return row


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def run(pairs=100, samples=100, seed=2026, output='results', opponents=STYLES,
        mcts_iterations=250, mcts_belief_samples=4, dqn_train_pairs=1000):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    env = PokerEnv()
    rng = random.Random(seed)
    seeds = [(rng.randrange(2**32), rng.randrange(2**32), rng.randrange(2**32)) for _ in range(pairs)]
    hands, decisions, summaries, paired = [], [], [], {}
    comparisons, mcts_comparisons, dqn_comparisons = [], [], []

    for style in opponents:
        style_index = STYLES.index(style)
        dqn = train_dqn(env, style, dqn_train_pairs, seed + 10000 + style_index, seed + 20000 + style_index)
        for name in AGENTS:
            group = []
            for pair, (deal_seed, agent_seed, opponent_seed) in enumerate(seeds):
                for seat in (0, 1):
                    if name == 'dqn':
                        agent = dqn
                    else:
                        agent = make_agent(name, agent_seed + seat, style, samples, mcts_iterations, mcts_belief_samples)
                    result = play(env, agent, style, seat, deal_seed, opponent_seed)
                    row = {'agent': name, 'opponent': style, 'pair': pair, 'seat': seat, 'deal_seed': deal_seed,
                           'net_chips': result.net[seat], 'win': int(result.winner == seat),
                           'tie': int(result.winner is None), 'showdown': int(result.showdown),
                           'agent_seconds': result.decision_seconds[seat], 'decisions': result.decisions[seat]}
                    group.append(row)
                    if name == 'dqn':
                        agent.finish_hand(result.net[seat])
                    decisions.extend(decision_rows(name, style, pair, seat, result, getattr(agent, 'decision_log', [])))
            hands.extend(group)
            paired[name, style] = [(group[2 * i]['net_chips'] + group[2 * i + 1]['net_chips']) / 2 for i in range(pairs)]
            summaries.append(summarize(name, style, group, paired[name, style]))
            print(f'{style:10s} {name:12s} chips/hand={summaries[-1]["mean_chips"]:+.3f} '
                  f'win={summaries[-1]["win_rate"]:.1%}', flush=True)

        mean, low, high = mean_ci([b - u for b, u in zip(paired['bayesian_mc', style], paired['uniform_mc', style])])
        comparisons.append({'opponent': style, 'pairs': pairs, 'bayesian_minus_uniform_chips': mean,
                            'ci95_low': low, 'ci95_high': high})
        mcts_comparisons.append(differences(paired, style, 'mcts', AGENTS[:3], pairs))
        dqn_comparisons.append(differences(paired, style, 'dqn', AGENTS[:4], pairs))

    write_csv(out / 'hands.csv', hands)
    write_csv(out / 'summary.csv', summaries)
    write_csv(out / 'paired_comparison.csv', comparisons)
    write_csv(out / 'mcts_comparison.csv', mcts_comparisons)
    write_csv(out / 'dqn_comparison.csv', dqn_comparisons)
    write_csv(out / 'decisions.csv', decisions)
    config = {'pairs': pairs, 'hands_per_matchup': 2 * pairs, 'samples': samples,
              'mcts_iterations': mcts_iterations, 'mcts_belief_samples': mcts_belief_samples, 'seed': seed,
              'dqn_train_pairs': dqn_train_pairs, 'dqn_evaluation_epsilon': 0.0,
              'opponents': list(opponents), 'start_stack': env.start_stack, 'small_blind': env.sb,
              'big_blind': env.bb, 'max_raises': env.max_raises,
              'evaluator': 'treys' if evaluator is not None else 'builtin',
              'ci': 'normal approximation over deal pairs'}
    (out / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    return summaries, comparisons


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pairs', type=int, default=100)
    parser.add_argument('--samples', type=int, default=100)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--output', default='results')
    parser.add_argument('--mcts-iterations', type=int, default=250)
    parser.add_argument('--mcts-belief-samples', type=int, default=4)
    parser.add_argument('--dqn-train-pairs', type=int, default=1000)
    parser.add_argument('--opponents', nargs='+', choices=STYLES, default=STYLES)
    args = parser.parse_args()
    run(args.pairs, args.samples, args.seed, args.output, args.opponents,
        args.mcts_iterations, args.mcts_belief_samples, args.dqn_train_pairs)
