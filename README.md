# Heads-up Texas Hold’em with Bayesian opponent modeling

CS1820 final project by Justin Jiao, Bowen Yang, and Tinaye Ngorima.

Can a poker agent earn more chips by using its opponent’s bets to infer which cards they hold? We compare three agents on the same deals. The baseline uses a hand-strength heuristic. The two Monte Carlo agents estimate showdown equity by sampling possible hands and boards. One samples opponent hands uniformly. The other gives more weight to hands that would make the opponent’s observed actions more likely.

## Run the project

The repository also includes an Information-Set Monte Carlo Tree Search (ISMCTS) agent and a dependency-free Deep Q-Network (DQN) agent. ISMCTS shares tree statistics across sampled opponent hands while keeping public observations separate. Its search budget is controlled separately:

```bash
python experiment.py --pairs 12 --samples 50 --mcts-iterations 1000 --mcts-belief-samples 8 --output results/replay
```

The DQN trains on separate deals before evaluation. Set the training budget with `--dqn-train-pairs` (default 1000); evaluation uses a frozen greedy policy with epsilon 0.

Use Python 3.10 or later. The demo and experiments run with the built-in hand evaluator. The development requirements install pytest and Treys, an optional faster evaluator.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest -q
python main.py
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`.

## Reproduce the pilot

```bash
python experiment.py --pairs 12 --samples 50 --seed 2026 --output results/replay
python analyze_results.py --input results/replay
```

The original run in [results/pilot](results/pilot) used the built-in evaluator. Each agent plays 12 deals in both seats against each of four opponents, for 288 hands overall. The agents share deal seeds and use separate random streams for decisions. The output includes individual hands, summary metrics, paired differences, and settings. To recreate the figures, install Matplotlib and add `--plot` to the analysis command.

| Opponent | Bayesian minus uniform MC (chips per hand) | Approx. 95% interval |
| --- | ---: | ---: |
| Random | 0.00 | [0.00, 0.00] |
| Tight | +0.08 | [−0.08, +0.25] |
| Balanced | +0.33 | [−0.32, +0.99] |
| Aggressive | +0.67 | [−0.64, +1.97] |

The largest observed gain was against the aggressive opponent, but its interval includes zero. Against the random opponent, every paired difference was zero in this sample. With only 12 deal pairs per style, the pilot does not establish a reliable advantage. Intervals use seat-averaged differences by deal. The summary CSV also reports win, tie and showdown rates and milliseconds per decision. Timing varies by machine.

## MCTS seat fix (Dec 4)

The ISMCTS search used table seats as search indices. When the agent sat in seat 1, the search treated the sampled opponent hand as the agent's own cards: it folded aces and raised 7-2 offsuit. The search also let the button act first after the flop. Both are fixed in `poker/mcts.py`, with tests. Results in `results/mcts_comparison*`, `results/mcts_improved`, `results/ismcts_medium` and the MCTS rows of `results/dqn_separated` come from the old search.

[results/mcts_fixed](results/mcts_fixed) reruns the `dqn_separated` settings with the fixed search (100 deal pairs, 100 samples, 250 iterations × 4 belief samples, 1,000 DQN training pairs, built-in evaluator):

```bash
python experiment.py --pairs 100 --samples 100 --mcts-iterations 250 --mcts-belief-samples 4 --dqn-train-pairs 1000 --output results/mcts_fixed
```

| Opponent | Baseline | Uniform MC | Bayesian MC | MCTS (fixed) | DQN |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random | +5.62 | +5.53 | +5.05 | +2.93 | +4.49 |
| Tight | −0.82 | −0.62 | −0.46 | **−0.03** | −0.43 |
| Balanced | −1.02 | −0.91 | −0.49 | **−0.07** | −1.22 |
| Aggressive | −1.26 | −1.56 | −0.88 | **−0.26** | −1.58 |

Mean chips per hand. MCTS now averages +0.52 in seat 0 and +0.77 in seat 1, where the old search had +0.68 and −0.81. It has the best mean against the three rule-based styles. Against them its paired advantage over Bayesian MC (+0.42 to +0.62) has intervals that include zero, and only MCTS − uniform MC against the aggressive opponent (+1.30, [+0.12, +2.47]) excludes zero. Against the random opponent MCTS is still clearly worse than the Monte Carlo agents (−2.12 vs. Bayesian MC, [−3.43, −0.81]). MCTS takes about 250 ms per decision, against about 10 ms for Bayesian MC.

The baseline and Monte Carlo rows match `results/dqn_separated` exactly. The DQN rows match for the tight and balanced opponents but not for random and aggressive, so DQN training is not bit-for-bit reproducible across these two runs; the cause is not yet known. The style index used to seed the DQN now comes from the fixed opponent order, so a run over a subset of opponents trains the same DQN as the full run.

## Game and decision rules

Each hand starts with 100 chips per player and blinds of 1 and 2. Bets increase in steps of 2 before and on the flop, then 4 on the turn and river, with at most two raises per round. Agents see their own cards, the public board and the betting history. At showdown, the best five-card hand wins and ties split the pot.

The Bayesian agent starts with 1,225 equally likely opponent hands. It removes hands that conflict with newly revealed cards. After each opponent action it multiplies each remaining hand’s weight by the likelihood of that action, then normalizes. The likelihood uses hand strength, pot odds and the legal actions. It assumes the same balanced betting style against every opponent.

For each Monte Carlo sample, the agent draws an opponent hand, deals the remaining board without replacement and scores a win as 1 and a tie as 0.5. Both Monte Carlo agents take the legal action with the highest estimated chip return. Calling costs the outstanding bet. Raising assumes a 20% chance the opponent folds and otherwise assumes a call to showdown. This approximation ignores later betting and reraises. The baseline uses the same decision rule with a heuristic strength score.

## Code

- `poker/environment.py` handles betting, public observations and settlement.
- `poker/cards.py` evaluates hands and computes the baseline strength score.
- `poker/model.py` defines the action likelihood and updates the opponent hand distribution.
- `poker/agents.py` implements the agents and four opponent styles.
- `poker/mcts.py` implements Information-Set MCTS over future betting states.
- `poker/dqn.py` implements a small replay-trained DQN over legal poker actions.
- `tests/test_poker.py` covers hand rankings, betting, posterior updates, action values and seeded play.

Experiments also write `decisions.csv` for action-level diagnostics, `mcts_comparison.csv` for paired MCTS-versus-agent differences, and `dqn_comparison.csv` for paired DQN-versus-agent differences with approximate confidence intervals.
