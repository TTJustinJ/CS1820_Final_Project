from poker.agents import BayesianAgent, RuleOpponent
from poker.cards import label
from poker.environment import PokerEnv

if __name__ == '__main__':
    result = PokerEnv().play([BayesianAgent(samples=100), RuleOpponent(style='aggressive')], seed=42)
    for event in result.history:
        print(f'Player {event.seat} | street {event.street} | pot {event.pot} | {event.action}')
    print('Board:', ' '.join(map(label, result.board)))
    print('Net chips:', result.net)
