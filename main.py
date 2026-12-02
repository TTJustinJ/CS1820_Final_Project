from poker.environment import PokerEnv
from poker.agents import BayesianAgent, RuleOpponent
from poker.cards import label

if __name__=='__main__':
    result=PokerEnv().play([BayesianAgent(samples=100),RuleOpponent(style='aggressive')],seed=42)
    for e in result.history:
        print(f'Player {e.seat} | street {e.street} | pot {e.pot} | {e.action}')
    print('Board:', ' '.join(map(label,result.board)))
    print('Net chips:',result.net)
