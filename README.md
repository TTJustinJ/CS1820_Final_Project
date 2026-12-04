# Heads-up Texas Hold’em with Bayesian opponent modeling

CS1820 final project by Justin Jiao, Bowen Yang, and Tinaye Ngorima.

Can a poker agent earn more chips by using its opponent’s bets to infer which cards they hold? We compare three agents on the same deals. The baseline uses a hand-strength heuristic. The two Monte Carlo agents estimate showdown equity by sampling possible hands and boards. One samples opponent hands uniformly. The other gives more weight to hands that would make the opponent’s observed actions more likely.

Slides: [poker-bot-slides.pdf](poker-bot-slides.pdf)
