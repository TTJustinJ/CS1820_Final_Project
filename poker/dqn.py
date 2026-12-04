import copy
import math
from collections import deque

from .agents import Agent
from .cards import DECK
from .environment import CALL, CHECK, FOLD, RAISE

ACTIONS = (FOLD, CHECK, CALL, RAISE)
ACTION_INDEX = {action: i for i, action in enumerate(ACTIONS)}


def encode_view(view):
    features = [1.0 if c in view.hole else 0.0 for c in DECK]
    features += [1.0 if c in view.board else 0.0 for c in DECK]
    features += [1.0 if view.street == i else 0.0 for i in range(4)]
    features += [min(view.pot, 200) / 200.0,
                 view.stack / 100.0,
                 view.opponent_stack / 100.0,
                 min(view.to_call, 100) / 100.0,
                 min(view.raise_cost, 100) / 100.0,
                 min(view.raise_increment, 20) / 20.0,
                 view.button]
    features += [1.0 if a in view.legal else 0.0 for a in ACTIONS]
    return tuple(features)


class Network:
    def __init__(self, input_size, hidden_size, output_size, rng):
        self.w1 = [[rng.uniform(-.08, .08) for _ in range(input_size)] for _ in range(hidden_size)]
        self.b1 = [0.0] * hidden_size
        self.w2 = [[rng.uniform(-.08, .08) for _ in range(hidden_size)] for _ in range(output_size)]
        self.b2 = [0.0] * output_size

    def hidden(self, x):
        return [math.tanh(sum(w * v for w, v in zip(row, x)) + b) for row, b in zip(self.w1, self.b1)]

    def predict(self, x):
        hidden = self.hidden(x)
        return [sum(w * h for w, h in zip(row, hidden)) + b for row, b in zip(self.w2, self.b2)]

    def train(self, x, action, target, learning_rate):
        hidden = self.hidden(x)
        output = sum(w * h for w, h in zip(self.w2[action], hidden)) + self.b2[action]
        grad_out = 2.0 * (output - target)
        old_row = self.w2[action][:]
        for j, h in enumerate(hidden):
            self.w2[action][j] -= learning_rate * grad_out * h
        self.b2[action] -= learning_rate * grad_out
        for j, h in enumerate(hidden):
            grad_hidden = grad_out * old_row[j] * (1.0 - h * h)
            for k, value in enumerate(x):
                self.w1[j][k] -= learning_rate * grad_hidden * value
            self.b1[j] -= learning_rate * grad_hidden


class DQNAgent(Agent):
    def __init__(self, seed=0, hidden_size=48, replay_size=5000, batch_size=32,
                 gamma=.95, learning_rate=.003, epsilon=1.0, epsilon_min=.05,
                 epsilon_decay=.995, target_update=100, training=True):
        super().__init__(seed)
        self.hidden_size = hidden_size
        self.batch_size = batch_size
        self.gamma = gamma
        self.learning_rate = learning_rate
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.target_update = target_update
        self.training = training
        self.online = None
        self.target = None
        self.replay = deque(maxlen=replay_size)
        self.training_steps = 0
        self.pending = None
        self.decision_log = []

    def reset(self, hole, seat):
        super().reset(hole, seat)
        self.pending = None
        self.decision_log = []

    def learn(self):
        if len(self.replay) < self.batch_size:
            return
        for state, action, reward, next_state, next_legal, done in self.rng.sample(list(self.replay), self.batch_size):
            target = reward
            if not done:
                q = self.target.predict(next_state)
                target += self.gamma * max(q[ACTION_INDEX[a]] for a in next_legal)
            self.online.train(state, action, target, self.learning_rate)
            self.training_steps += 1
        if self.training_steps % self.target_update == 0:
            self.target = copy.deepcopy(self.online)

    def act(self, view):
        state = encode_view(view)
        if self.online is None:
            self.online = Network(len(state), self.hidden_size, len(ACTIONS), self.rng)
            self.target = copy.deepcopy(self.online)
        if self.pending is not None:
            self.replay.append((*self.pending, 0.0, state, view.legal, False))
            self.learn()

        q = self.online.predict(state)
        if self.rng.random() < self.epsilon:
            action = self.rng.choice(view.legal)
        else:
            action = max(view.legal, key=lambda a: q[ACTION_INDEX[a]])
        self.pending = (state, ACTION_INDEX[action])
        if self.training:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self.decision_log.append({'selected_action': action,
                                  'q_values': {a: round(q[ACTION_INDEX[a]], 6) for a in view.legal}})
        return action

    def finish_hand(self, reward):
        if self.training and self.pending is not None:
            self.replay.append((*self.pending, float(reward), None, (), True))
            self.learn()
        self.pending = None

    def set_training(self, training, epsilon=None):
        self.training = training
        if epsilon is not None:
            self.epsilon = epsilon
