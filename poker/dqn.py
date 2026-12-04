"""A small dependency-free Deep Q-Network agent for the restricted poker game."""
import copy
import math
from collections import deque
from random import Random

from .cards import DECK
from .environment import CALL, CHECK, FOLD, RAISE

ACTION_ORDER = (FOLD, CHECK, CALL, RAISE)
ACTION_INDEX = {action: i for i, action in enumerate(ACTION_ORDER)}


def encode_view(view):
    """Encode the public decision state and the agent's private cards."""
    features = [0.0] * 52
    for card in view.hole:
        features[card] = 1.0
    features.extend(1.0 if card in view.board else 0.0 for card in DECK)
    features.extend(1.0 if view.street == i else 0.0 for i in range(4))
    scale = 100.0
    features.extend((min(view.pot, 200) / 200.0,
                     view.stack / scale,
                     view.opponent_stack / scale,
                     min(view.to_call, 100) / scale,
                     min(view.raise_cost, 100) / scale,
                     min(view.raise_increment, 20) / 20.0,
                     view.button))
    features.extend(1.0 if action in view.legal else 0.0 for action in ACTION_ORDER)
    return tuple(features)


class _Network:
    def __init__(self, input_size, hidden_size, output_size, rng):
        self.rng = rng
        self.w1 = [[rng.uniform(-.08, .08) for _ in range(input_size)] for _ in range(hidden_size)]
        self.b1 = [0.0] * hidden_size
        self.w2 = [[rng.uniform(-.08, .08) for _ in range(hidden_size)] for _ in range(output_size)]
        self.b2 = [0.0] * output_size

    def predict(self, x):
        hidden = [math.tanh(sum(w*v for w, v in zip(row, x)) + b)
                  for row, b in zip(self.w1, self.b1)]
        output = [sum(w*h for w, h in zip(row, hidden)) + b
                  for row, b in zip(self.w2, self.b2)]
        return output

    def train(self, x, action, target, learning_rate):
        hidden = [math.tanh(sum(w*v for w, v in zip(row, x)) + b)
                  for row, b in zip(self.w1, self.b1)]
        output = [sum(w*h for w, h in zip(row, hidden)) + b
                  for row, b in zip(self.w2, self.b2)]
        error = output[action] - target
        grad_out = 2.0 * error
        old_row = self.w2[action][:]
        for j in range(len(hidden)):
            self.w2[action][j] -= learning_rate * grad_out * hidden[j]
        self.b2[action] -= learning_rate * grad_out
        for j, h in enumerate(hidden):
            grad_hidden = grad_out * old_row[j] * (1.0 - h*h)
            for k, value in enumerate(x):
                self.w1[j][k] -= learning_rate * grad_hidden * value
            self.b1[j] -= learning_rate * grad_hidden


class DQNAgent:
    """Online DQN agent with replay and a periodically copied target network."""
    def __init__(self, seed=0, hidden_size=48, replay_size=5000, batch_size=32,
                 gamma=.95, learning_rate=.003, epsilon=1.0, epsilon_min=.05,
                 epsilon_decay=.995, target_update=100, training=True):
        if hidden_size < 1 or replay_size < 1 or batch_size < 1 or not 0 < gamma <= 1:
            raise ValueError('invalid DQN parameters')
        self.rng = Random(seed)
        self.hidden_size=hidden_size; self.batch_size=batch_size; self.gamma=gamma
        self.learning_rate=learning_rate; self.epsilon=epsilon; self.epsilon_min=epsilon_min
        self.epsilon_decay=epsilon_decay; self.target_update=target_update
        self.training=training
        self.online=None; self.target=None; self.replay=deque(maxlen=replay_size)
        self.steps=0; self.training_steps=0; self.decision_log=[]; self._pending=None

    def _ensure_network(self, input_size):
        if self.online is None:
            self.online=_Network(input_size,self.hidden_size,len(ACTION_ORDER),self.rng)
            self.target=copy.deepcopy(self.online)

    def reset(self, hole, seat):
        self.hole=hole; self.seat=seat; self._pending=None; self.decision_log=[]

    def new_board(self, board):
        pass

    def observe(self, event):
        pass

    def _remember(self, state, action, reward, next_state, next_legal, done):
        self.replay.append((state,action,reward,next_state,next_legal,done))

    def _learn(self):
        if self.online is None or len(self.replay) < self.batch_size:
            return
        batch=self.rng.sample(list(self.replay),self.batch_size)
        for state,action,reward,next_state,next_legal,done in batch:
            target=reward
            if not done:
                q=self.target.predict(next_state)
                target += self.gamma * max(q[ACTION_INDEX[a]] for a in next_legal)
            self.online.train(state,action,target,self.learning_rate)
            self.training_steps += 1
        if self.training_steps % self.target_update == 0:
            self.target=copy.deepcopy(self.online)

    def act(self, view):
        state=encode_view(view)
        self._ensure_network(len(state))
        if self._pending is not None:
            previous_state,previous_action=self._pending
            self._remember(previous_state,previous_action,0.0,state,view.legal,False)
            self._learn()
        legal=list(view.legal)
        if self.rng.random() < self.epsilon:
            action=self.rng.choice(legal)
        else:
            q=self.online.predict(state)
            action=max(legal,key=lambda a:q[ACTION_INDEX[a]])
        self._pending=(state,ACTION_INDEX[action])
        self.steps += 1
        if self.training:
            self.epsilon=max(self.epsilon_min,self.epsilon*self.epsilon_decay)
        q=self.online.predict(state)
        self.decision_log.append({'selected_action':action,
                                  'q_values':{a:round(q[ACTION_INDEX[a]],6) for a in legal}})
        return action

    def finish_hand(self, reward):
        """Close the final transition using the hand's net chip reward."""
        if self.training and self._pending is not None:
            state,action=self._pending
            self._remember(state,action,float(reward),None,(),True)
            self._learn()
        self._pending=None

    def set_training(self, training, epsilon=None):
        """Switch between learning/exploration and frozen evaluation modes."""
        self.training=training
        if epsilon is not None:
            self.epsilon=epsilon
