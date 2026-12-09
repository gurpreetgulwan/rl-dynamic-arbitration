import numpy as np
from .base import Agent

class Qlearning(Agent):
    def __init__(self, nS, nA, gamma=0.95, eps=0.1, seed=None, alpha=0.1):
        super().__init__(nS, nA, gamma, eps, seed)
        self.alpha = alpha

    def update(self, s, a, r, ns, done):
        cell, has_key = s
        state = (cell + 25) if has_key else cell

        cell, has_key = ns
        next_state = (cell + 25) if has_key else cell

        next_val = 0.0 if done else float(self.Q[next_state].max())
        target = r + self.gamma * next_val
        error = target - self.Q[state,a]
        self.Q[state,a] += self.alpha * error
        self.n_updates += 1
