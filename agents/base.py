import numpy as np

class Agent:
    def __init__(self, nS=50, nA=4, gamma=0.95, eps=0.1, seed=None):
        self.nS, self.nA, self.gamma, self.eps = nS, nA, gamma, eps
        self.rng = np.random.default_rng(seed)
        self.Q = np.zeros((nS, nA))
        self.n_updates = 0

    def act(self, s, eps=None):
        eps = self.eps if eps is None else eps
        if self.rng.random() < eps:
            return int(self.rng.integers(self.nA))

        cell, has_key = s
        state = (cell + 25) if has_key else cell
        q = self.Q[state]
        return int(self.rng.choice(np.flatnonzero(q == q.max())))

    def update(self):
        raise NotImplementedError
