import numpy as np
from .base import Agent

class ModelBased(Agent):
    def __init__(self, nS, nA, gamma=0.95, eps=0.1, seed=None):
        super().__init__(nS, nA, gamma, eps, seed)
        self.counts = np.zeros((nS, nA, nS))
        self.reward_sum = np.zeros((nS, nA))
        self.cap_hits = 0

    def model(self):
        visits = self.counts.sum(axis=2)
        seen = visits > 0
        P_hat = np.zeros_like(self.counts)
        P_hat[seen] = self.counts[seen] / visits[seen][:, None]
        R_hat = self.reward_sum.copy()
        return P_hat, R_hat, seen

    def plan(self, tol=1e-6, sweeps=1000):
        P_hat, R_hat, seen = self.model()
        for _ in range(sweeps):
            V = self.Q.max(axis=1)
            Q_new = np.where(seen, R_hat + self.gamma * (P_hat @ V), self.Q)
            self.n_updates += int(seen.sum())
            done = np.abs(Q_new - self.Q).max() < tol
            self.Q = Q_new
            if done:
                return
        self.cap_hits += 1
            
    def update(self, s, a, r, ns, done):
        cell, has_key = s
        state = (cell + 25) if has_key else cell

        cell, has_key = ns
        next_state = (cell + 25) if has_key else cell
        
        self.counts[state, a, :] *= 0.995
        self.counts[state, a, next_state] += 1
        self.reward_sum[state, a] += 0.2 * (r - self.reward_sum[state, a])
        self.plan()
