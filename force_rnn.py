"""FORCE-trained RNN (Recursive Least Squares on the output weights)."""

import numpy as np
from rnn import RateRNN


class ForceRNN(RateRNN):
    """RNN whose output weights are trained with the FORCE / RLS rule.

    Update equations (applied every dt):
        e_(t)  = w_out(old)^T r(t)  -  f(t)
        P(t)   = P(t-dt) - P(t-dt) r r^T P(t-dt) / (1 + r^T P(t-dt) r)
        w(t)   = w(t-dt) - e_(t) * P(t) r(t)

    P is initialised as (1/alpha) * I.
    """

    def __init__(self, N=500, tau=100.0, dt=10.0, g=1.2, alpha=10.0):
        super().__init__(N=N, tau=tau, dt=dt, g=g)
        self.alpha = alpha
        self.P = np.eye(N) / alpha

    def train_step(self, r: np.ndarray, target: float) -> float:
        # Pre-update error
        e_minus = float(self.w_out @ r - target)

        # RLS update of the inverse correlation matrix P
        Pr = self.P @ r
        self.P -= np.outer(Pr, Pr) / (1.0 + r @ Pr)

        # Weight update (uses the *new* P)
        self.w_out -= e_minus * (self.P @ r)

        return e_minus

    def copy_weights_to(self, other):
        super().copy_weights_to(other)
        if isinstance(other, ForceRNN):
            other.P = self.P.copy()
