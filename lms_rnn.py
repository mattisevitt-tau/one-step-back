"""LMS-trained RNN (Least Mean Squares / simple gradient descent)."""

import numpy as np
from rnn import RateRNN


class LmsRNN(RateRNN):
    """RNN whose output weights are trained with the LMS rule.

    Update equation (applied every dt):
        e_(t) = w_out(old)^T r(t)  -  f(t)
        w(t)  = w(t-dt)  -  eta * e_(t) * r(t)
    """

    def __init__(self, N=500, tau=100.0, dt=10.0, g=1.2, eta=1e-4):
        super().__init__(N=N, tau=tau, dt=dt, g=g)
        self.eta = eta

    def train_step(self, r: np.ndarray, target: float) -> float:
        e_minus = float(self.w_out @ r - target)
        self.w_out -= self.eta * e_minus * r
        return e_minus
