"""Base rate-based Recurrent Neural Network.

Dynamics (forward-Euler integrated each dt):
    tau * dx/dt = -x + J @ r + B * u + w_FB * z
where
    r = tanh(x)   (firing rate)
    z = w_out @ r  (scalar network output)
"""

import numpy as np


class RateRNN:
    """Base RNN that implements the network dynamics only.

    Subclasses add a specific learning rule by overriding ``train_step``.
    """

    def __init__(self, N=500, tau=100.0, dt=10.0, g=1.2):
        self.N = N
        self.tau = tau
        self.dt = dt

        # Recurrent weights: J_ij ~ N(0, g^2 / N)
        self.J = np.random.randn(N, N) * g / np.sqrt(N)

        # Input and feedback weights: Uniform[-1, 1]
        self.B = np.random.uniform(-1, 1, N)
        self.w_FB = np.random.uniform(-1, 1, N)

        # Output (read-out) weights – the only trainable parameters
        self.w_out = np.zeros(N)

        # Hidden state – small random values to break symmetry
        self.x = np.random.randn(N) * 0.1

    # ------------------------------------------------------------------
    # Dynamics
    # ------------------------------------------------------------------

    def step(self, u: float):
        """Advance one dt with external input *u* (scalar).

        The feedback signal ``z`` used inside the dynamics is computed with
        the *current* (pre-update) ``w_out``.

        Returns
        -------
        r : ndarray (N,)  – post-step firing rates  tanh(x_new)
        z : float          – post-step output        w_out @ tanh(x_new)
        """
        r = np.tanh(self.x)
        z = self.w_out @ r

        dxdt = -self.x + self.J @ r + self.B * u + self.w_FB * z
        self.x += (self.dt / self.tau) * dxdt

        r_new = np.tanh(self.x)
        z_new = float(self.w_out @ r_new)
        return r_new, z_new

    # ------------------------------------------------------------------
    # Learning (override in subclasses)
    # ------------------------------------------------------------------

    def train_step(self, r: np.ndarray, target: float) -> float:
        """Update ``w_out`` given the current firing rates and target.

        Returns the *pre-update* error  e = w_out^T r - target.
        Base class is a no-op (useful for test / free-running mode).
        """
        return float(self.w_out @ r - target)

    # ------------------------------------------------------------------
    # Open-loop analysis & q metric
    # ------------------------------------------------------------------

    def run_open_loop(self, target_value: float, u: float = 0.0,
                      n_steps: int = 500) -> np.ndarray:
        """Find the open-loop fixed point for a clamped feedback value.

        Instead of closing the loop (z = w_out @ r), the feedback term
        is forced to ``target_value``:

            tau * dx/dt = -x + J phi(x) + B u + w_FB * target_value

        Starting from x = 0, iterate for *n_steps* until the state
        settles to the approximate fixed point x_s.

        Returns
        -------
        x_s : ndarray (N,) – steady-state hidden state
        """
        x = np.zeros(self.N)
        for _ in range(n_steps):
            r = np.tanh(x)
            dxdt = -x + self.J @ r + self.B * u + self.w_FB * target_value
            x += (self.dt / self.tau) * dxdt
        return x

    def calculate_q(self, target_value: float, u: float = 0.0,
                    n_steps: int = 500) -> float:
        """Compute the *q* consistency metric for *target_value*.

        1. Find the open-loop fixed point  x_s.
        2. Reconstruct the output:  z_s = w_out^T phi(x_s).
        3. error_vector = w_FB * (z_s - target_value)
        4. q_s = 0.5 * ||error_vector||^2

        A small *q* means the closed-loop dynamics are self-consistent
        at this target (a stable fixed-point attractor exists).
        """
        x_s = self.run_open_loop(target_value, u=u, n_steps=n_steps)
        z_s = float(self.w_out @ np.tanh(x_s))
        error_scalar = z_s - target_value
        error_vector = self.w_FB * error_scalar
        return 0.5 * float(np.dot(error_vector, error_vector))

    # ------------------------------------------------------------------
    # Serialisation helpers
    # ------------------------------------------------------------------

    def copy_weights_to(self, other: "RateRNN"):
        """Copy J, B, w_FB, w_out and hidden state x into *other*."""
        other.J = self.J.copy()
        other.B = self.B.copy()
        other.w_FB = self.w_FB.copy()
        other.w_out = self.w_out.copy()
        other.x = self.x.copy()
