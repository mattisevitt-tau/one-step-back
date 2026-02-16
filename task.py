"""Simple Memory Task — data generation.

Each trial consists of:
  • A box-car input pulse of 500 ms with amplitude drawn from {1, 2}.
  • A silent delay drawn uniformly from [0.5, 6] s.
  • A flat target equal to the pulse amplitude for the *entire* trial.
"""

import numpy as np


def generate_trial(dt: float = 10.0, pulse_duration: float = 500.0):
    """Return (u_seq, f_seq, amplitude) for one trial.

    Parameters
    ----------
    dt : float
        Simulation time step in ms.
    pulse_duration : float
        Duration of the input pulse in ms.

    Returns
    -------
    u_seq     : ndarray  – input at each time step
    f_seq     : ndarray  – target at each time step
    amplitude : float    – stimulus amplitude used for this trial
    """
    amplitude = np.random.uniform(1.0, 5.0)
    delay_ms = np.random.uniform(500.0, 6000.0)

    n_steps = int(round((pulse_duration + delay_ms) / dt))
    n_pulse = int(round(pulse_duration / dt))

    u_seq = np.zeros(n_steps)
    u_seq[:n_pulse] = amplitude

    f_seq = np.full(n_steps, amplitude)

    return u_seq, f_seq, amplitude
