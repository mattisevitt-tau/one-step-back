#!/usr/bin/env python3
"""
Replication of the Simple Memory Task from
"One step back, two steps forward: interference and learning in
 recurrent neural networks."

Trains two identical RNNs — one with FORCE (RLS), one with LMS —
then produces four figures:
  • Training comparison   (learning curves + frozen test trials)
  • Figure 2A             (behavioral test with novel amplitudes)
  • Figure 3B             (q vs target value — line-attractor check)
  • Figure 3C             (q heatmap over first 10 training trials)

Usage:
    python main.py
"""

import numpy as np
from time import time as wallclock

from force_rnn import ForceRNN
from lms_rnn import LmsRNN
from task import generate_trial
from plotting import (plot_training_comparison, plot_figure_2a,
                      plot_figure_3b, plot_figure_3c)


# ======================================================================
# Training / testing helpers
# ======================================================================

def run_trials(rnn, n_trials, dt=10.0, training=True,
               record_last=None, verbose=True, label="",
               q_grid=None):
    """Run *n_trials* of the Simple Memory Task.

    Parameters
    ----------
    rnn          : RateRNN (or subclass) instance
    n_trials     : number of trials to run
    dt           : simulation time step (ms)
    training     : if True, call rnn.train_step every dt
    record_last  : how many final trials to record time-series for
                   (default: all)
    verbose      : print progress every 50 trials
    label        : name shown in progress messages
    q_grid       : if given, snapshot rnn.calculate_q(v) for each v
                   after every trial

    Returns
    -------
    dict with keys:
        trial_mse  : (n_trials,) MSE per trial
        amps       : list of amplitudes used per trial
        time       : recorded time points (ms)
        output     : recorded network outputs
        target     : recorded targets
        input      : recorded inputs
        q_snapshots: (n_trials, len(q_grid)) — only if q_grid given
    """
    if record_last is None:
        record_last = n_trials
    record_from = n_trials - record_last

    trial_mse = np.zeros(n_trials)
    amps_used = []
    times, outputs, targets, inputs = [], [], [], []
    q_snapshots = [] if q_grid is not None else None
    cum_time = 0.0

    t0 = wallclock()
    for trial in range(n_trials):
        u_seq, f_seq, amp = generate_trial(dt=dt)
        amps_used.append(amp)
        n_steps = len(u_seq)
        trial_se = 0.0

        for k in range(n_steps):
            r, z = rnn.step(u_seq[k])
            if training:
                rnn.train_step(r, f_seq[k])
            trial_se += (z - f_seq[k]) ** 2

            if trial >= record_from:
                times.append(cum_time)
                outputs.append(z)
                targets.append(f_seq[k])
                inputs.append(u_seq[k])
            cum_time += dt

        trial_mse[trial] = trial_se / n_steps

        if q_grid is not None:
            q_snapshots.append([rnn.calculate_q(v) for v in q_grid])

        if verbose and (trial + 1) % 50 == 0:
            print(f"  {label:>5s} | Trial {trial + 1:3d}/{n_trials}"
                  f" | MSE {trial_mse[trial]:.4f}"
                  f" | {wallclock() - t0:.1f}s")

    result = {
        "trial_mse": trial_mse,
        "amps":   amps_used,
        "time":   np.asarray(times),
        "output": np.asarray(outputs),
        "target": np.asarray(targets),
        "input":  np.asarray(inputs),
    }
    if q_grid is not None:
        result["q_snapshots"] = np.array(q_snapshots)
    return result


def run_test_sequence(rnn, amplitudes, dt=10.0,
                      pulse_duration=500.0, delay_ms=3000.0):
    """Run a fixed sequence of test trials with no weight updates.

    Each trial: pulse of *pulse_duration* ms → silence for *delay_ms*.
    """
    times, outputs, targets, inputs = [], [], [], []
    cum = 0.0
    n_pulse = int(round(pulse_duration / dt))
    n_total = n_pulse + int(round(delay_ms / dt))

    for amp in amplitudes:
        for k in range(n_total):
            u = amp if k < n_pulse else 0.0
            _, z = rnn.step(u)
            times.append(cum)
            outputs.append(z)
            targets.append(amp)
            inputs.append(u)
            cum += dt

    return {
        "time":   np.asarray(times),
        "output": np.asarray(outputs),
        "target": np.asarray(targets),
        "input":  np.asarray(inputs),
    }


# ======================================================================
# Main
# ======================================================================

def main():
    # -- hyper-parameters --------------------------------------------------
    N        = 500
    tau      = 100.0     # ms
    dt       = 10.0      # ms
    g        = 1.2
    alpha    = 10.0
    eta      = 1e-4
    n_train  = 300
    n_test   = 10

    # =====================================================================
    # 1.  Train both networks (300 trials, same sequence)
    # =====================================================================
    np.random.seed(42)
    rnn_force = ForceRNN(N=N, tau=tau, dt=dt, g=g, alpha=alpha)
    rnn_lms   = LmsRNN(N=N, tau=tau, dt=dt, g=g, eta=eta)
    rnn_force.copy_weights_to(rnn_lms)

    print("=" * 60)
    print("  FORCE training  (Recursive Least Squares)")
    print("=" * 60)
    np.random.seed(123)
    force_train = run_trials(rnn_force, n_train, dt=dt,
                             training=True, record_last=15, label="FORCE")

    print()
    print("=" * 60)
    print("  LMS training  (Least Mean Squares)")
    print("=" * 60)
    np.random.seed(123)
    lms_train = run_trials(rnn_lms, n_train, dt=dt,
                           training=True, record_last=15, label="LMS")

    # =====================================================================
    # 2.  Frozen test trials (random task trials, no learning)
    # =====================================================================
    print()
    print("-" * 60)
    print("  Frozen test trials …")
    print("-" * 60)

    np.random.seed(456)
    force_test = run_trials(rnn_force, n_test, dt=dt,
                            training=False, verbose=False)
    np.random.seed(456)
    lms_test = run_trials(rnn_lms, n_test, dt=dt,
                          training=False, verbose=False)

    f_mse = force_test["trial_mse"].mean()
    l_mse = lms_test["trial_mse"].mean()
    print(f"\n  FORCE  test MSE: {f_mse:.4f}")
    print(f"  LMS    test MSE: {l_mse:.4f}")
    print(f"  Ratio  LMS / FORCE: {l_mse / max(f_mse, 1e-12):.1f}x")

    # =====================================================================
    # 3.  Training comparison plot
    # =====================================================================
    print()
    plot_training_comparison(force_train, lms_train, force_test, lms_test)

    # =====================================================================
    # 4.  Figure 2A — behavioral test with novel amplitudes
    # =====================================================================
    print("\n--- Figure 2A: Behavioral Performance ---")
    test_amps = [1.5, 3.0, 4.5, 2.0, 5.0, 1.0, 3.5, 4.0, 2.5]
    force_2a = run_test_sequence(rnn_force, test_amps)
    lms_2a   = run_test_sequence(rnn_lms,   test_amps)
    plot_figure_2a(force_2a, lms_2a)

    # =====================================================================
    # 5.  Figure 3B — q vs target value (line-attractor check)
    # =====================================================================
    print("\n--- Figure 3B: Line-Attractor Check ---")
    values = np.linspace(1, 5, 50)
    print("  Computing q for FORCE …")
    q_force = np.array([rnn_force.calculate_q(v) for v in values])
    print("  Computing q for LMS …")
    q_lms   = np.array([rnn_lms.calculate_q(v) for v in values])
    plot_figure_3b(values, q_force, q_lms)

    # =====================================================================
    # 6.  Figure 3C — q heatmap over first 10 trials (fresh networks)
    # =====================================================================
    print("\n--- Figure 3C: q Heatmap Evolution ---")
    q_grid = np.linspace(1.0, 5.0, 25)

    np.random.seed(42)
    rnn_f2 = ForceRNN(N=N, tau=tau, dt=dt, g=g, alpha=alpha)
    rnn_l2 = LmsRNN(N=N, tau=tau, dt=dt, g=g, eta=eta)
    rnn_f2.copy_weights_to(rnn_l2)

    print("  Training FORCE (10 trials + q snapshots) …")
    np.random.seed(123)
    res_f = run_trials(rnn_f2, 10, dt=dt, verbose=False,
                       label="FORCE", q_grid=q_grid)

    print("  Training LMS   (10 trials + q snapshots) …")
    np.random.seed(123)
    res_l = run_trials(rnn_l2, 10, dt=dt, verbose=False,
                       label="LMS",   q_grid=q_grid)

    plot_figure_3c(q_grid,
                   res_f["q_snapshots"], res_l["q_snapshots"],
                   res_f["amps"],        res_l["amps"])

    print("\nAll figures saved.")


if __name__ == "__main__":
    main()
