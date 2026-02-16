"""All plotting routines for the Simple Memory Task project.

Each function receives pre-computed data and produces a figure.
No training or simulation happens here.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ======================================================================
# Shared helpers
# ======================================================================

def shade_pulses(ax, t_sec, inp, color="gold", alpha=0.15):
    """Add light vertical shading wherever the input pulse is on."""
    pulse_on = inp > 0
    changes = np.diff(pulse_on.astype(np.int8))
    starts = np.where(changes == 1)[0] + 1
    ends   = np.where(changes == -1)[0] + 1
    if pulse_on[0]:
        starts = np.concatenate([[0], starts])
    if pulse_on[-1]:
        ends = np.concatenate([ends, [len(inp)]])
    for s, e in zip(starts, ends):
        ax.axvspan(t_sec[s], t_sec[min(e, len(t_sec) - 1)],
                   color=color, alpha=alpha)


def _auto_ylim(ax, *arrays):
    """Set y-limits with 15 % padding around the data range."""
    all_v = np.concatenate([a.ravel() for a in arrays])
    lo, hi = all_v.min(), all_v.max()
    pad = 0.15 * max(hi - lo, 1.0)
    ax.set_ylim(lo - pad, hi + pad)


def _clean_spines(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ======================================================================
# Main comparison plot  (used by main.py)
# ======================================================================

def plot_training_comparison(force_train, lms_train, force_test, lms_test,
                             save_path="force_vs_lms_memory_task.png"):
    """Three-panel figure: learning curves + two test-trial panels."""

    fig, axes = plt.subplots(3, 1, figsize=(15, 12),
                             gridspec_kw={"height_ratios": [1, 1, 1]})

    # ---- Panel 1: learning curves ----------------------------------------
    ax = axes[0]
    ax.semilogy(force_train["trial_mse"], color="#2176AE", lw=1.2,
                label="FORCE (RLS)", alpha=0.85)
    ax.semilogy(lms_train["trial_mse"], color="#D7263D", lw=1.2,
                label="LMS", alpha=0.85)
    ax.set_xlabel("Trial", fontsize=12)
    ax.set_ylabel("Mean Squared Error (log)", fontsize=12)
    ax.set_title("Learning Curves During Training (300 trials)",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=11, loc="upper right")
    ax.grid(True, alpha=0.2, which="both")
    _clean_spines(ax)

    # ---- Panels 2–3: test-trial time series ------------------------------
    panels = [
        (axes[1], force_test, "FORCE (RLS) — Test Trials (no learning)", "#2176AE"),
        (axes[2], lms_test,   "LMS — Test Trials (no learning)",         "#D7263D"),
    ]
    for ax, data, title, color in panels:
        t_sec = (data["time"] - data["time"][0]) / 1000.0
        ax.plot(t_sec, data["target"], "k-", lw=2.2,
                label="Target ($f$)", alpha=0.45)
        ax.plot(t_sec, data["output"], color=color, lw=1.0,
                label="Network output ($z$)")
        shade_pulses(ax, t_sec, data["input"])
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_ylabel("Output", fontsize=12)
        ax.legend(loc="upper right", fontsize=10, framealpha=0.9)
        _auto_ylim(ax, data["target"], data["output"])
        ax.grid(True, alpha=0.15)
        _clean_spines(ax)

    axes[2].set_xlabel("Time (s)", fontsize=12)
    fig.suptitle(
        "Simple Memory Task — FORCE vs LMS\n"
        "(\"One step back, two steps forward\")",
        fontsize=16, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"\nPlot saved to '{save_path}'")


# ======================================================================
# Figure 2A – Behavioral Performance (time-series)
# ======================================================================

def plot_figure_2a(force_data, lms_data, save_path="figure_2a.png"):
    """Two-panel time-series of test trials for FORCE and LMS."""

    fig, axes = plt.subplots(2, 1, figsize=(15, 8))

    panels = [
        (axes[0], force_data, "FORCE — Test Phase", "#BFA430"),
        (axes[1], lms_data,   "LMS — Test Phase",   "#2E8B57"),
    ]
    for ax, data, title, color in panels:
        t_sec = (data["time"] - data["time"][0]) / 1000.0
        ax.plot(t_sec, data["target"], "k-", lw=2.2,
                label="Target ($f$)", alpha=0.45)
        ax.plot(t_sec, data["output"], color=color, lw=1.0,
                label="Network output ($z$)")
        shade_pulses(ax, t_sec, data["input"])
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_ylabel("Output", fontsize=12)
        ax.legend(loc="upper right", fontsize=10, framealpha=0.9)
        _auto_ylim(ax, data["target"], data["output"])
        ax.grid(True, alpha=0.15)
        _clean_spines(ax)

    axes[1].set_xlabel("Time (s)", fontsize=12)
    fig.suptitle("Figure 2A: Behavioral Performance (Test Phase)",
                 fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"  Saved {save_path}")


# ======================================================================
# Figure 3B – Line-attractor check (q vs value)
# ======================================================================

def plot_figure_3b(values, q_force, q_lms, save_path="figure_3b.png"):
    """Semi-log plot of q for a sweep of target values."""

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.semilogy(values, q_force, "o-", color="#BFA430", lw=2, ms=4,
                label="FORCE", alpha=0.9)
    ax.semilogy(values, q_lms,   "s-", color="#2E8B57", lw=2, ms=4,
                label="LMS", alpha=0.9)

    ax.set_xlabel("Value", fontsize=13)
    ax.set_ylabel("$q$", fontsize=13)
    ax.set_title("Figure 3B: Line-Attractor Check  ($q$ vs Value)",
                 fontsize=15, fontweight="bold")
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.2, which="both")
    _clean_spines(ax)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"  Saved {save_path}")


# ======================================================================
# Figure 3C – Evolution of Dynamics (q heatmap)
# ======================================================================

def plot_figure_3c(q_grid, Q_force, Q_lms, amps_force, amps_lms,
                   save_path="figure_3c.png"):
    """Side-by-side heatmaps of log(q) over training trials.

    Parameters
    ----------
    q_grid     : 1-D array of target values on the y-axis
    Q_force    : (n_trials, len(q_grid)) array of q values – FORCE
    Q_lms      : (n_trials, len(q_grid)) array of q values – LMS
    amps_force : list of training amplitudes per trial – FORCE
    amps_lms   : list of training amplitudes per trial – LMS
    """
    n_trials = Q_force.shape[0]

    fig, axes = plt.subplots(
        1, 3, figsize=(13, 5),
        gridspec_kw={"width_ratios": [1, 1, 0.05], "wspace": 0.12},
    )
    ax_force, ax_lms, ax_cbar = axes

    # Shared colour limits – clamp to a sensible range
    all_logQ = np.log10(
        np.concatenate([Q_force.ravel(), Q_lms.ravel()]) + 1e-30)
    vmin = max(all_logQ.min(), -5.0)
    vmax = min(all_logQ.max(),  0.0)

    for ax, Q, amps, title in [
        (ax_force, Q_force, amps_force, "FORCE"),
        (ax_lms,   Q_lms,   amps_lms,   "LMS"),
    ]:
        logQ = np.log10(Q.T + 1e-30)              # (n_values, n_trials)

        im = ax.imshow(
            logQ,
            aspect="auto",
            origin="upper",
            extent=[0.5, n_trials + 0.5, q_grid[-1], q_grid[0]],
            cmap="YlGn_r",
            vmin=vmin, vmax=vmax,
            interpolation="nearest",
        )

        for i, a in enumerate(amps):
            ax.plot(i + 1, a, "ko", ms=7, mec="k", mew=1.0, zorder=5)

        ax.set_xticks(range(2, n_trials + 1, 2))
        ax.set_xlabel("Trials", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")

    ax_force.set_ylabel("Value", fontsize=12)
    ax_lms.set_yticklabels([])

    # Colorbar in the dedicated slim axis
    cbar = fig.colorbar(im, cax=ax_cbar)
    cbar.set_label("$q$", fontsize=13, rotation=0, labelpad=12, y=0.5)
    cbar_ticks = np.arange(np.ceil(vmin), np.floor(vmax) + 1)
    cbar.set_ticks(cbar_ticks)
    cbar.set_ticklabels([f"$10^{{{int(t)}}}$" for t in cbar_ticks])

    fig.suptitle("Figure 3C: Evolution of Dynamics",
                 fontsize=15, fontweight="bold")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"  Saved {save_path}")
