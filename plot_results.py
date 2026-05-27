"""
plot_results.py
===============
Reads  data/flight_log.csv  produced by flappy_kalman.py and generates a
publication-quality figure showing:

  Panel 1 (top)   : Full flight — true y, noisy measurement, Kalman estimate
  Panel 2 (bottom): Estimation error  |true_y - kalman_y|  vs
                                      |true_y - noisy_y|
                    to illustrate how much the filter reduces noise.

Output: data/kalman_plot.png   (and displayed interactively)
"""

import os
import csv
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Style ──────────────────────────────────────────────────────────────────
matplotlib.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor":   "#161b22",
    "axes.edgecolor":   "#30363d",
    "axes.labelcolor":  "#e6edf3",
    "xtick.color":      "#8b949e",
    "ytick.color":      "#8b949e",
    "grid.color":       "#21262d",
    "grid.linestyle":   "--",
    "grid.linewidth":   0.6,
    "text.color":       "#e6edf3",
    "font.family":      "DejaVu Sans",
    "font.size":        11,
})

TRUE_COL   = "#f0c040"   # yellow  — true position
NOISY_COL  = "#e05050"   # red     — noisy measurement
KALMAN_COL = "#40b8f0"   # cyan    — Kalman estimate
ERR_T_COL  = "#f0c040"
ERR_K_COL  = "#40b8f0"


def load_log(path="data/flight_log.csv"):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Could not find '{path}'.\n"
            "Run flappy_kalman.py first to generate flight data."
        )
    t, true_y, noisy_y, kalman_y = [], [], [], []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            t.append(float(row["t"]))
            true_y.append(float(row["true_y"]))
            noisy_y.append(float(row["noisy_y"]))
            kalman_y.append(float(row["kalman_y"]))
    return (np.array(t), np.array(true_y),
            np.array(noisy_y), np.array(kalman_y))


def compute_rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def plot(t, true_y, noisy_y, kalman_y, out_path="data/kalman_plot.png"):
    err_noisy  = np.abs(true_y  - noisy_y)
    err_kalman = np.abs(true_y  - kalman_y)

    rmse_noisy  = compute_rmse(true_y, noisy_y)
    rmse_kalman = compute_rmse(true_y, kalman_y)

    fig, axes = plt.subplots(
        2, 1, figsize=(14, 9),
        gridspec_kw={"height_ratios": [3, 2]},
        sharex=True
    )
    fig.subplots_adjust(hspace=0.08)

    # ── Panel 1: Position traces ────────────────────────────────────────────
    ax1 = axes[0]
    ax1.plot(t, noisy_y,  color=NOISY_COL,  lw=0.9, alpha=0.55,
             label="Noisy measurement (simulated sensor)")
    ax1.plot(t, true_y,   color=TRUE_COL,   lw=1.8,
             label="True position (ground truth)")
    ax1.plot(t, kalman_y, color=KALMAN_COL, lw=2.2, ls="--",
             label="Kalman filter estimate")

    ax1.invert_yaxis()          # screen coords: top of window = small y
    ax1.set_ylabel("Vertical position  [px, screen coords]")
    ax1.set_title("Flappy Bird — Kalman Filter: Position Estimation", pad=14, fontsize=14, fontweight="bold")
    ax1.grid(True)
    ax1.legend(loc="upper right", framealpha=0.3, fontsize=10)

    # Annotation: RMSE values
    ax1.annotate(
        f"RMSE  noisy={rmse_noisy:.1f} px    Kalman={rmse_kalman:.1f} px",
        xy=(0.02, 0.04), xycoords="axes fraction",
        fontsize=10, color="#8b949e",
        bbox=dict(boxstyle="round,pad=0.3", fc="#161b22", alpha=0.7)
    )

    # ── Panel 2: Absolute error ─────────────────────────────────────────────
    ax2 = axes[1]
    ax2.fill_between(t, err_noisy,  alpha=0.25, color=NOISY_COL)
    ax2.fill_between(t, err_kalman, alpha=0.35, color=KALMAN_COL)
    ax2.plot(t, err_noisy,  color=NOISY_COL,  lw=1.0,
             label=f"Sensor error  (RMSE={rmse_noisy:.1f} px)")
    ax2.plot(t, err_kalman, color=KALMAN_COL, lw=1.8,
             label=f"Kalman error  (RMSE={rmse_kalman:.1f} px)")

    ax2.set_xlabel("Time  [s]")
    ax2.set_ylabel("|True − Estimate|  [px]")
    ax2.set_title("Absolute Estimation Error", fontsize=12)
    ax2.grid(True)
    ax2.legend(loc="upper right", framealpha=0.3, fontsize=10)

    # ── Save ────────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"[INFO] Graph saved → {out_path}")
    plt.show()


def main():
    t, true_y, noisy_y, kalman_y = load_log()
    print(f"[INFO] Loaded {len(t)} frames  ({t[-1]:.2f} s of flight)")
    plot(t, true_y, noisy_y, kalman_y)


if __name__ == "__main__":
    main()
