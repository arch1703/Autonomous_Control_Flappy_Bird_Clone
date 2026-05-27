"""
analyze_data.py
===============
Reads data/flight_log.csv and prints tuning recommendations for the autopilot.

Measures from real flight data:
  - Effective gravity (px/s^2) from parabolic fits between flap events
  - Kalman tracking lag (px offset vs true)
  - Velocity estimation error
  - Optimal lookahead window
"""

import csv
import numpy as np
import os

CSV = "data/flight_log.csv"

def load():
    t, ty, ny, ky = [], [], [], []
    with open(CSV) as f:
        for row in csv.DictReader(f):
            t.append(float(row["t"]))
            ty.append(float(row["true_y"]))
            ny.append(float(row["noisy_y"]))
            ky.append(float(row["kalman_y"]))
    return np.array(t), np.array(ty), np.array(ny), np.array(ky)

def finite_diff_velocity(t, y):
    """Central difference velocity estimate from true positions."""
    v = np.zeros_like(y)
    v[1:-1] = (y[2:] - y[:-2]) / (t[2:] - t[:-2])
    v[0]    = v[1]
    v[-1]   = v[-2]
    return v

def detect_flaps(vy, threshold=-150):
    """Find frames where true velocity jumps sharply upward (flap)."""
    dv = np.diff(vy)
    return np.where(dv < threshold)[0]

def fit_gravity(t, y, vy, flap_idxs):
    """
    Between each consecutive pair of flaps, fit y = y0 + v0*t + 0.5*g*t^2
    and extract g (should match GRAVITY constant).
    """
    gs = []
    boundaries = list(flap_idxs) + [len(t) - 1]
    for i in range(len(boundaries) - 1):
        s = boundaries[i] + 1
        e = boundaries[i + 1]
        if e - s < 8:
            continue
        ts = t[s:e] - t[s]
        ys = y[s:e]
        # Fit quadratic: coeffs[0]*t^2 + coeffs[1]*t + coeffs[2]
        coeffs = np.polyfit(ts, ys, 2)
        g_est = 2 * coeffs[0]  # px/s^2
        if 400 < g_est < 2000:   # sanity bounds
            gs.append(g_est)
    return gs

def analyze():
    if not os.path.exists(CSV):
        print(f"No data found at {CSV}. Run the game first (Q to quit and save).")
        return

    t, ty, ny, ky = load()
    n = len(t)
    dt_arr = np.diff(t)
    fps_est = 1.0 / np.median(dt_arr)
    print(f"\n{'='*55}")
    print(f"  Flight log: {n} frames  |  est. FPS: {fps_est:.1f}")
    print(f"  Duration: {t[-1]:.2f} s")
    print(f"{'='*55}\n")

    # ── True velocity from finite differences ──────────────────────────────
    vy_true = finite_diff_velocity(t, ty)

    # ── Flap detection ─────────────────────────────────────────────────────
    flap_idxs = detect_flaps(vy_true)
    print(f"Flaps detected: {len(flap_idxs)}")
    if len(flap_idxs):
        flap_dvs = [vy_true[i+1] - vy_true[i] for i in flap_idxs if i+1 < n]
        print(f"  Avg ΔV at flap   : {np.mean(flap_dvs):.1f} px/s  "
              f"(code FLAP_V = -320 px/s)")

    # ── Gravity from parabolic segments ────────────────────────────────────
    gs = fit_gravity(t, ty, vy_true, flap_idxs)
    if gs:
        g_mean = np.mean(gs)
        print(f"\nFitted gravity: {g_mean:.1f} px/s²  "
              f"(code GRAVITY = 900 px/s²)  [{len(gs)} segments]")
    else:
        g_mean = 900.0
        print("\nNot enough segments to fit gravity (need more flight data).")

    # ── Kalman tracking stats ───────────────────────────────────────────────
    err = ky - ty
    print(f"\nKalman position error (ky − true_y):")
    print(f"  Mean bias : {np.mean(err):+.1f} px")
    print(f"  RMSE      : {np.sqrt(np.mean(err**2)):.1f} px")
    print(f"  Max abs   : {np.max(np.abs(err)):.1f} px")

    # Kalman velocity via finite diff of ky
    vy_kalman = finite_diff_velocity(t, ky)
    vel_err = vy_kalman - vy_true
    print(f"\nKalman velocity error:")
    print(f"  RMSE      : {np.sqrt(np.mean(vel_err**2)):.1f} px/s")
    print(f"  Max abs   : {np.max(np.abs(vel_err)):.1f} px/s")

    # ── Lookahead sweep ────────────────────────────────────────────────────
    print(f"\nLookahead sweep (how far ahead prediction stays within 20 px of truth):")
    results = []
    for la in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]:
        n_steps = int(la * fps_est)
        errs = []
        for i in range(n - n_steps):
            v0 = vy_kalman[i]
            pred = ky[i] + v0 * la + 0.5 * g_mean * la**2
            errs.append(abs(pred - ty[i + n_steps]))
        rmse_la = np.sqrt(np.mean(np.array(errs)**2))
        within = np.mean(np.array(errs) < 20) * 100
        results.append((la, rmse_la, within))
        print(f"  {la:.2f}s  prediction RMSE={rmse_la:.1f}px   "
              f"within-20px={within:.0f}%")

    best = min(results, key=lambda r: r[1])
    print(f"\n  → Best lookahead: {best[0]:.2f}s  (RMSE={best[1]:.1f}px)")

    # ── Recommended constants ───────────────────────────────────────────────
    rec_la     = best[0]
    # Gap margin: half the typical max prediction error, floored at 20px
    rec_margin = max(20, int(best[1] * 1.5))
    print(f"\n{'='*55}")
    print(f"  RECOMMENDED CONSTANTS")
    print(f"{'='*55}")
    print(f"  AUTO_LOOKAHEAD  = {rec_la}")
    print(f"  AUTO_GAP_MARGIN = {rec_margin}")
    print(f"{'='*55}\n")
    return rec_la, rec_margin

if __name__ == "__main__":
    analyze()
