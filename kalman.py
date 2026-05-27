"""
1D Kalman Filter for vertical position estimation.

State vector: [y, vy]  (vertical position, vertical velocity)
Control input: gravity acceleration (known, applied every step)
Flap input:    instantaneous velocity impulse (applied when bird flaps)
Measurement:  [y_noisy] (noisy position from "sensor")

Using the known physics as the motion model means the prediction step
tracks the true trajectory far more accurately than a constant-velocity
model, leaving only genuine sensor noise for the update step to correct.
"""

import numpy as np


class KalmanFilter1D:
    """
    Physics-aware Kalman filter for 1-D (vertical) motion under gravity.

    Motion model (exact Euler-discretisation):
        y[k+1]  = y[k] + vy[k]*dt + 0.5*g*dt^2
        vy[k+1] = vy[k] + g*dt

    Gravity g is a *known* deterministic input, not noise.
    Flap is an instantaneous velocity impulse applied before predict.
    Process noise Q captures only residual model error (air resistance,
    sprite-rounding, etc.) — intentionally small.
    """

    def __init__(self,
                 dt: float,
                 gravity: float,
                 process_noise: float = 8.0,
                 measurement_noise: float = 15.0):
        """
        Parameters
        ----------
        dt               : time step in seconds
        gravity          : acceleration in px/s^2 (positive = downward)
        process_noise    : std-dev of residual acceleration error (Q tuning)
        measurement_noise: std-dev of sensor noise in px (R tuning)
        """
        self.dt      = dt
        self.gravity = gravity

        # --- State transition (Euler-discretised kinematics) ---
        self.F = np.array([[1.0, dt],
                           [0.0, 1.0]])

        # --- Known gravity input: x[k+1] = F*x[k] + B*g ---
        self.B = np.array([[0.5 * dt ** 2],
                           [dt]])

        # --- Observation matrix: we only measure position ---
        self.H = np.array([[1.0, 0.0]])

        # --- Process noise covariance Q (discrete-white-noise model) ---
        # Small because gravity is modelled explicitly; only residual error remains.
        q = process_noise ** 2
        self.Q = q * np.array([[dt**4 / 4, dt**3 / 2],
                                [dt**3 / 2, dt**2]])

        # --- Measurement noise covariance R ---
        self.R = np.array([[measurement_noise ** 2]])

        # --- Initial state and covariance ---
        self.x = np.zeros((2, 1))    # [position, velocity]
        self.P = np.eye(2) * 500.0   # large initial uncertainty

    # ------------------------------------------------------------------
    def reset(self, position: float, velocity: float = 0.0):
        """Reset the filter to a known state (call at game start / death)."""
        self.x = np.array([[position], [velocity]])
        self.P = np.eye(2) * 500.0

    # ------------------------------------------------------------------
    def apply_flap(self, flap_v: float):
        """
        Apply the flap by SETTING velocity to flap_v.
        Matches bird.flap() which sets vy = FLAP_V unconditionally,
        regardless of current velocity (game mechanic, not a physical impulse).

        Parameters
        ----------
        flap_v : absolute velocity after flap in px/s (negative = upward)
        """
        self.x[1] = flap_v

    # ------------------------------------------------------------------
    def predict(self):
        """
        Propagate state forward one step using the known gravity input.
        Returns the predicted position estimate.
        """
        self.x = self.F @ self.x + self.B * self.gravity
        self.P = self.F @ self.P @ self.F.T + self.Q
        return float(self.x[0])

    # ------------------------------------------------------------------
    def update(self, measurement: float):
        """
        Incorporate a noisy position measurement and return the corrected estimate.

        Parameters
        ----------
        measurement : raw (noisy) position reading in px
        """
        z = np.array([[measurement]])

        # Innovation
        inn = z - self.H @ self.x

        # Innovation covariance
        S = self.H @ self.P @ self.H.T + self.R

        # Kalman gain
        K = self.P @ self.H.T @ np.linalg.inv(S)

        # State update
        self.x = self.x + K @ inn

        # Covariance update (Joseph form for numerical stability)
        I_KH = np.eye(self.P.shape[0]) - K @ self.H
        self.P = I_KH @ self.P

        return float(self.x[0])

    # ------------------------------------------------------------------
    def simulate_trajectory(self, steps: int, flap_v: float = 0.0) -> np.ndarray:
        """
        Simulate the motion model forward `steps` frames from the current
        state without modifying the filter.

        Parameters
        ----------
        steps  : number of frames to simulate
        flap_v : if non-zero, SET velocity to this value at frame 0
                 (matches bird.flap() semantics — absolute, not a delta)

        Returns
        -------
        positions : array of shape (steps,) — predicted y at each future frame
        """
        x_sim = self.x.copy()
        if flap_v != 0.0:
            x_sim[1] = flap_v   # SET, not +=
        positions = np.empty(steps)
        for i in range(steps):
            x_sim = self.F @ x_sim + self.B * self.gravity
            positions[i] = float(x_sim[0])
        return positions

    # ------------------------------------------------------------------
    @property
    def position(self) -> float:
        return float(self.x[0])

    @property
    def velocity(self) -> float:
        return float(self.x[1])
