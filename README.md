# Autonomous Control of a Flappy Bird Clone

A Flappy Bird-style game that demonstrates state estimation and autonomous control with a physics-aware 1D Kalman filter.

The project combines:
- A playable Flappy Bird clone built with Pygame
- Noisy simulated position sensing
- A Kalman filter for vertical position and velocity estimation
- An autopilot that uses the filter state to decide when to flap
- Data logging, post-run analysis, and video recording

## Overview

The bird moves under known vertical dynamics:
- gravity pulls the bird downward
- flap sets an immediate upward velocity
- a noisy measurement simulates an imperfect sensor
- a Kalman filter estimates the hidden state `[y, vy]`
- the autopilot simulates future trajectories and chooses whether flapping improves clearance through the next pipe

This makes the project a compact control/estimation demo rather than just a game clone.

## Repository Structure

```text
flappy_kalman.py     # Main game loop, autopilot, logging, optional video capture
kalman.py            # Physics-aware 1D Kalman filter
analyze_data.py      # Offline tuning and log analysis
plot_results.py      # Plot generation from logged flight data
requirements.txt

data/
  flight_log.csv     # Logged per-frame measurements and estimates
  kalman_plot.png    # Generated estimation plot

media/
  recording_000.mp4  # Example saved gameplay recording
```

## Installation

Create an environment and install dependencies:

```bash
pip install -r requirements.txt
```

Dependencies:
- pygame
- numpy
- matplotlib
- imageio
- imageio-ffmpeg

## Running the Project

### Launch the game

```bash
python flappy_kalman.py
```

### Analyze recorded flight data

```bash
python analyze_data.py
```

This script reads `data/flight_log.csv` and reports:
- fitted gravity from observed flight arcs
- Kalman position and velocity error
- lookahead-window quality for autopilot tuning
- recommended control constants

### Generate plots

```bash
python plot_results.py
```

This produces `data/kalman_plot.png`, showing:
- true bird position
- noisy measurement
- Kalman estimate
- absolute error reduction from filtering

## Controls

- `Space` or mouse click: flap in manual mode
- `A`: toggle autopilot
- `V`: start/stop video recording to `media/`
- `R`: restart after death
- `Q` or `Esc`: quit

## Kalman Filter Model

The filter in `kalman.py` tracks vertical motion with state:

- `y`: vertical position
- `vy`: vertical velocity

It uses a motion model with known gravity:

- prediction uses gravity explicitly
- update uses noisy observed position
- flap is modeled as a direct velocity reset to match the game mechanic

Because gravity is modeled directly, the filter only needs to correct residual model error and sensor noise, which makes the estimate much more stable than the raw measurement.

## Autopilot Logic

The autopilot in `flappy_kalman.py` does not just react to current position. It:

1. Finds the next approaching pipe.
2. Computes a safe vertical band inside the pipe gap.
3. Simulates two futures from the current estimated state:
   - hold trajectory
   - flap trajectory
4. Rejects trajectories that hit the ceiling, ground, or unsafe pipe region.
5. Chooses the action that best preserves safe passage and better centers the bird in the gap.

This makes the controller a simple predictive decision system driven by the Kalman estimate.

## Logged Data

Each frame logs:
- `t`: simulation time
- `true_y`: ground-truth bird position
- `noisy_y`: noisy sensor reading
- `kalman_y`: filtered estimate

The log is written to `data/flight_log.csv` on quit or death.

## Outputs

The repository already includes sample generated artifacts:
- `data/flight_log.csv`
- `data/kalman_plot.png`
- `media/recording_000.mp4`

## Use Cases

This project works well as a compact demo for:
- Kalman filtering in games
- estimation under noisy sensing
- predictive control in a simple environment
- control/robotics course demonstrations
- comparing raw measurements against filtered state estimates
