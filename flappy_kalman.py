# -*- coding: utf-8 -*-
"""
Flappy Bird Clone with Kalman Filter Demonstration
===================================================
Controls
--------
  SPACE / click  — flap  (manual mode)
  A              — toggle autopilot  (Kalman-driven)
  V              — toggle video recording  (saves to media/)
  R              — restart after death
  Q / Escape     — quit

What is recorded per frame
--------------------------
  true_y     : the bird's actual pixel position (ground truth)
  noisy_y    : true_y + Gaussian noise  (simulated sensor)
  kalman_y   : Kalman filter estimate after predict + update
  pipe events : pipe x-positions for reference

The data is saved to  data/flight_log.csv  on quit or death.
"""

import os
import csv
import random
import math
import numpy as np
import pygame
import imageio

from kalman import KalmanFilter1D

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SCREEN_W, SCREEN_H = 480, 640
FPS = 60
DT = 1.0 / FPS

# Bird
BIRD_X = 80
BIRD_R = 18          # radius for drawing
GRAVITY = 900        # px / s^2
FLAP_V = -320        # px / s  (upward)

# Pipes
PIPE_W = 70
PIPE_GAP = 180
PIPE_SPEED = 180     # px / s
PIPE_INTERVAL = 1.5  # seconds between pipe spawns

# Kalman sensor noise (std-dev in pixels)
SENSOR_NOISE_STD = 15.0

# Autopilot tuning  (data-driven: analyze_data.py → best lookahead=0.10s)
AUTO_GAP_MARGIN = 30     # px safety margin inside each pipe edge (≤ PIPE_GAP/2 - BIRD_R)

# Colors
SKY      = (113, 197, 207)
GROUND_C = (222, 184, 135)
BIRD_C   = (255, 220,  50)
PIPE_C   = (110, 190,  80)
NOISY_C  = (220,  60,  60)
KALMAN_C = (  0, 200, 255)
WHITE    = (255, 255, 255)
BLACK    = (  0,   0,   0)
GRAY     = (180, 180, 180)

GROUND_H = 80
CEIL_H   = 0

# ---------------------------------------------------------------------------
# Helper classes
# ---------------------------------------------------------------------------

class Bird:
    def __init__(self):
        self.reset()

    def reset(self):
        self.y   = SCREEN_H // 2 - 50
        self.vy  = 0.0
        self.alive = True

    def flap(self):
        self.vy = FLAP_V

    def update(self, dt):
        self.vy += GRAVITY * dt
        self.y  += self.vy * dt

    @property
    def rect(self):
        return pygame.Rect(BIRD_X - BIRD_R, int(self.y) - BIRD_R, BIRD_R * 2, BIRD_R * 2)


class Pipe:
    def __init__(self, x):
        min_top = 80
        max_top = SCREEN_H - GROUND_H - PIPE_GAP - 80
        self.gap_top = random.randint(min_top, max_top)
        self.x = x
        self.scored = False

    def update(self, dt):
        self.x -= PIPE_SPEED * dt

    def rects(self):
        top_rect = pygame.Rect(int(self.x), 0, PIPE_W, self.gap_top)
        bot_rect = pygame.Rect(int(self.x), self.gap_top + PIPE_GAP,
                               PIPE_W, SCREEN_H)
        return top_rect, bot_rect

    def off_screen(self):
        return self.x + PIPE_W < 0


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

def draw_background(surface):
    surface.fill(SKY)
    # Ground
    pygame.draw.rect(surface, GROUND_C, (0, SCREEN_H - GROUND_H, SCREEN_W, GROUND_H))
    pygame.draw.line(surface, (180, 140, 90), (0, SCREEN_H - GROUND_H), (SCREEN_W, SCREEN_H - GROUND_H), 3)


def draw_bird(surface, y, color, alpha=255):
    s = pygame.Surface((BIRD_R * 2, BIRD_R * 2), pygame.SRCALPHA)
    pygame.draw.circle(s, (*color, alpha), (BIRD_R, BIRD_R), BIRD_R)
    # Eye
    pygame.draw.circle(s, (0, 0, 0, alpha), (BIRD_R + 6, BIRD_R - 4), 4)
    pygame.draw.circle(s, (255, 255, 255, alpha), (BIRD_R + 7, BIRD_R - 5), 2)
    surface.blit(s, (BIRD_X - BIRD_R, int(y) - BIRD_R))


def draw_noisy_dot(surface, y):
    pygame.draw.circle(surface, NOISY_C, (BIRD_X, int(y)), 6)
    pygame.draw.circle(surface, WHITE,   (BIRD_X, int(y)), 6, 2)


def draw_kalman_marker(surface, y):
    pygame.draw.circle(surface, KALMAN_C, (BIRD_X + 32, int(y)), 8, 3)
    # small crosshair
    pygame.draw.line(surface, KALMAN_C,
                     (BIRD_X + 32 - 12, int(y)), (BIRD_X + 32 + 12, int(y)), 2)
    pygame.draw.line(surface, KALMAN_C,
                     (BIRD_X + 32, int(y) - 12), (BIRD_X + 32, int(y) + 12), 2)


def draw_pipes(surface, pipes):
    for pipe in pipes:
        top, bot = pipe.rects()
        pygame.draw.rect(surface, PIPE_C, top)
        pygame.draw.rect(surface, PIPE_C, bot)
        pygame.draw.rect(surface, (70, 150, 50), top, 3)
        pygame.draw.rect(surface, (70, 150, 50), bot, 3)
        # Cap
        pygame.draw.rect(surface, PIPE_C,
                         (top.x - 5, top.bottom - 24, PIPE_W + 10, 24))
        pygame.draw.rect(surface, PIPE_C,
                         (bot.x - 5, bot.top, PIPE_W + 10, 24))


def draw_hud(surface, score, font, small_font, paused=False, autopilot=False, recording=False):
    txt = font.render(str(score), True, WHITE)
    surface.blit(txt, (SCREEN_W // 2 - txt.get_width() // 2, 30))
    if autopilot:
        mode_txt = small_font.render("AUTOPILOT  [A to disable]", True, KALMAN_C)
    else:
        mode_txt = small_font.render("MANUAL  [A for autopilot]", True, GRAY)
    surface.blit(mode_txt, (SCREEN_W // 2 - mode_txt.get_width() // 2, 70))
    if recording:
        rec_txt = small_font.render("* REC", True, NOISY_C)
        surface.blit(rec_txt, (SCREEN_W - rec_txt.get_width() - 10, 10))
    if paused:
        msg = font.render("DEAD — press R to restart, Q to quit", True, WHITE)
        surface.blit(msg, (SCREEN_W // 2 - msg.get_width() // 2, SCREEN_H // 2))


def draw_legend(surface, small_font):
    items = [
        (BIRD_C,   "True position"),
        (NOISY_C,  "Noisy measurement"),
        (KALMAN_C, "Kalman estimate"),
    ]
    x, y = 8, 8
    for color, label in items:
        pygame.draw.circle(surface, color, (x + 8, y + 9), 7)
        txt = small_font.render(label, True, WHITE)
        surface.blit(txt, (x + 20, y))
        y += 22


# ---------------------------------------------------------------------------
# Video recording
# ---------------------------------------------------------------------------

def _video_path():
    os.makedirs("media", exist_ok=True)
    idx = 0
    while True:
        p = f"media/recording_{idx:03d}.mp4"
        if not os.path.exists(p):
            return p
        idx += 1


def start_recording():
    path   = _video_path()
    writer = imageio.get_writer(path, fps=FPS, codec="libx264",
                                quality=8, macro_block_size=None)
    print(f"[REC] Started  -> {path}")
    return writer, path


def stop_recording(writer, path):
    writer.close()
    print(f"[REC] Saved    -> {path}")


def capture_frame(writer, surface):
    """Grab the current pygame surface and append it to the writer."""
    # surfarray gives (W, H, 3) in pygame coords; imageio wants (H, W, 3)
    arr = pygame.surfarray.array3d(surface)   # shape (W, H, 3)
    arr = arr.transpose(1, 0, 2)              # -> (H, W, 3)
    writer.append_data(arr)


# ---------------------------------------------------------------------------
# Data logging
# ---------------------------------------------------------------------------

def save_log(log, path="data/flight_log.csv"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["t", "true_y", "noisy_y", "kalman_y"])
        writer.writeheader()
        writer.writerows(log)
    print(f"[INFO] Flight log saved → {path}  ({len(log)} frames)")


# ---------------------------------------------------------------------------
# Main game loop
# ---------------------------------------------------------------------------

def main():
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
    pygame.display.set_caption("Flappy Bird — Kalman Filter Demo")
    clock  = pygame.time.Clock()
    font   = pygame.font.SysFont("Arial", 32, bold=True)
    small  = pygame.font.SysFont("Arial", 16)

    bird   = Bird()
    kf     = KalmanFilter1D(dt=DT,
                             gravity=GRAVITY,
                             process_noise=8.0,
                             measurement_noise=SENSOR_NOISE_STD)
    kf.reset(bird.y, bird.vy)

    pipes       = []
    pipe_timer  = PIPE_INTERVAL   # spawn first pipe quickly
    score       = 0
    frame_log   = []
    t           = 0.0
    rng         = np.random.default_rng(42)
    autopilot   = False
    kalman_y    = float(bird.y)
    noisy_y     = float(bird.y)
    video_writer = None
    video_path   = None

    running = True
    while running:
        dt = clock.tick(FPS) / 1000.0
        dt = min(dt, 0.05)   # clamp for safety

        # ---- Events --------------------------------------------------------
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    if bird.alive and not autopilot:
                        bird.flap()
                        kf.apply_flap(FLAP_V)   # tell KF about the impulse
                elif event.key == pygame.K_a:
                    autopilot = not autopilot
                elif event.key == pygame.K_v:
                    if video_writer is None:
                        video_writer, video_path = start_recording()
                    else:
                        stop_recording(video_writer, video_path)
                        video_writer = video_path = None
                elif event.key == pygame.K_r:
                    bird.reset()
                    pipes.clear()
                    pipe_timer = PIPE_INTERVAL
                    score = 0
                    t = 0.0
                    frame_log.clear()
                    kf.reset(bird.y, bird.vy)
                    kalman_y = float(bird.y)
                    noisy_y  = float(bird.y)
                elif event.key in (pygame.K_q, pygame.K_ESCAPE):
                    running = False
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if bird.alive and not autopilot:
                    bird.flap()
                    kf.apply_flap(FLAP_V)   # tell KF about the impulse

        if bird.alive:
            # ---- Physics ---------------------------------------------------
            bird.update(dt)
            t += dt

            # ---- Pipes -----------------------------------------------------
            pipe_timer -= dt
            if pipe_timer <= 0:
                pipes.append(Pipe(SCREEN_W + 10))
                pipe_timer = PIPE_INTERVAL

            for pipe in pipes:
                pipe.update(dt)
                if not pipe.scored and pipe.x + PIPE_W < BIRD_X:
                    score += 1
                    pipe.scored = True

            pipes = [p for p in pipes if not p.off_screen()]

            # ---- Collision -------------------------------------------------
            bird_rect = bird.rect
            # Ground / ceiling
            if bird.y + BIRD_R >= SCREEN_H - GROUND_H or bird.y - BIRD_R <= CEIL_H:
                bird.alive = False

            for pipe in pipes:
                top, bot = pipe.rects()
                if bird_rect.colliderect(top) or bird_rect.colliderect(bot):
                    bird.alive = False

            # ---- Kalman filter: predict with known physics, update with sensor
            true_y  = bird.y
            noisy_y = true_y + rng.normal(0, SENSOR_NOISE_STD)

            kf.predict()               # uses gravity motion model
            kalman_y = kf.update(noisy_y)

            # ---- Autopilot: simulate trajectories using known physics ------
            if autopilot:
                # Find next pipe the bird hasn't cleared
                approaching = [p for p in pipes if p.x + PIPE_W > BIRD_X - BIRD_R]
                if approaching:
                    next_pipe  = min(approaching, key=lambda p: p.x)
                    safe_top   = next_pipe.gap_top + AUTO_GAP_MARGIN
                    safe_bot   = next_pipe.gap_top + PIPE_GAP - AUTO_GAP_MARGIN
                    gap_center = (safe_top + safe_bot) / 2

                    # Simulate through the ENTIRE pipe crossing window:
                    #   frames_enter: bird leading edge hits pipe leading edge
                    #   frames_exit : bird trailing edge clears pipe trailing edge
                    px_enter     = max(0.0, next_pipe.x - (BIRD_X + BIRD_R))
                    px_exit      = next_pipe.x + PIPE_W - (BIRD_X - BIRD_R)
                    frames_enter = max(1, int(px_enter / PIPE_SPEED * FPS))
                    frames_exit  = max(frames_enter + 1, int(px_exit  / PIPE_SPEED * FPS))
                else:
                    # No pipe in view — aim for vertical centre of play area
                    safe_top     = BIRD_R + 30
                    safe_bot     = SCREEN_H - GROUND_H - BIRD_R - 30
                    gap_center   = (SCREEN_H - GROUND_H) / 2
                    frames_enter = int(0.35 * FPS)
                    frames_exit  = int(0.55 * FPS)

                sim_steps = frames_exit
                traj_hold = kf.simulate_trajectory(sim_steps, flap_v=0.0)
                traj_flap = kf.simulate_trajectory(sim_steps, flap_v=FLAP_V)

                CEIL_KILL = CEIL_H + BIRD_R + 4
                GRND_KILL = SCREEN_H - GROUND_H - BIRD_R - 4

                def traj_hits_ceiling(traj):
                    return any(y <= CEIL_KILL for y in traj)

                def traj_hits_ground(traj):
                    return any(y >= GRND_KILL for y in traj)

                def traj_clears_pipe(traj):
                    """Every frame during the crossing window must be in the safe band."""
                    for y in traj[frames_enter - 1:frames_exit]:
                        if not (safe_top <= y <= safe_bot):
                            return False
                    return True

                def traj_ok(traj):
                    return (not traj_hits_ceiling(traj) and
                            not traj_hits_ground(traj) and
                            traj_clears_pipe(traj))

                # Distance from gap centre measured at pipe ENTRY (not after)
                def entry_dist(traj):
                    return abs(traj[frames_enter - 1] - gap_center)

                hold_ok = traj_ok(traj_hold)
                flap_ok = traj_ok(traj_flap)

                # Hard rule: never flap if the trajectory passes through the ceiling
                flap_ceiling = traj_hits_ceiling(traj_flap)

                # Decision:
                #   0. Flap hits ceiling                    → hold
                #   1. Hold ok, flap not                    → hold
                #   2. Hold not ok, flap ok                 → flap
                #   3. Both not ok:
                #      - hold already going up (ceiling)    → hold (flapping worse)
                #      - otherwise pick closest to centre   → flap if meaningfully better
                #   4. Both ok → flap only if falling AND entry lands >10 px closer
                should_flap = False
                if flap_ceiling:
                    should_flap = False
                elif hold_ok and not flap_ok:
                    should_flap = False
                elif not hold_ok and flap_ok:
                    should_flap = True
                elif not hold_ok and not flap_ok:
                    hold_ceiling = traj_hits_ceiling(traj_hold)
                    if not hold_ceiling:
                        should_flap = entry_dist(traj_flap) < entry_dist(traj_hold) - 10
                else:  # both ok
                    falling = kf.velocity > 0
                    should_flap = falling and entry_dist(traj_flap) < entry_dist(traj_hold) - 10

                if should_flap:
                    bird.flap()
                    kf.apply_flap(FLAP_V)   # keep KF in sync with the action taken

            # ---- Log -------------------------------------------------------
            frame_log.append({
                "t":        round(t, 4),
                "true_y":   round(true_y, 2),
                "noisy_y":  round(noisy_y, 2),
                "kalman_y": round(kalman_y, 2),
            })

        # ---- Draw ----------------------------------------------------------
        draw_background(screen)
        draw_pipes(screen, pipes)

        if bird.alive:
            draw_noisy_dot(screen,    noisy_y  if frame_log else bird.y)
            draw_kalman_marker(screen, kalman_y if frame_log else bird.y)
        draw_bird(screen, bird.y, BIRD_C)

        draw_hud(screen, score, font, small, paused=not bird.alive,
                 autopilot=autopilot, recording=video_writer is not None)
        draw_legend(screen, small)

        pygame.display.flip()

        # ---- Capture frame for video (after flip so HUD is included) ------
        if video_writer is not None:
            capture_frame(video_writer, screen)

    # ---- On exit -----------------------------------------------------------
    if video_writer is not None:
        stop_recording(video_writer, video_path)

    if frame_log:
        save_log(frame_log)

    pygame.quit()


if __name__ == "__main__":
    main()
