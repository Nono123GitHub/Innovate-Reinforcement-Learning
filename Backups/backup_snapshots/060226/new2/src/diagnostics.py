"""Diagnostics helpers for AUTO/TRANSITION behavior and RL analytics.

This module centralizes:
- wall clamp collision-ish counting
- robot-robot collision counting (and hero collision increments)
- step/stuck/spin heuristics using recent position history
- freezing AUTO/TRANSITION diagnostics at TELEOP start
"""

from __future__ import annotations

import math
from collections import deque
from typing import Deque, List, Tuple, Optional

from src.decode_types import Alliance, GamePeriod, Robot, GameState, Config


def init_diag_pos_hist(robots: List[Robot], maxlen: int = 20) -> List[Deque[Tuple[float, float]]]:
    """Create per-robot position history deques and seed them with current positions."""
    hist: List[Deque[Tuple[float, float]]] = [deque(maxlen=maxlen) for _ in robots]
    for i, r in enumerate(robots):
        hist[i].append((float(r.x), float(r.y)))
    return hist


def record_wall_clamp(state: GameState, robot: Robot) -> None:
    """Count an edge clamp as a collision-ish event for AUTO/TRANSITION diagnostics."""
    if robot.alliance == Alliance.RED:
        state.auto_diag_collisions_red += 1
    else:
        state.auto_diag_collisions_blue += 1


def record_robot_collision_pair(
    state: GameState,
    r1: Robot,
    r2: Robot,
    i: int,
    j: int,
    controlled_robot_idx: int,
) -> int:
    """Record a robot-robot collision event and return hero collision increment (0 or 1)."""
    if r1.alliance == Alliance.RED:
        state.auto_diag_collisions_red += 1
    else:
        state.auto_diag_collisions_blue += 1

    if r2.alliance == Alliance.RED:
        state.auto_diag_collisions_red += 1
    else:
        state.auto_diag_collisions_blue += 1

    return 1 if (i == controlled_robot_idx or j == controlled_robot_idx) else 0


def update_steps_stuck_spin(
    *,
    state: GameState,
    cfg: Config,
    robots: List[Robot],
    prev_xy: List[Tuple[float, float]],
    diag_pos_hist: Optional[List[Deque[Tuple[float, float]]]],
    controlled_robot_idx: int,
) -> Tuple[int, int, int, List[Deque[Tuple[float, float]]]]:
    """Update step counters and stuck/spin heuristics during AUTO/TRANSITION.

    Mirrors the original in-env logic exactly.
    Returns:
      (hero_steps_inc, hero_stuck_inc, hero_spin_inc, diag_pos_hist)
    """
    tile = cfg.field.TILE_SIZE

    if diag_pos_hist is None or len(diag_pos_hist) != len(robots):
        diag_pos_hist = [deque(maxlen=20) for _ in robots]

    hero_steps_inc = 0
    hero_stuck_inc = 0
    hero_spin_inc = 0

    for i, r in enumerate(robots):
        if r.alliance == Alliance.RED:
            state.auto_diag_steps_red += 1
        else:
            state.auto_diag_steps_blue += 1

        if i == controlled_robot_idx:
            hero_steps_inc += 1

        px, py = prev_xy[i]
        moved = math.hypot(float(r.x) - float(px), float(r.y) - float(py))

        attempted = (abs(float(r.desired_v)) > 0.35) or (abs(float(r.desired_w)) > 0.25) or (abs(float(r.angular_velocity)) > 0.6)

        hist = diag_pos_hist[i]
        hist.append((float(r.x), float(r.y)))

        drift = None
        spread = None
        if len(hist) >= hist.maxlen:
            ox, oy = hist[0]
            drift = math.hypot(float(r.x) - ox, float(r.y) - oy)

            xs = [p[0] for p in hist]
            ys = [p[1] for p in hist]
            spread = math.hypot(max(xs) - min(xs), max(ys) - min(ys))

        stuckish = attempted and (
            (moved < 2.0) or
            (drift is not None and drift < (tile * 0.90)) or
            (spread is not None and spread < (tile * 1.10))
        )

        spinish = attempted and (abs(float(r.angular_velocity)) > 0.75) and (moved < 2.5) and (
            (drift is not None and drift < (tile * 0.75)) or
            (spread is not None and spread < (tile * 0.90))
        )

        if stuckish:
            if r.alliance == Alliance.RED:
                state.auto_diag_stuck_steps_red += 1
            else:
                state.auto_diag_stuck_steps_blue += 1
            if i == controlled_robot_idx:
                hero_stuck_inc += 1

        if spinish:
            if r.alliance == Alliance.RED:
                state.auto_diag_spin_steps_red += 1
            else:
                state.auto_diag_spin_steps_blue += 1
            if i == controlled_robot_idx:
                hero_spin_inc += 1

    return hero_steps_inc, hero_stuck_inc, hero_spin_inc, diag_pos_hist


def freeze_auto_diagnostics_if_teleop_started(state: GameState, period_start: GamePeriod) -> None:
    """Freeze AUTO+TRANSITION diagnostics right as TELEOP begins (same condition as original)."""
    if (not state.auto_diag_locked) and (period_start == GamePeriod.TRANSITION) and (state.period == GamePeriod.TELEOPERATED):
        state.auto_diag_score_red = int(state.red_score)
        state.auto_diag_score_blue = int(state.blue_score)
        state.auto_diag_pattern_points_red = int(state.red_score_breakdown.get("pattern", 0))
        state.auto_diag_pattern_points_blue = int(state.blue_score_breakdown.get("pattern", 0))
        state.auto_diag_stuck_pct_red = int(100.0 * float(state.auto_diag_stuck_steps_red) / max(1.0, float(state.auto_diag_steps_red)))
        state.auto_diag_stuck_pct_blue = int(100.0 * float(state.auto_diag_stuck_steps_blue) / max(1.0, float(state.auto_diag_steps_blue)))
        state.auto_diag_spin_pct_red = int(100.0 * float(state.auto_diag_spin_steps_red) / max(1.0, float(state.auto_diag_steps_red)))
        state.auto_diag_spin_pct_blue = int(100.0 * float(state.auto_diag_spin_steps_blue) / max(1.0, float(state.auto_diag_steps_blue)))
        state.auto_diag_locked = True
