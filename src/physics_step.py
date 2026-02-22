"""
physics_step.py - Centralized robot motion integration + collision resolution.

This module contains the "physics core" of the DECODE environment:
- Momentum smoothing (desired_v/desired_w -> velocity_x/angular_velocity)
- Pose integration (angle, then x/y along heading)
- Wall clamping to field bounds
- Robot-robot collision separation (simple push-apart)

Design goals:
- Keep robotzoo_3_7.py step() readable.
- Preserve the exact behavior of the original inline implementation.
- Minimal dependencies: operates on the Robot objects in-place.

The environment remains responsible for:
- Actions -> desired_v/desired_w (already set before calling here)
- Diagnostics counters and logs
- Foul logic (can be attached via on_collision_pair callback)
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Tuple

from src.decode_types import Config, Robot

CollisionCallback = Callable[[int, int, Robot, Robot], None]

def _apply_ramp_block(r: Robot, cfg: Config) -> None:
    """Hard constraint: robot footprint may NOT overlap either ramp rectangle.

    Implementation: if the robot AABB overlaps the ramp AABB, push it out along X
    (ramps are vertical strips at the left/right walls). This is applied after
    integration and after collision separation.
    """
    half = cfg.field.ROBOT_SIDE / 2.0

    def _push_out(ramp_rect: Tuple[float, float, float, float]) -> None:
        rx, ry, rw, rh = ramp_rect
        left, bottom, right, top = rx, ry, rx + rw, ry + rh
        rl, rr, rb, rt = r.x - half, r.x + half, r.y - half, r.y + half
        if (rr > left) and (rl < right) and (rt > bottom) and (rb < top):
            # Push out along X away from the ramp strip
            if left <= 1e-6:  # BLUE ramp at left wall
                r.x = right + half + 1e-6
            else:             # RED ramp at right wall
                r.x = left - half - 1e-6

    _push_out(cfg.field.BLUE_RAMP_RECT)
    _push_out(cfg.field.RED_RAMP_RECT)


def integrate_and_collide(
    *,
    robots: List[Robot],
    cfg: Config,
    dt: float,
    on_collision_pair: Optional[CollisionCallback] = None,
) -> Dict[str, List]:
    """
    Integrate robot motion and resolve collisions in-place.

    Args:
        robots: List of Robot objects (mutated in-place).
        cfg: Global Config (field + physics used here).
        dt: Simulation timestep.
        on_collision_pair: Optional callback invoked *before* resolving a collision pair.
            Signature: (i, j, r1, r2). Called only for pairs that satisfy:
              dist < (2*ROBOT_RADIUS) and dist > 0.001
            This is used by the environment to apply rule/diagnostic logic (e.g., contact fouls)
            without embedding that logic here.

    Returns:
        dict with:
          - "wall_clamped_indices": list[int] of robots that were clamped this step
          - "collision_pairs": list[tuple[int,int]] of collision pairs detected this step
    """
    # ---- Momentum smoothing ----
    alpha = cfg.physics.MOMENTUM_FACTOR
    for r in robots:
        r.velocity_x = (1 - alpha) * r.desired_v + alpha * r.velocity_x
        r.angular_velocity = (1 - alpha) * r.desired_w + alpha * r.angular_velocity

    # ---- Integrate pose + clamp to bounds ----
    half = cfg.field.ROBOT_SIDE / 2.0
    min_xy = half
    max_xy = cfg.field.FIELD_SIZE - half

    wall_clamped_indices: List[int] = []
    for idx, r in enumerate(robots):
        # Angle update (wrap to [-pi, pi])
        r.angle = (r.angle + r.angular_velocity * dt + math.pi) % (2 * math.pi) - math.pi

        raw_x = r.x + r.velocity_x * dt * math.cos(r.angle)
        raw_y = r.y + r.velocity_x * dt * math.sin(r.angle)

        clamped_x = max(min_xy, min(max_xy, raw_x))
        clamped_y = max(min_xy, min(max_xy, raw_y))

        if (clamped_x != raw_x) or (clamped_y != raw_y):
            wall_clamped_indices.append(idx)

        r.x = clamped_x
        r.y = clamped_y

        # HARD CONSTRAINT: block ramp entry
        _apply_ramp_block(r, cfg)

        # Re-clamp after ramp push
        r.x = max(min_xy, min(max_xy, r.x))
        r.y = max(min_xy, min(max_xy, r.y))

    # ---- Robot-robot collision resolution ----
    collision_pairs: List[Tuple[int, int]] = []
    min_dist = cfg.field.ROBOT_RADIUS * 2.0

    n = len(robots)

    # Snapshot positions before collision loop so we can cap total push per robot.
    # Without this, a robot caught between N robots receives N × per-pair push, which
    # stacks and can far exceed the teleport_bound (e.g. 3-way push: 3 × 3.0 = 9.0 extra).
    pre_col_x = [r.x for r in robots]
    pre_col_y = [r.y for r in robots]

    for i in range(n):
        for j in range(i + 1, n):
            r1, r2 = robots[i], robots[j]
            dx = r1.x - r2.x
            dy = r1.y - r2.y
            dist = math.hypot(dx, dy)

            if dist < min_dist and dist > 0.001:
                collision_pairs.append((i, j))

                if on_collision_pair is not None:
                    on_collision_pair(i, j, r1, r2)

                overlap = min_dist - dist
                nx = dx / dist
                ny = dy / dist
                # Per-pair push: half the overlap, no cap needed here since we cap
                # the per-robot TOTAL push below.
                push = overlap * 0.5

                r1.x += nx * push
                r1.y += ny * push
                r2.x -= nx * push
                r2.y -= ny * push

    # Cap TOTAL push displacement per robot.
    # Budget: teleport_bound (MOVE_SPEED*DT*1.75 = 8.4) - max_vel_displacement (4.8) = 3.6.
    # Use 3.0 for a 0.6-unit margin, matching the original per-pair intent.
    _PUSH_CAP = 3.0
    for i, r in enumerate(robots):
        pdx = r.x - pre_col_x[i]
        pdy = r.y - pre_col_y[i]
        push_mag = math.hypot(pdx, pdy)
        if push_mag > _PUSH_CAP and push_mag > 1e-9:
            scale = _PUSH_CAP / push_mag
            r.x = pre_col_x[i] + pdx * scale
            r.y = pre_col_y[i] + pdy * scale

    
    # Final clamp after collision pushes + HARD CONSTRAINT ramp block
    for r in robots:
        _apply_ramp_block(r, cfg)
        r.x = max(min_xy, min(max_xy, r.x))
        r.y = max(min_xy, min(max_xy, r.y))

    return {
        "wall_clamped_indices": wall_clamped_indices,
        "collision_pairs": collision_pairs,
    }
