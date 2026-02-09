"""src.robot_interaction

Implements a simplified subset of DECODE robot-robot interaction rules (G420–G427).

Design goals:
- Keep rule logic out of the engine loop.
- Count protected-zone contact fouls once per *contact episode* (user-selected).
- Keep pinning logic stable for RL by assessing at most one pin foul per episode.

Notes / simplifications:
- This module triggers only on *robot-robot collision pairs* supplied by physics_step.
- Protected-zone membership uses the robot CENTER point (user-selected).
- Pinning is approximated from sustained contact + "pushing component" of desired motion.
"""

from __future__ import annotations

import math
from typing import Optional, Set, Tuple

from src.decode_types import Alliance, GamePeriod, GameState, Config, Robot


def _in_rect_xywh(x: float, y: float, rect: Tuple[float, float, float, float]) -> bool:
    rx, ry, rw, rh = rect
    return (rx <= x <= (rx + rw)) and (ry <= y <= (ry + rh))


def _time_remaining(state: GameState, cfg: Config) -> float:
    total = float(cfg.physics.AUTO_TIME + cfg.physics.TRANSITION_TIME + cfg.physics.TELEOP_TIME)
    return max(0.0, total - float(state.time_elapsed))


def _in_own_gate_zone(r: Robot, cfg: Config) -> bool:
    rect = cfg.field.RED_GATE_ZONE_RECT if r.alliance == Alliance.RED else cfg.field.BLUE_GATE_ZONE_RECT
    return _in_rect_xywh(float(r.x), float(r.y), rect)


def _in_own_secret_tunnel(r: Robot, cfg: Config) -> bool:
    rect = cfg.field.RED_SECRET_TUNNEL_RECT if r.alliance == Alliance.RED else cfg.field.BLUE_SECRET_TUNNEL_RECT
    return _in_rect_xywh(float(r.x), float(r.y), rect)


def _in_own_loading_zone(r: Robot, cfg: Config) -> bool:
    rect = cfg.field.RED_LOADING_RECT if r.alliance == Alliance.RED else cfg.field.BLUE_LOADING_RECT
    return _in_rect_xywh(float(r.x), float(r.y), rect)


def _in_own_base_zone(r: Robot, cfg: Config) -> bool:
    f = cfg.field
    bx, by = (f.RED_BASE_X, f.RED_BASE_Y) if r.alliance == Alliance.RED else (f.BLUE_BASE_X, f.BLUE_BASE_Y)
    return (bx[0] <= float(r.x) <= bx[1]) and (by[0] <= float(r.y) <= by[1])


def _add_minor_foul(state: GameState, offender_alliance: Alliance) -> None:
    if offender_alliance == Alliance.RED:
        state.red_minor_fouls += 1
    else:
        state.blue_minor_fouls += 1


def _add_major_foul(state: GameState, offender_alliance: Alliance) -> None:
    if offender_alliance == Alliance.RED:
        state.red_major_fouls += 1
    else:
        state.blue_major_fouls += 1


def _pusher_index_for_pair(i: int, j: int, r1: Robot, r2: Robot) -> Optional[int]:
    """Choose which robot is more likely to be "pushing" during contact.

    Heuristic: compute the forward push component toward the other robot using:
        push = max(0, desired_v) * cos(angle_diff_to_other)
    The robot with larger push is considered the pusher.
    """
    dx12 = float(r2.x - r1.x)
    dy12 = float(r2.y - r1.y)
    ang12 = math.atan2(dy12, dx12)
    diff1 = (ang12 - float(r1.angle) + math.pi) % (2 * math.pi) - math.pi
    push1 = max(0.0, float(r1.desired_v)) * max(0.0, math.cos(diff1))

    dx21 = -dx12
    dy21 = -dy12
    ang21 = math.atan2(dy21, dx21)
    diff2 = (ang21 - float(r2.angle) + math.pi) % (2 * math.pi) - math.pi
    push2 = max(0.0, float(r2.desired_v)) * max(0.0, math.cos(diff2))

    if push1 <= 1e-6 and push2 <= 1e-6:
        return None
    return i if push1 >= push2 else j


def handle_collision_pair(
    *,
    state: GameState,
    cfg: Config,
    r1: Robot,
    r2: Robot,
    i: int,
    j: int,
    dt: float,
    new_pairs: Set[Tuple[int, int]],
) -> None:
    """Process one opposing-alliance collision pair for TELEOP robot-interaction rules."""
    if state.period != GamePeriod.TELEOPERATED:
        return
    if r1.alliance == r2.alliance:
        return

    pair = (i, j)
    new_pairs.add(pair)

    # One-time-per-contact-episode protected-zone fouls.
    new_contact = (pair not in state.ri_active_pairs)

    if new_contact:
        # G424: Gate zone protection (MINOR) - contact with a robot fully in its own gate zone.
        if _in_own_gate_zone(r1, cfg):
            _add_minor_foul(state, r2.alliance)
        if _in_own_gate_zone(r2, cfg):
            _add_minor_foul(state, r1.alliance)

        # G425: Secret tunnel protection (MINOR)
        if _in_own_secret_tunnel(r1, cfg):
            _add_minor_foul(state, r2.alliance)
        if _in_own_secret_tunnel(r2, cfg):
            _add_minor_foul(state, r1.alliance)

        # G426: Loading zone protection (MINOR)
        if _in_own_loading_zone(r1, cfg):
            _add_minor_foul(state, r2.alliance)
        if _in_own_loading_zone(r2, cfg):
            _add_minor_foul(state, r1.alliance)

        # G427: Base zone protection (last 20s) - MAJOR + award base full credit to protected robot.
        if _time_remaining(state, cfg) <= 20.0:
            if _in_own_base_zone(r1, cfg):
                _add_major_foul(state, r2.alliance)
                r1.base_full_awarded = True
            if _in_own_base_zone(r2, cfg):
                _add_major_foul(state, r1.alliance)
                r2.base_full_awarded = True

        # Initialize pin timer for this new contact episode.
        state.ri_pin_timers[pair] = 0.0
        state.ri_pin_foul_counts[pair] = 0

    # G422: Pinning (simplified) - if contact persists for 3s, assess ONE MINOR foul per episode.
    # This is intentionally conservative to avoid foul explosions during RL.
    t = float(state.ri_pin_timers.get(pair, 0.0)) + float(dt)
    state.ri_pin_timers[pair] = t

    if t >= 3.0 and int(state.ri_pin_foul_counts.get(pair, 0)) == 0:
        pusher_idx = _pusher_index_for_pair(i, j, r1, r2)
        if pusher_idx is not None:
            offender = r1 if pusher_idx == i else r2
            _add_minor_foul(state, offender.alliance)
            state.ri_pin_foul_counts[pair] = 1


def finalize_step(state: GameState, new_pairs: Set[Tuple[int, int]]) -> None:
    """Finalize TELEOP robot-interaction bookkeeping after physics collisions for the step."""
    # Clear timers for pairs that are no longer in contact.
    stale = [p for p in state.ri_pin_timers.keys() if p not in new_pairs]
    for p in stale:
        state.ri_pin_timers.pop(p, None)
        state.ri_pin_foul_counts.pop(p, None)

    state.ri_active_pairs = set(new_pairs)
