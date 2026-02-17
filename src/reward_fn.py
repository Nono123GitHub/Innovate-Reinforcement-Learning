# src/reward_fn.py
"""
Reward computation for DECODE RL environment.

VERSION 3 (aligned with RewardWeights V5):
- Advanced navigation: orientation-gated approach, anti-reverse, ready zone
- Carry urgency multiplier: 1.0→1.0→2.5→5.0 for held counts 0-3
- Bulletproof dry fire detection with comprehensive evidence checking
- Anti-exploit: angle gating, target flicker prevention, state management
- Optional debug logging: DECODE_REWARD_DEBUG=1

All shaping weights come from src.reward_shaping.RewardWeights.
This module computes per-step rewards based on state changes.
"""
from __future__ import annotations

import math
import os
from typing import Any, Tuple

# Enable debug logging with environment variable: DECODE_REWARD_DEBUG=1
DEBUG = os.environ.get("DECODE_REWARD_DEBUG", "0") == "1"

# Single source of truth for reward knobs:
from src.reward_shaping import RewardWeights, DEFAULT_REWARD_WEIGHTS


# ---------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------

def _alliance_name(alliance_obj: Any) -> str:
    name = getattr(alliance_obj, "name", None)
    if isinstance(name, str) and name:
        return name
    return str(alliance_obj)


def _goal_pos_for_robot(env: Any, robot: Any) -> Tuple[float, float]:
    field = env.cfg.field
    if _alliance_name(getattr(robot, "alliance", "")) == "RED":
        gx, gy = field.RED_GOAL_POS
    else:
        gx, gy = field.BLUE_GOAL_POS
    return float(gx), float(gy)


def _normalize_angle(angle: float) -> float:
    """Wrap *angle* into the range (-pi, pi]."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _is_launch_legal(env: Any, robot: Any) -> bool:
    fn = getattr(env, "_launch_is_legal", None)
    if callable(fn):
        try:
            return bool(fn(robot))
        except Exception:
            return False
    return False


def _is_shot_ready(env: Any, robot: Any) -> bool:
    if not _is_launch_legal(env, robot):
        return False

    gx, gy = _goal_pos_for_robot(env, robot)
    dx = gx - float(robot.x)
    dy = gy - float(robot.y)
    dist = math.hypot(dx, dy)

    phy = env.cfg.physics
    max_range = float(getattr(phy, "LAUNCH_RANGE", 0.0))
    if max_range > 0.0 and dist > max_range:
        return False

    angle_to_goal = math.atan2(dy, dx)
    cur_angle = float(getattr(robot, "angle", 0.0))
    angle_diff = _normalize_angle(angle_to_goal - cur_angle)

    tol = float(getattr(phy, "LAUNCH_ANGLE_TOLERANCE", math.pi))
    return abs(angle_diff) <= tol


# ---------------------------------------------------------------
# Main reward function
# ---------------------------------------------------------------

def compute_reward(env: Any, weights: RewardWeights | None = None) -> float:
    """
    Compute and return per-step reward for DecodeEnv.

    REWARD HIERARCHY (V5):
    1. Scoring (shot_scored × load_bonus): 20-60 reward - DOMINANT
    2. Pickup (held_gain): 7.5 per artifact - KEY MILESTONE
    3. Navigation (approach/orient): Dense breadcrumbs, urgency-scaled
    4. Penalties: dry_fire=-10, fouls/illegal=-1, dense behavior shaping
    """
    w = weights if weights is not None else getattr(env, "reward_w", None) or DEFAULT_REWARD_WEIGHTS

    robot = env.state.robots[env.controlled_robot_idx]
    reward = 0.0

    # Helper: compute positive deltas for counters
    def _delta_counter(attr: str) -> float:
        prev_attr = f"_prev_{attr}"
        prev_val = float(getattr(env, prev_attr, 0.0))
        cur_val = float(getattr(env, attr, 0.0))
        setattr(env, prev_attr, cur_val)
        d = cur_val - prev_val
        return d if d > 0.0 else 0.0

    # Task deltas from hero counters
    d_shot_attempt = _delta_counter("hero_shot_attempts")
    d_shot_scored = _delta_counter("hero_shot_scored")
    d_illegal = _delta_counter("hero_illegal_throws")
    d_fouls = _delta_counter("hero_contact_fouls")
    d_stuck = _delta_counter("hero_stuck_steps")
    d_spin = _delta_counter("hero_spin_steps")

    # Artifact counts (prev_held needed before update for load_bonus calculation)
    held_count = int(len(robot.artifacts_held))
    prev_held = int(getattr(env, "_prev_artifacts_held", 0))

    # Carry urgency: scales goal-seeking rewards by held count (0,1→1.0, 2→2.5, 3→5.0)
    # Applied to: orientation_target, approach_target, carry_step, ready_zone
    _CARRY_URGENCY = (1.0, 1.0, 2.5, 5.0)
    carry_urgency = _CARRY_URGENCY[min(held_count, 3)]

    # Score delta - DISABLED in V5 (redundant + delayed credit assignment)
    prev_red = float(getattr(env, "_last_red_score", 0.0))
    prev_blue = float(getattr(env, "_last_blue_score", 0.0))
    cur_red = float(env.state.red_score)
    cur_blue = float(env.state.blue_score)

    if _alliance_name(getattr(robot, "alliance", "")) == "RED":
        dscore = cur_red - prev_red
    else:
        dscore = cur_blue - prev_blue

    if d_shot_scored <= 0.0:  # Avoid double-count with shot_scored
        reward += float(getattr(w, "score_delta", 0.0)) * float(dscore)

    env._last_red_score = cur_red
    env._last_blue_score = cur_blue

    # Leave earned - one-time milestone
    leave_w = float(getattr(w, "leave_earned", 0.0))
    if leave_w != 0.0:
        cur_leave = bool(getattr(robot, "leave_earned", False))
        prev_leave = bool(getattr(env, "_prev_leave_earned", False))
        if cur_leave and not prev_leave:
            reward += leave_w
        env._prev_leave_earned = cur_leave

    # NAVIGATION: Dynamic targeting (carrying→goal, empty→nearest artifact)
    rx = float(robot.x)
    ry = float(robot.y)
    robot_angle = float(getattr(robot, "angle", 0.0))

    tx: float | None = None
    ty: float | None = None
    target_key: str = "none"  # Unique ID for anti-flicker logic

    if held_count > 0:
        # Carrying: target is goal/launch zone
        tx, ty = _goal_pos_for_robot(env, robot)
        target_key = "goal"
    else:
        # Empty: target is nearest on-field artifact
        fs = float(env.cfg.field.FIELD_SIZE)
        nearest_dist = float("inf")
        nx: float | None = None
        ny: float | None = None
        for a in env.state.artifacts:
            ax = float(a.x)
            ay = float(a.y)
            if 0.0 <= ax <= fs and 0.0 <= ay <= fs:
                d = math.hypot(ax - rx, ay - ry)
                if d < nearest_dist:
                    nearest_dist = d
                    nx = ax
                    ny = ay
        if nx is not None and ny is not None:
            tx = nx
            ty = ny
            target_key = f"art:{nx:.4f},{ny:.4f}"  # Unique ID prevents flicker exploit

    # Reset distance cache on target change (anti-flicker, anti-oscillation)
    prev_target_key = str(getattr(env, "_prev_target_key", "none"))
    if target_key != prev_target_key:
        env._prev_dist_to_target = float("inf")
    env._prev_target_key = target_key

    # Apply navigation shaping if valid target exists
    if tx is not None and ty is not None:
        dx_target = tx - rx
        dy_target = ty - ry
        dist_to_target = math.hypot(dx_target, dy_target)

        angle_to_target = math.atan2(dy_target, dx_target)
        angle_error = abs(_normalize_angle(angle_to_target - robot_angle))

        # Orientation: smooth gradient (1.0 aligned → 0.0 opposite), urgency-scaled
        orient_w = float(getattr(w, "orientation_target", 0.0))
        if orient_w != 0.0 and dist_to_target > 1e-6:
            reward += orient_w * carry_urgency * (1.0 - (angle_error / math.pi))

        # Approach: distance progress, gated by angle (<45°), urgency-scaled
        approach_w = float(getattr(w, "approach_target", 0.0))
        if approach_w != 0.0 and math.isfinite(dist_to_target):
            prev_dist = float(getattr(env, "_prev_dist_to_target", float("inf")))
            if math.isfinite(prev_dist):
                dist_delta = prev_dist - dist_to_target
                if dist_delta > 0.0 and angle_error < (math.pi / 4.0):  # Anti-circle gate
                    reward += approach_w * carry_urgency * dist_delta
            env._prev_dist_to_target = dist_to_target
    else:
        env._prev_dist_to_target = float("inf")

    # Backward penalty - longitudinal velocity check (v_fwd = projection onto heading)
    backward_w = float(getattr(w, "backward_penalty", 0.0))
    if backward_w != 0.0:
        vx = float(getattr(robot, "vx", 0.0))
        vy = float(getattr(robot, "vy", 0.0))
        v_fwd = vx * math.cos(robot_angle) + vy * math.sin(robot_angle)
        bv_thresh = float(getattr(w, "backward_velocity_thresh", 0.5))
        if v_fwd < -bv_thresh:
            reward -= backward_w

    # Held gain - reward when artifact count increases
    cur_held = held_count
    d_held = cur_held - prev_held
    held_gain = float(getattr(w, "held_gain", 0.0))
    if d_held > 0 and held_gain != 0.0:
        reward += held_gain * float(d_held)

    env._prev_artifacts_held = cur_held

    # Carry cycle - time penalty + one-time enter bonuses (anti-double-dip state tracking)
    carry_step_pen = float(getattr(w, "carry_step", 0.0))
    enter_launch_bonus = float(getattr(w, "enter_launch_legal", 0.0))
    enter_ready_bonus = float(getattr(w, "enter_shot_ready", 0.0))

    if cur_held > 0:
        if not bool(getattr(env, "_carrycycle_active", False)):
            env._carrycycle_active = True
            env._carrycycle_enter_launch_paid = False
            env._carrycycle_enter_ready_paid = False

        if carry_step_pen != 0.0:
            reward -= carry_step_pen * carry_urgency

        if enter_launch_bonus != 0.0:
            if _is_launch_legal(env, robot) and not bool(getattr(env, "_carrycycle_enter_launch_paid", False)):
                reward += enter_launch_bonus
                env._carrycycle_enter_launch_paid = True

        if enter_ready_bonus != 0.0:
            if _is_shot_ready(env, robot) and not bool(getattr(env, "_carrycycle_enter_ready_paid", False)):
                reward += enter_ready_bonus
                env._carrycycle_enter_ready_paid = True
    else:
        env._carrycycle_active = False
        env._carrycycle_enter_launch_paid = False
        env._carrycycle_enter_ready_paid = False

    # Ready zone - magnetic reward for staying in launch zone with artifacts, urgency-scaled
    ready_zone_w = float(getattr(w, "ready_zone", 0.0))
    if ready_zone_w != 0.0 and cur_held > 0 and _is_launch_legal(env, robot):
        reward += ready_zone_w * carry_urgency

    # Dry fire detection - 4-way evidence check (prev_held, d_held, scored, illegal)
    attempt_w = float(getattr(w, "shot_attempt", 0.0))
    dry_fire_w = float(getattr(w, "dry_fire", 0.0))

    if d_shot_attempt > 0.0:
        had_ammo_evidence = (
            prev_held > 0 or      # Had ammo at start
            d_held < 0 or         # Inventory decreased
            d_shot_scored > 0 or  # Scored a goal
            d_illegal > 0         # Illegal throw (wrong spot)
        )

        if had_ammo_evidence:
            d_legal_attempts = float(d_shot_attempt - d_illegal)
            if attempt_w != 0.0 and d_legal_attempts > 0.0:
                reward += attempt_w * d_legal_attempts

            if DEBUG:
                print(f"[REWARD] LEGIT SHOT: prev_held={prev_held}, d_held={d_held}, "
                      f"scored={d_shot_scored}, illegal={d_illegal}")
        else:
            # Dry fire - no ammo but pressed launch (anti-spam penalty)
            if dry_fire_w != 0.0:
                reward -= dry_fire_w * float(d_shot_attempt)

                if DEBUG:
                    print(f"[REWARD] DRY FIRE PENALTY: -{dry_fire_w * d_shot_attempt} "
                          f"(prev_held={prev_held}, cur_held={cur_held})")

    # Shot scored - scaled by load_bonus (prev_held) to incentivize full-load scoring
    scored_w = float(getattr(w, "shot_scored", 0.0))
    if d_shot_scored > 0.0 and scored_w != 0.0:
        load_bonus = float(max(prev_held, 1))
        reward += scored_w * load_bonus * float(d_shot_scored)

    # Penalties - sparse (illegal, foul) and dense (stuck, spin)
    illegal_w = float(getattr(w, "illegal_throw", 0.0))
    if d_illegal > 0.0 and illegal_w != 0.0:
        reward -= illegal_w * float(d_illegal)

    foul_w = float(getattr(w, "contact_foul", 0.0))
    if d_fouls > 0.0 and foul_w != 0.0:
        reward -= foul_w * float(d_fouls)

    stuck_w = float(getattr(w, "stuck_step", 0.0))
    if d_stuck > 0.0 and stuck_w != 0.0:
        reward -= stuck_w * float(d_stuck)

    spin_w = float(getattr(w, "spin_step", 0.0))
    if d_spin > 0.0 and spin_w != 0.0:
        reward -= spin_w * float(d_spin)

    # Safety check
    if not math.isfinite(reward):
        return 0.0
    return float(reward)
