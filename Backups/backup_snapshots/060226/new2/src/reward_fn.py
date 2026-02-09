# \\syno44cdt\56AD\Noah\RL\abu experiments\Dojo\src\reward_fn.py
from __future__ import annotations

import math
from typing import Any

# Single source of truth for reward knobs:
#   src.reward_shaping.RewardWeights
from src.reward_shaping import RewardWeights, DEFAULT_REWARD_WEIGHTS


def compute_reward(env: Any, weights: RewardWeights | None = None) -> float:
    """
    Compute and return per-step reward for DecodeEnv.

    Conventions:
    - Penalty weights are positive magnitudes and are SUBTRACTED here.
    - Avoid double-counting scoring events:
        * If hero_shot_scored increases on a step, we do NOT also pay score_delta for that same step.
          (shot_scored is the scoring reward for shot events; score_delta remains for other score changes.)

    Notes:
    - Uses privileged state for dense shaping (nearest artifact, goal distance). This is intentional for training stability.
    - New conversion shaping terms:
        * carry_step: per-step penalty while holding
        * enter_launch_legal: one-time bonus per carry-cycle upon first entering legal launch state while holding
        * enter_shot_ready: one-time bonus per carry-cycle upon first reaching "shot-ready" state while holding
    """
    w = weights if weights is not None else getattr(env, "reward_w", None) or DEFAULT_REWARD_WEIGHTS

    # Controlled robot (hero)
    robot = env.state.robots[env.controlled_robot_idx]
    cfg = env.cfg
    reward = 0.0

    # ---------- Helpers ----------
    def _delta_counter(attr: str) -> float:
        prev_attr = f"_prev_{attr}"
        prev_val = float(getattr(env, prev_attr, 0.0))
        cur_val = float(getattr(env, attr, 0.0))
        setattr(env, prev_attr, cur_val)
        d = cur_val - prev_val
        return d if d > 0.0 else 0.0

    def _alliance_name() -> str:
        a = getattr(robot, "alliance", None)
        return getattr(a, "name", str(a))

    def _goal_pos():
        is_red = (_alliance_name() == "RED")
        return cfg.field.RED_GOAL_POS if is_red else cfg.field.BLUE_GOAL_POS

    def _angle_diff(a: float, b: float) -> float:
        # smallest signed diff between angles
        return (a - b + math.pi) % (2 * math.pi) - math.pi

    # ---------- Task deltas (hero counters) ----------
    d_pick_success = _delta_counter("hero_pick_success")
    d_shot_attempt = _delta_counter("hero_shot_attempts")
    d_shot_scored = _delta_counter("hero_shot_scored")

    # ---------- Score delta (our alliance only) ----------
    prev_red = float(getattr(env, "_last_red_score", 0.0))
    prev_blue = float(getattr(env, "_last_blue_score", 0.0))
    cur_red = float(env.state.red_score)
    cur_blue = float(env.state.blue_score)

    if _alliance_name() == "RED":
        dscore = cur_red - prev_red
    else:
        dscore = cur_blue - prev_blue

    # Avoid double-counting scoring events:
    if d_shot_scored <= 0.0:
        reward += float(w.score_delta) * float(dscore)

    env._last_red_score = cur_red
    env._last_blue_score = cur_blue

    # ---------- Held count ----------
    prev_held = int(getattr(env, "_prev_artifacts_held", 0))
    cur_held = int(len(robot.artifacts_held))
    d_held = cur_held - prev_held
    env._prev_artifacts_held = cur_held

    # Reset carry-cycle flags when not holding
    if cur_held <= 0:
        setattr(env, "_carry_entered_launch_legal", False)
        setattr(env, "_carry_entered_shot_ready", False)
        # also reset goal distance memory so it doesn't leak across cycles
        setattr(env, "_prev_dist_to_goal", float("inf"))

    # ---------- Navigation shaping ----------
    # If NOT holding: progress toward nearest artifact
    # If holding: progress toward alliance goal
    if float(w.approach_artifact) != 0.0:
        fs = float(cfg.field.FIELD_SIZE)

        if cur_held <= 0:
            nearest_dist = float("inf")
            for a in env.state.artifacts:
                # in-field only
                if 0.0 <= a.x <= fs and 0.0 <= a.y <= fs:
                    d = math.hypot(float(a.x) - float(robot.x), float(a.y) - float(robot.y))
                    if d < nearest_dist:
                        nearest_dist = d

            if math.isfinite(nearest_dist):
                prev_dist = float(getattr(env, "_prev_dist_to_artifact", float("inf")))
                if math.isfinite(prev_dist) and nearest_dist < prev_dist:
                    reward += float(w.approach_artifact) * float(prev_dist - nearest_dist)
                env._prev_dist_to_artifact = nearest_dist
        else:
            gx, gy = _goal_pos()
            dist_goal = math.hypot(float(gx) - float(robot.x), float(gy) - float(robot.y))
            prev_goal = float(getattr(env, "_prev_dist_to_goal", float("inf")))
            if math.isfinite(prev_goal) and dist_goal < prev_goal:
                reward += float(w.approach_artifact) * float(prev_goal - dist_goal)
            env._prev_dist_to_goal = dist_goal

    # ---------- Held-count gain shaping ----------
    if d_held > 0 and float(w.held_gain) != 0.0:
        reward += float(w.held_gain) * float(d_held)

    # ---------- Conversion / anti-stall shaping ----------
    if cur_held > 0:
        if float(w.carry_step) != 0.0:
            reward -= float(w.carry_step)

        # One-time "entered legal launch" bonus per carry-cycle
        if float(w.enter_launch_legal) != 0.0 and not bool(getattr(env, "_carry_entered_launch_legal", False)):
            try:
                is_legal = bool(env._launch_is_legal(robot))
            except Exception:
                is_legal = False
            if is_legal:
                reward += float(w.enter_launch_legal)
                setattr(env, "_carry_entered_launch_legal", True)

        # One-time "shot ready" bonus per carry-cycle (legal + in range + aligned)
        if float(w.enter_shot_ready) != 0.0 and not bool(getattr(env, "_carry_entered_shot_ready", False)):
            try:
                is_legal = bool(env._launch_is_legal(robot))
            except Exception:
                is_legal = False
            if is_legal:
                gx, gy = _goal_pos()
                dist = math.hypot(float(gx) - float(robot.x), float(gy) - float(robot.y))
                angle_to_goal = math.atan2(float(gy) - float(robot.y), float(gx) - float(robot.x))
                angle_err = abs(_angle_diff(angle_to_goal, float(robot.angle)))
                in_range = dist < float(cfg.physics.LAUNCH_RANGE)
                aligned = angle_err < float(cfg.physics.LAUNCH_ANGLE_TOLERANCE)
                if in_range and aligned:
                    reward += float(w.enter_shot_ready)
                    setattr(env, "_carry_entered_shot_ready", True)

    # ---------- Hero task shaping ----------
    if d_pick_success > 0.0 and float(w.pick_success) != 0.0:
        reward += float(w.pick_success) * float(d_pick_success)

    if d_shot_attempt > 0.0 and float(w.shot_attempt) != 0.0:
        reward += float(w.shot_attempt) * float(d_shot_attempt)

    if d_shot_scored > 0.0 and float(w.shot_scored) != 0.0:
        reward += float(w.shot_scored) * float(d_shot_scored)

    # ---------- Penalties (hero counters) ----------
    d_illegal = _delta_counter("hero_illegal_throws")
    if d_illegal > 0.0 and float(w.illegal_throw) != 0.0:
        reward -= float(w.illegal_throw) * float(d_illegal)

    d_fouls = _delta_counter("hero_contact_fouls")
    if d_fouls > 0.0 and float(w.contact_foul) != 0.0:
        reward -= float(w.contact_foul) * float(d_fouls)

    d_stuck = _delta_counter("hero_stuck_steps")
    if d_stuck > 0.0 and float(w.stuck_step) != 0.0:
        reward -= float(w.stuck_step) * float(d_stuck)

    d_spin = _delta_counter("hero_spin_steps")
    if d_spin > 0.0 and float(w.spin_step) != 0.0:
        reward -= float(w.spin_step) * float(d_spin)

    # ---------- Safety ----------
    if not math.isfinite(reward):
        return 0.0
    return float(reward)
