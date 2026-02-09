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

    Rules:
    - All shaping values come from src.reward_shaping.RewardWeights (no alternate schemas).
    - Penalty weights are positive magnitudes and are SUBTRACTED here.
    - No double-counting scoring events:
        * If hero_shot_scored increases on a step, we do NOT also pay score_delta for that same step.
          (shot_scored is the scoring reward for shot events; score_delta remains for other score changes.)

    This function updates env "prev" fields used to compute deltas.
    """
    w = weights if weights is not None else getattr(env, "reward_w", None) or DEFAULT_REWARD_WEIGHTS

    # Controlled robot (hero)
    robot = env.state.robots[env.controlled_robot_idx]
    reward = 0.0

    # ---------- Helpers ----------
    def _delta_counter(attr: str) -> float:
        prev_attr = f"_prev_{attr}"
        prev_val = float(getattr(env, prev_attr, 0.0))
        cur_val = float(getattr(env, attr, 0.0))
        setattr(env, prev_attr, cur_val)
        d = cur_val - prev_val
        return d if d > 0.0 else 0.0

    # ---------- Task deltas (hero counters) ----------
    d_pick_success = _delta_counter("hero_pick_success")
    d_shot_attempt = _delta_counter("hero_shot_attempts")
    d_shot_scored = _delta_counter("hero_shot_scored")

    # ---------- Score delta (our alliance only) ----------
    prev_red = float(getattr(env, "_last_red_score", 0.0))
    prev_blue = float(getattr(env, "_last_blue_score", 0.0))
    cur_red = float(env.state.red_score)
    cur_blue = float(env.state.blue_score)

    alliance_name = getattr(robot.alliance, "name", str(robot.alliance))
    if alliance_name == "RED":
        dscore = cur_red - prev_red
    else:
        dscore = cur_blue - prev_blue

    # Avoid double-counting scoring events:
    # If a shot was scored this step, rely on w.shot_scored (do not also pay w.score_delta).
    if d_shot_scored <= 0.0:
        reward += float(w.score_delta) * float(dscore)

    # Update score memory for next step
    env._last_red_score = cur_red
    env._last_blue_score = cur_blue

    # ---------- Navigation shaping: progress toward nearest artifact ----------
    if float(len(robot.artifacts_held)) < 3.0 and float(w.approach_artifact) != 0.0:
        fs = float(env.cfg.field.FIELD_SIZE)
        nearest_dist = float("inf")
        for a in env.state.artifacts:
            if 0.0 <= a.x <= fs and 0.0 <= a.y <= fs:
                d = math.hypot(float(a.x) - float(robot.x), float(a.y) - float(robot.y))
                if d < nearest_dist:
                    nearest_dist = d

        if math.isfinite(nearest_dist):
            prev_dist = float(getattr(env, "_prev_dist_to_artifact", float("inf")))
            if math.isfinite(prev_dist) and nearest_dist < prev_dist:
                reward += float(w.approach_artifact) * float(prev_dist - nearest_dist)
            env._prev_dist_to_artifact = nearest_dist

    # ---------- Held-count gain shaping ----------
    prev_held = int(getattr(env, "_prev_artifacts_held", 0))
    cur_held = int(len(robot.artifacts_held))
    d_held = cur_held - prev_held
    if d_held > 0 and float(w.held_gain) != 0.0:
        reward += float(w.held_gain) * float(d_held)
    env._prev_artifacts_held = cur_held
    # ---------- Conversion shaping (reduce hoarding; encourage safe shooting) ----------
    if cur_held > 0:
        # Mild per-step carry penalty discourages "pick then spin forever"
        if float(getattr(w, "carry_step", 0.0)) != 0.0:
            reward -= float(w.carry_step)

        # One-time episode bonuses for getting into a good shooting state
        launch_is_legal = False
        launch_is_legal_fn = getattr(env, "_launch_is_legal", None)
        if callable(launch_is_legal_fn):
            try:
                launch_is_legal = bool(launch_is_legal_fn(robot))
            except Exception:
                launch_is_legal = False

        # Ready-to-score state (legal zone + range + roughly facing goal)
        is_red = (getattr(robot.alliance, "name", str(robot.alliance)) == "RED")
        goal_pos = env.cfg.field.RED_GOAL_POS if is_red else env.cfg.field.BLUE_GOAL_POS
        dxg = float(goal_pos[0]) - float(robot.x)
        dyg = float(goal_pos[1]) - float(robot.y)
        dist_to_goal = math.hypot(dxg, dyg)
        angle_to_goal = math.atan2(dyg, dxg)
        angle_diff = abs((angle_to_goal - float(robot.angle) + math.pi) % (2.0 * math.pi) - math.pi)

        try:
            launch_range = float(env.cfg.physics.LAUNCH_RANGE)
            launch_tol = float(env.cfg.physics.LAUNCH_ANGLE_TOLERANCE)
        except Exception:
            launch_range = float("inf")
            launch_tol = float("inf")

        shot_ready = bool(launch_is_legal and (dist_to_goal < launch_range) and (angle_diff < (launch_tol * 1.5)))

        if launch_is_legal and (not bool(getattr(env, "_hit_launch_legal", False))) and float(getattr(w, "enter_launch_legal", 0.0)) != 0.0:
            reward += float(w.enter_launch_legal)
            env._hit_launch_legal = True

        if shot_ready and (not bool(getattr(env, "_hit_shot_ready", False))) and float(getattr(w, "enter_shot_ready", 0.0)) != 0.0:
            reward += float(w.enter_shot_ready)
            env._hit_shot_ready = True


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
