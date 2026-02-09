# \\syno44cdt\56AD\Noah\RL\abu experiments\Dojo\src\reward_fn.py
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class RewardWeights:
    """
    All reward shaping knobs live here.
    Change these numbers instead of digging in robotzoo_3_7.py.
    """
    # Primary: reward ONLY our alliance score delta (not both)
    score_delta_scale: float = 0.10

    # Shaping: progress toward nearest artifact (only when not full)
    artifact_progress_scale: float = 0.01

    # Shaping: bonus when held count increases this step
    pickup_bonus: float = 0.50

    # Small step cost (set 0.0 to disable)
    time_cost_per_step: float = 0.00

    # Optional shaping/penalties using existing hero counters (defaults OFF)
    shot_scored_bonus: float = 0.00
    shot_attempt_bonus: float = 0.00
    illegal_throw_penalty: float = 0.00
    contact_foul_penalty: float = 0.00
    collision_penalty: float = 0.00
    stuck_step_penalty: float = 0.00
    spin_step_penalty: float = 0.00


DEFAULT_REWARD_WEIGHTS = RewardWeights()


def compute_reward(env, weights: RewardWeights | None = None) -> float:
    """
    Compute and RETURN reward for one step.
    This function updates env 'prev' fields (same as old inline code).
    """
    w = weights if weights is not None else DEFAULT_REWARD_WEIGHTS
    reward = 0.0

    # --- Score delta reward (OUR alliance only) ---
    robot = env.state.robots[env.controlled_robot_idx]

    prev_red = float(getattr(env, "_last_red_score", 0.0))
    prev_blue = float(getattr(env, "_last_blue_score", 0.0))

    cur_red = float(env.state.red_score)
    cur_blue = float(env.state.blue_score)

    # Only reward our own alliance scoring
    alliance_name = getattr(robot.alliance, "name", str(robot.alliance))
    if alliance_name == "RED":
        dscore = cur_red - prev_red
    else:
        dscore = cur_blue - prev_blue

    reward += w.score_delta_scale * dscore

    # --- Artifact progress shaping ---
    if len(robot.artifacts_held) < 3:
        nearest_dist = float("inf")
        fs = env.cfg.field.FIELD_SIZE

        for a in env.state.artifacts:
            if 0.0 <= a.x <= fs and 0.0 <= a.y <= fs:
                dist = math.hypot(a.x - robot.x, a.y - robot.y)
                if dist < nearest_dist:
                    nearest_dist = dist

        if math.isfinite(nearest_dist):
            prev_dist = float(getattr(env, "_prev_dist_to_artifact", float("inf")))
            if math.isfinite(prev_dist) and (nearest_dist < prev_dist):
                reward += w.artifact_progress_scale * (prev_dist - nearest_dist)
            env._prev_dist_to_artifact = nearest_dist

    # --- Held-count pickup bonus  ---
    prev_held = int(getattr(env, "_prev_artifacts_held", 0))
    if len(robot.artifacts_held) > prev_held:
        reward += w.pickup_bonus
    env._prev_artifacts_held = len(robot.artifacts_held)

    # --- Optional: penalties/bonuses from existing hero counters (all default OFF) ---
    def _delta_counter(name: str) -> float:
        prev_name = f"_prev_{name}"
        prev_val = float(getattr(env, prev_name, 0.0))
        cur_val = float(getattr(env, name, 0.0))
        setattr(env, prev_name, cur_val)
        return max(0.0, cur_val - prev_val)
   
    if w.shot_attempt_bonus != 0.0:
        reward += w.shot_attempt_bonus * _delta_counter("hero_shot_attempts")

    if w.shot_scored_bonus != 0.0:
        reward += w.shot_scored_bonus * _delta_counter("hero_shot_scored")

    if w.illegal_throw_penalty != 0.0:
        reward -= w.illegal_throw_penalty * _delta_counter("hero_illegal_throws")

    if w.contact_foul_penalty != 0.0:
        reward -= w.contact_foul_penalty * _delta_counter("hero_contact_fouls")

    if w.collision_penalty != 0.0:
        reward -= w.collision_penalty * _delta_counter("hero_collisions")

    if w.stuck_step_penalty != 0.0:
        reward -= w.stuck_step_penalty * _delta_counter("hero_stuck_steps")

    if w.spin_step_penalty != 0.0:
        reward -= w.spin_step_penalty * _delta_counter("hero_spin_steps")

    # --- Optional: time cost per step ---
    if w.time_cost_per_step != 0.0:
        reward += float(w.time_cost_per_step)

    # --- Update score memory for next step ---
    env._last_red_score = cur_red
    env._last_blue_score = cur_blue

    if not math.isfinite(reward):
        return 0.0
    return float(reward)
