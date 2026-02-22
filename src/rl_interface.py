from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np

from src.decode_types import Alliance, ArtifactColor, GamePeriod


def _normalize_angle(a: float) -> float:
    """Normalize angle to [-pi, pi]."""
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


def _in_rect(x: float, y: float, rect) -> bool:
    rx, ry, rw, rh = rect
    return rx <= x <= rx + rw and ry <= y <= ry + rh


def get_obs(env) -> np.ndarray:
    """
    Build 29-element observation vector for RL agent.

    Indices 0-20: original features (unchanged).
    Indices 21-28: new features added to unblock scoring chain.

    [0]  robot.x
    [1]  robot.y
    [2]  robot.angle
    [3]  artifacts_held count          (ActionMaskWrapper reads this)
    [4]  nearest_artifact_x  (nearest on-field artifact, any color)
    [5]  nearest_artifact_y  (same)
    [6]  goal_x
    [7]  goal_y
    [8]  ramp_count
    [9]  time_elapsed
    [10] period_flag
    [11-16] other_robots (3x dx,dy)
    [17-19] held_artifact_colors per slot (0=empty,1=purple,2=green)
            slot 0 → fire with action[5]≈-1, slot 1 → action[5]≈0, slot 2 → action[5]≈+1
    [20] pattern_matches
    [21] is_in_legal_zone             (0/1 — can I shoot legally?)
    [22] dist_to_goal                 (euclidean distance to goal)
    [23] angle_error_to_goal          (signed heading error, radians)
    [24] nearest_artifact_color        (0=none, 1=purple, 2=green)
    [25] next_color_needed            (1=purple, 2=green)
    [26] own_score                    (strategic awareness)
    [27] opp_score                    (strategic awareness)
    [28] is_in_own_gate_zone          (0/1 — ActionMaskWrapper push gate)
    """
    robot = env.state.robots[env.controlled_robot_idx]

    goal_pos = env.cfg.field.RED_GOAL_POS if robot.alliance == Alliance.RED else env.cfg.field.BLUE_GOAL_POS
    ramp = env.state.red_ramp if robot.alliance == Alliance.RED else env.state.blue_ramp

    # --- Nearest artifact (position + color) ---
    # obs[4]/[5]: nearest any-color on-field artifact. During AUTO, skip opponent pre-staged
    # artifacts (ungrabbable; avg 24.85 blocked pickups/ep without this filter).
    # The policy uses obs[24] (color of nearest) + obs[25] (next color needed) to decide
    # whether to pick up the nearest ball or seek a different one.
    nx, ny, min_d = 72.0, 72.0, float("inf")
    nearest_color = 0.0  # 0=none in range
    _obs_in_auto = env.state.period == GamePeriod.AUTONOMOUS
    for a in env.state.artifacts:
        if (_obs_in_auto and getattr(a, "pre_staged", False)
                and getattr(a, "side", robot.alliance) != robot.alliance):
            continue
        if 0 <= a.x <= env.cfg.field.FIELD_SIZE and 0 <= a.y <= env.cfg.field.FIELD_SIZE:
            d = math.hypot(a.x - robot.x, a.y - robot.y)
            if d < min_d:
                min_d, nx, ny = d, a.x, a.y
                nearest_color = 1.0 if a.color == ArtifactColor.PURPLE else 2.0

    p_flag = {
        GamePeriod.AUTONOMOUS: 0,
        GamePeriod.TRANSITION: 1,
        GamePeriod.TELEOPERATED: 2,
        GamePeriod.ENDED: 3,
    }[env.state.period]

    # --- Original 11 base features (indices 0-10) ---
    base = [
        robot.x,
        robot.y,
        robot.angle,
        float(len(robot.artifacts_held)),
        nx,
        ny,
        goal_pos[0],
        goal_pos[1],
        float(ramp.count()),
        env.state.time_elapsed,
        float(p_flag),
    ]

    # --- Other robots (indices 11-16) ---
    others = []
    for i, r in enumerate(env.state.robots):
        if i != env.controlled_robot_idx:
            others.append((math.hypot(r.x - robot.x, r.y - robot.y), r.x - robot.x, r.y - robot.y))
    others.sort(key=lambda t: t[0])

    others_flat = []
    for _, dx, dy in others[:3]:
        others_flat.extend([dx, dy])
    while len(others_flat) < 6:
        others_flat.extend([0.0, 0.0])

    # --- Held artifact colors (indices 17-19) ---
    held = [0.0] * 3
    for i, a in enumerate(robot.artifacts_held[:3]):
        held[i] = 1.0 if a.color == ArtifactColor.PURPLE else 2.0

    # --- Pattern matches (index 20) ---
    pattern_matches = float(ramp.count_pattern_matches(env.state.motif))
    # Cache for get_info() which is called later in the same step — avoids a redundant call.
    env._step_pattern_matches = pattern_matches

    # === NEW FEATURES (indices 21-27) ===

    # [21] Is robot in legal launch zone? (binary 0/1)
    is_legal = float(env._launch_is_legal(robot))

    # [22] Distance to goal (euclidean)
    goal_dx = goal_pos[0] - robot.x
    goal_dy = goal_pos[1] - robot.y
    dist_to_goal = math.hypot(goal_dx, goal_dy)

    # [23] Signed angle error between heading and goal direction
    goal_angle = math.atan2(goal_dy, goal_dx)
    angle_error = _normalize_angle(goal_angle - robot.angle)

    # [24] Nearest artifact color (already computed above)

    # [25] Next color needed by motif pattern
    motif = env.state.motif
    ramp_count = ramp.count()
    if motif:
        expected_full = motif * 3  # e.g. "PGP" * 3 = "PGPPGPPGP"
        if ramp_count < len(expected_full):
            next_char = expected_full[ramp_count]
            next_color_needed = 1.0 if next_char == "P" else 2.0
        else:
            next_color_needed = 1.0  # ramp full, doesn't matter
    else:
        next_color_needed = 1.0  # no motif, default

    # [26-27] Scores
    is_red = robot.alliance == Alliance.RED
    if is_red:
        own_score = float(env.state.red_score)
        opp_score = float(env.state.blue_score)
    else:
        own_score = float(env.state.blue_score)
        opp_score = float(env.state.red_score)

    # [28] Is robot in its own gate zone?
    gate_zone_rect = env.cfg.field.RED_GATE_ZONE_RECT if is_red else env.cfg.field.BLUE_GATE_ZONE_RECT
    is_in_own_gate_zone = float(_in_rect(float(robot.x), float(robot.y), gate_zone_rect))

    new_features = [
        is_legal,              # [21]
        dist_to_goal,          # [22]
        angle_error,           # [23]
        nearest_color,         # [24]
        next_color_needed,     # [25]
        own_score,             # [26]
        opp_score,             # [27]
        is_in_own_gate_zone,   # [28]
    ]

    return np.array(
        base + others_flat + held + [pattern_matches] + new_features,
        dtype=np.float32,
    )


def get_info(env) -> Dict[str, Any]:
    """Exact move-out of DecodeEnv._get_info from robotzoo_3_7 (no behavior changes)."""
    info: Dict[str, Any] = {
        "red_score": env.state.red_score,
        "blue_score": env.state.blue_score,
        "period": env.state.period.value,
        "time": env.state.time_elapsed,
        "motif": env.state.motif,
        "red_pattern": env.state.red_ramp.pattern(),
        "blue_pattern": env.state.blue_ramp.pattern(),
        "red_breakdown": dict(env.state.red_score_breakdown),
        "blue_breakdown": dict(env.state.blue_score_breakdown),
        "red_auto_contact_fouls": env.state.red_auto_contact_fouls,
        "blue_auto_contact_fouls": env.state.blue_auto_contact_fouls,
    }

    diag_keys = [
        "auto_diag_score_red", "auto_diag_score_blue",
        "auto_diag_pattern_points_red", "auto_diag_pattern_points_blue",
        "auto_diag_classified_points_red", "auto_diag_classified_points_blue",
        "auto_diag_overflow_points_red", "auto_diag_overflow_points_blue",
        "auto_diag_leave_red", "auto_diag_leave_blue",
        "auto_diag_steps_red", "auto_diag_steps_blue",
        "auto_diag_stuck_steps_red", "auto_diag_stuck_steps_blue",
        "auto_diag_spin_steps_red", "auto_diag_spin_steps_blue",
        "auto_diag_collisions_red", "auto_diag_collisions_blue",
        "auto_diag_pick_success_red", "auto_diag_pick_success_blue",
        "auto_diag_shot_attempts_red", "auto_diag_shot_attempts_blue",
        "auto_diag_shot_scored_red", "auto_diag_shot_scored_blue",
        "auto_diag_illegal_throws_red", "auto_diag_illegal_throws_blue",
        "auto_diag_fouls_red", "auto_diag_fouls_blue",
        "blocked_prestaged_pickup_hero", "blocked_prestaged_pickup_team",
    ]
    for k in diag_keys:
        info[k] = float(getattr(env.state, k, 0.0))

    info["auto_diag_shot_acc_red"] = info["auto_diag_shot_scored_red"] / max(1.0, info["auto_diag_shot_attempts_red"])
    info["auto_diag_shot_acc_blue"] = info["auto_diag_shot_scored_blue"] / max(1.0, info["auto_diag_shot_attempts_blue"])

    info["auto_diag_stuck_ratio_red"] = info["auto_diag_stuck_steps_red"] / max(1.0, info["auto_diag_steps_red"])
    info["auto_diag_stuck_ratio_blue"] = info["auto_diag_stuck_steps_blue"] / max(1.0, info["auto_diag_steps_blue"])

    info["auto_diag_spin_ratio_red"] = info["auto_diag_spin_steps_red"] / max(1.0, info["auto_diag_steps_red"])
    info["auto_diag_spin_ratio_blue"] = info["auto_diag_spin_steps_blue"] / max(1.0, info["auto_diag_steps_blue"])

    # HERO-only diagnostics (controlled robot only)
    info["hero_steps"] = float(getattr(env, "hero_steps", 0.0))
    info["hero_stuck_steps"] = float(getattr(env, "hero_stuck_steps", 0.0))
    info["hero_spin_steps"] = float(getattr(env, "hero_spin_steps", 0.0))
    info["hero_collisions"] = float(getattr(env, "hero_collisions", 0.0))
    info["hero_minor_fouls"] = float(getattr(env, "hero_minor_fouls", 0.0))
    info["hero_major_fouls"] = float(getattr(env, "hero_major_fouls", 0.0))
    # hero_contact_fouls = G402.A auto-contact only (read from EpisodeState, not a minor+major sum).
    # Previously this was computed as minor+major which incorrectly included G418/G419 events.
    info["hero_contact_fouls"] = float(getattr(env, "hero_contact_fouls", 0.0))
    info["hero_foul_points"] = 5.0 * info["hero_minor_fouls"] + 15.0 * info["hero_major_fouls"]
    info["hero_pick_success"] = float(getattr(env, "hero_pick_success", 0.0))
    info["hero_shot_attempts"] = float(getattr(env, "hero_shot_attempts", 0.0))
    info["hero_shot_scored"] = float(getattr(env, "hero_shot_scored", 0.0))
    info["hero_launch_points"] = float(getattr(env, "hero_launch_points", 0.0))
    info["hero_illegal_throws"] = float(getattr(env, "hero_illegal_throws", 0.0))

    info["hero_stuck_ratio"] = info["hero_stuck_steps"] / max(1.0, info["hero_steps"])
    info["hero_spin_ratio"] = info["hero_spin_steps"] / max(1.0, info["hero_steps"])
    info["hero_shot_acc"] = info["hero_shot_scored"] / max(1.0, info["hero_shot_attempts"])
    info["hero_load_sum"] = float(getattr(env, "hero_load_sum", 0.0))
    info["hero_avg_load"] = info["hero_load_sum"] / max(1.0, info["hero_shot_attempts"])
    # Push telemetry
    info["hero_push_attempts"] = float(getattr(env, "hero_push_attempts", 0.0))
    info["hero_push_legal_success"] = float(getattr(env, "hero_push_legal_success", 0.0))
    info["hero_push_wrong_gate_fouls"] = float(getattr(env, "hero_push_wrong_gate_fouls", 0.0))
    info["hero_ramp_cleared_balls"] = float(getattr(env, "hero_ramp_cleared_balls", 0.0))
    info["hero_push_success_rate"] = info["hero_push_legal_success"] / max(1.0, info["hero_push_attempts"])
    # Foul-cause breakdown
    info["hero_major_foul_g419"] = float(getattr(env, "hero_major_foul_g419", 0.0))
    info["hero_major_foul_g418"] = float(getattr(env, "hero_major_foul_g418", 0.0))
    info["hero_major_foul_g417"] = float(getattr(env, "hero_major_foul_g417", 0.0))
    info["hero_major_foul_g416"] = float(getattr(env, "hero_major_foul_g416", 0.0))
    # Shot color selection telemetry
    info["hero_shot_color_match"] = float(getattr(env, "hero_shot_color_match", 0.0))
    info["hero_shot_color_miss"]  = float(getattr(env, "hero_shot_color_miss",  0.0))

    # Pattern matching metrics (for TensorBoard + dashboard)
    robot = env.state.robots[env.controlled_robot_idx]
    is_red = robot.alliance == Alliance.RED
    ramp = env.state.red_ramp if is_red else env.state.blue_ramp
    # Reuse the value cached by get_obs() earlier in the same step (get_obs is called first
    # in step()'s return tuple). Falls back to a fresh call if the cache is absent.
    # NOTE: getattr's 3rd arg evaluates eagerly — use explicit conditional for lazy fallback.
    _cached_pm = getattr(env, "_step_pattern_matches", None)
    info["hero_pattern_matches"] = float(
        _cached_pm if _cached_pm is not None
        else (ramp.count_pattern_matches(env.state.motif) if env.state.motif else 0.0)
    )
    info["hero_ramp_count"] = float(ramp.count())

    return info
