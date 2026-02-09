from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np

from src.decode_types import Alliance, ArtifactColor, GamePeriod


def get_obs(env) -> np.ndarray:
    """Exact move-out of DecodeEnv._get_obs from robotzoo_3_7 (no behavior changes)."""
    robot = env.state.robots[env.controlled_robot_idx]
    nx, ny, min_d = 72.0, 72.0, float("inf")
    for a in env.state.artifacts:
        if 0 <= a.x <= env.cfg.field.FIELD_SIZE and 0 <= a.y <= env.cfg.field.FIELD_SIZE:
            d = math.hypot(a.x - robot.x, a.y - robot.y)
            if d < min_d:
                min_d, nx, ny = d, a.x, a.y

    goal_pos = env.cfg.field.RED_GOAL_POS if robot.alliance == Alliance.RED else env.cfg.field.BLUE_GOAL_POS
    ramp = env.state.red_ramp if robot.alliance == Alliance.RED else env.state.blue_ramp

    p_flag = {
        GamePeriod.AUTONOMOUS: 0,
        GamePeriod.TRANSITION: 1,
        GamePeriod.TELEOPERATED: 2,
        GamePeriod.ENDED: 3,
    }[env.state.period]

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

    held = [0.0] * 3
    for i, a in enumerate(robot.artifacts_held[:3]):
        held[i] = 1.0 if a.color == ArtifactColor.PURPLE else 2.0

    return np.array(base + others_flat + held + [float(ramp.count_pattern_matches(env.state.motif))], dtype=np.float32)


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
    info["hero_contact_fouls"] = float(getattr(env, "hero_contact_fouls", 0.0))
    info["hero_pick_success"] = float(getattr(env, "hero_pick_success", 0.0))
    info["hero_shot_attempts"] = float(getattr(env, "hero_shot_attempts", 0.0))
    info["hero_shot_scored"] = float(getattr(env, "hero_shot_scored", 0.0))
    info["hero_illegal_throws"] = float(getattr(env, "hero_illegal_throws", 0.0))

    info["hero_stuck_ratio"] = info["hero_stuck_steps"] / max(1.0, info["hero_steps"])
    info["hero_spin_ratio"] = info["hero_spin_steps"] / max(1.0, info["hero_steps"])
    info["hero_shot_acc"] = info["hero_shot_scored"] / max(1.0, info["hero_shot_attempts"])

    return info
