"""
src.interactions

Pickup / Launch / Gate interactions for the DECODE environment.

Boundary rules:
- This module MUST NOT import DecodeEnv, renderer code, or Gymnasium.
- It operates on (state, cfg) and uses provided callables and RNG.
"""

from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np

from src import fouls
from src.decode_types import Alliance, GamePeriod, Artifact, Robot, GameState, Config


def move_artifact_to_loading_zone(state: GameState, cfg: Config, np_random: Any, artifact: Artifact, target_alliance: Alliance) -> None:
    """Move an artifact to a loading zone after overflow or gate push."""
    if target_alliance == Alliance.RED:
        artifact.x = float(np_random.uniform(4.0, 20.0))
        artifact.y = float(np_random.uniform(4.0, 20.0))
    else:
        artifact.x = float(np_random.uniform(124.0, 140.0))
        artifact.y = float(np_random.uniform(4.0, 20.0))

    artifact.classified = False
    artifact.overflow = False
    state.artifacts.append(artifact)


def apply_interactions(
    *,
    state: GameState,
    cfg: Config,
    robot_idx: int,
    controlled_robot_idx: int,
    pickup: bool,
    launch: bool,
    push: bool,
    launch_is_legal_fn,
    np_random: Any,
) -> Dict[str, int]:
    """Apply pickup/launch/gate interactions for one robot for this step."""
    inc: Dict[str, int] = {
        "hero_pick_success": 0,
        "hero_shot_attempts": 0,
        "hero_shot_scored": 0,
        "hero_illegal_throws": 0,
    }

    robot: Robot = state.robots[robot_idx]
    diag_active = (not state.auto_diag_locked) and (state.period in (GamePeriod.AUTONOMOUS, GamePeriod.TRANSITION))

    # Pickup
    if pickup and len(robot.artifacts_held) < cfg.scoring.MAX_ARTIFACTS_HELD:
        for artifact in list(state.artifacts):
            if not (0 <= artifact.x <= cfg.field.FIELD_SIZE and 0 <= artifact.y <= cfg.field.FIELD_SIZE):
                continue
            if math.hypot(artifact.x - robot.x, artifact.y - robot.y) < cfg.physics.PICKUP_RANGE:
                # G402.B (pickup-only): picking up an opponent pre-staged artifact during AUTO is a MAJOR FOUL.
                if state.period == GamePeriod.AUTONOMOUS and artifact.pre_staged and artifact.side != robot.alliance:
                    fouls.record_auto_prestaged_pickup_foul(
                        state=state,
                        robot=robot,
                        robot_idx=robot_idx,
                        controlled_robot_idx=controlled_robot_idx,
                    )

                artifact.pre_staged = False
                robot.artifacts_held.append(artifact)
                state.artifacts.remove(artifact)
                if diag_active:
                    if robot.alliance == Alliance.RED:
                        state.auto_diag_pick_success_red += 1
                    else:
                        state.auto_diag_pick_success_blue += 1
                    if robot_idx == controlled_robot_idx:
                        inc["hero_pick_success"] += 1
                break

    # Launch diagnostics (attempt + illegal throw) — mirrors previous in-env logic
    if launch and state.period != GamePeriod.TRANSITION and diag_active:
        hero_attempt_inc, hero_illegal_inc = fouls.record_launch_attempt_and_illegal_throw(
            state=state,
            robot=robot,
            robot_idx=robot_idx,
            controlled_robot_idx=controlled_robot_idx,
            launch_is_legal_fn=launch_is_legal_fn,
        )
        inc["hero_shot_attempts"] += hero_attempt_inc
        inc["hero_illegal_throws"] += hero_illegal_inc

    # Launch (actual scoring attempt)
    if launch and (len(robot.artifacts_held) > 0) and (state.period != GamePeriod.TRANSITION):
        is_red = (robot.alliance == Alliance.RED)
        goal_pos = cfg.field.RED_GOAL_POS if is_red else cfg.field.BLUE_GOAL_POS
        ramp = state.red_ramp if is_red else state.blue_ramp

        dist = math.hypot(goal_pos[0] - robot.x, goal_pos[1] - robot.y)
        angle_to_goal = math.atan2(goal_pos[1] - robot.y, goal_pos[0] - robot.x)
        angle_diff = abs((angle_to_goal - robot.angle + np.pi) % (2 * np.pi) - np.pi)

        if launch_is_legal_fn(robot) and dist < cfg.physics.LAUNCH_RANGE and angle_diff < cfg.physics.LAUNCH_ANGLE_TOLERANCE:
            if diag_active:
                if robot.alliance == Alliance.RED:
                    state.auto_diag_shot_scored_red += 1
                else:
                    state.auto_diag_shot_scored_blue += 1
                if robot_idx == controlled_robot_idx:
                    inc["hero_shot_scored"] += 1

            art = robot.artifacts_held.pop(0)
            art.alliance_scored = robot.alliance
            art.scored_period = state.period

            if not ramp.is_full():
                art.classified = True
                ramp.artifacts.append(art)
                if is_red:
                    state.red_classified_count += 1
                else:
                    state.blue_classified_count += 1
            else:
                art.overflow = True
                if is_red:
                    state.red_overflow_count += 1
                else:
                    state.blue_overflow_count += 1
                move_artifact_to_loading_zone(state, cfg, np_random, art, Alliance.BLUE if is_red else Alliance.RED)

    # Gate push
    if push:
        is_red = (robot.alliance == Alliance.RED)
        gate = state.red_gate if is_red else state.blue_gate
        ramp = state.red_ramp if is_red else state.blue_ramp
        opp = Alliance.BLUE if is_red else Alliance.RED

        if math.hypot(gate.x - robot.x, gate.y - robot.y) < cfg.scoring.GATE_PUSH_RANGE and gate.cooldown_remaining <= 0 and gate.is_closed:
            gate.is_closed = False
            gate.cooldown_remaining = cfg.scoring.GATE_COOLDOWN
            for art in ramp.artifacts:
                art.classified = False
                move_artifact_to_loading_zone(state, cfg, np_random, art, opp)
            ramp.artifacts.clear()

    return inc
