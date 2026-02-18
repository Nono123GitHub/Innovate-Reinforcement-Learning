"""
src.interactions

Pickup / Launch / Gate interactions for the DECODE environment.

Boundary rules:
- This module MUST NOT import DecodeEnv, renderer code, or Gymnasium.
- It operates on (state, cfg) and uses provided callables and RNG.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple, Optional

import numpy as np

from src import fouls
from src.decode_types import Alliance, ArtifactColor, GamePeriod, Artifact, Robot, GameState, Config


def move_artifact_to_tunnel(state: GameState, cfg: Config, np_random: Any, artifact: Artifact, scoring_alliance: Alliance) -> None:
    """Move an artifact to the tunnel + loading zone area on the scoring alliance's side.

    Balls coming off a ramp land randomly in the combined area covering the
    loading zone (y=0-24) and the secret tunnel strip (y=24-72) on the same
    side as the alliance's ramp.  ``scoring_alliance`` is the alliance whose
    ramp the ball came off of.
    """
    art_rad = cfg.physics.ARTIFACT_DIAMETER / 2.0
    if scoring_alliance == Alliance.RED:
        # RED side (right): loading zone (120,0,24,24) + tunnel (136,24,8,48)
        rx, ry, rw, rh = cfg.field.RED_LOADING_RECT
    else:
        # BLUE side (left): loading zone (0,0,24,24) + tunnel (0,24,8,48)
        rx, ry, rw, rh = cfg.field.BLUE_LOADING_RECT

    # Combined zone spans from bottom of loading zone (ry) to top of tunnel (y=72)
    tunnel_rect = cfg.field.RED_SECRET_TUNNEL_RECT if scoring_alliance == Alliance.RED else cfg.field.BLUE_SECRET_TUNNEL_RECT
    _, _, _, th = tunnel_rect
    total_height = rh + th  # loading zone height + tunnel height = 72

    artifact.x = float(np_random.uniform(rx + art_rad, rx + rw - art_rad))
    artifact.y = float(np_random.uniform(ry + art_rad, ry + total_height - art_rad))

    artifact.classified = False
    artifact.overflow = False
    state.artifacts.append(artifact)


def _in_rect(x: float, y: float, rect: Tuple[float, float, float, float]) -> bool:
    rx, ry, rw, rh = rect
    return (rx <= x <= (rx + rw)) and (ry <= y <= (ry + rh))


def _on_any_ramp_xy(x: float, y: float, cfg: Config) -> bool:
    # Hard constraint in physics prevents robot entry, but we also disallow interacting
    # with artifacts located inside the ramp rectangles.
    return _in_rect(x, y, cfg.field.BLUE_RAMP_RECT) or _in_rect(x, y, cfg.field.RED_RAMP_RECT)


def _launch_would_score_goal(robot: Robot, cfg: Config, goal_pos: Tuple[float, float]) -> bool:
    """True if a launch from robot pose satisfies goal geometry (range + aim) for a given goal."""
    gx, gy = goal_pos
    dist = math.hypot(gx - robot.x, gy - robot.y)
    if dist > cfg.physics.LAUNCH_RANGE:
        return False

    angle_to_goal = math.atan2(gy - robot.y, gx - robot.x)
    angle_diff = (angle_to_goal - robot.angle + math.pi) % (2 * math.pi) - math.pi
    return abs(angle_diff) <= cfg.physics.LAUNCH_ANGLE_TOLERANCE


def _choose_scoring_goal(robot: Robot, cfg: Config) -> Optional[Tuple[Alliance, Tuple[float, float]]]:
    """Choose which goal (if any) the robot is effectively shooting at.

    If both goals are geometrically "scoreable" (rare), we choose the one with the
    smaller |angle_diff| (tie-breaker by distance).
    """
    candidates: list[Tuple[Alliance, Tuple[float, float], float, float]] = []
    for a, pos in ((Alliance.BLUE, cfg.field.BLUE_GOAL_POS), (Alliance.RED, cfg.field.RED_GOAL_POS)):
        gx, gy = pos
        dist = math.hypot(gx - robot.x, gy - robot.y)
        if dist > cfg.physics.LAUNCH_RANGE:
            continue
        angle_to_goal = math.atan2(gy - robot.y, gx - robot.x)
        angle_diff = (angle_to_goal - robot.angle + math.pi) % (2 * math.pi) - math.pi
        if abs(angle_diff) <= cfg.physics.LAUNCH_ANGLE_TOLERANCE:
            candidates.append((a, pos, abs(angle_diff), dist))
    if not candidates:
        return None
    candidates.sort(key=lambda t: (t[2], t[3]))
    a, pos, _, _ = candidates[0]
    return a, pos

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
    ball_select_idx: int = 0,
) -> Dict[str, int]:
    """Apply pickup/launch/gate interactions for one robot for this step.

    IMPORTANT:
    - "Hero" counters (returned in `inc`) are updated for the controlled robot in ALL periods.
    - AUTO/TRANSITION diagnostics in GameState are only updated while auto_diag_locked is False.

    ball_select_idx: which slot in robot.artifacts_held to fire (0=oldest, 1, 2).
    Clamped to [0, len(held)-1] at call site. Enables pattern-selective shooting
    (fire the ball that best matches the next motif position).
    """
    inc: Dict[str, int] = {
        "hero_pick_success": 0,
        "hero_shot_attempts": 0,
        "hero_shot_scored": 0,
        "hero_launch_points": 0,
        "hero_illegal_throws": 0,
        "hero_minor_fouls": 0,
        "hero_major_fouls": 0,
        "hero_load_sum": 0,   # cumulative balls held at time of each shot (for avg_load metric)
        # Push telemetry
        "hero_push_attempts": 0,
        "hero_push_legal_success": 0,
        "hero_push_wrong_gate_fouls": 0,
        "hero_ramp_cleared_balls": 0,
        # Foul-cause breakdown
        "hero_major_foul_g419": 0,   # launched into opponent goal
        "hero_major_foul_g418": 0,   # throw landed on ramp
        "hero_major_foul_g417": 0,   # pushed opponent gate
        "hero_major_foul_g416": 0,   # illegal throw that scored (mask prevents; should stay 0)
        # Shot color selection (classified shots only; overflow/fouls excluded)
        "hero_shot_color_match": 0,
        "hero_shot_color_miss": 0,
    }

    robot: Robot = state.robots[robot_idx]
    diag_active = (not state.auto_diag_locked) and (state.period in (GamePeriod.AUTONOMOUS, GamePeriod.TRANSITION))

    # Helper: ramp area (hard constraint in physics, but keep pickup extra-safe)
    def _in_ramp_area(x: float, y: float) -> bool:
        bx, by, bw, bh = cfg.field.BLUE_RAMP_RECT
        rx, ry, rw, rh = cfg.field.RED_RAMP_RECT
        if (bx <= x <= bx + bw) and (by <= y <= by + bh):
            return True
        if (rx <= x <= rx + rw) and (ry <= y <= ry + rh):
            return True
        return False

    # ------------------------------------------------------------
    # Pickup
    # ------------------------------------------------------------
    if pickup and len(robot.artifacts_held) < cfg.scoring.MAX_ARTIFACTS_HELD:
        for artifact in list(state.artifacts):
            # HARD CONSTRAINT: artifacts in ramp rectangles are not interactable
            if _on_any_ramp_xy(float(artifact.x), float(artifact.y), cfg):
                continue
            # Ignore out-of-field artifacts
            if not (0.0 <= artifact.x <= cfg.field.FIELD_SIZE and 0.0 <= artifact.y <= cfg.field.FIELD_SIZE):
                continue
            # Never allow pickup from ramp regions (hard constraint safety net)
            if _in_ramp_area(float(artifact.x), float(artifact.y)):
                continue

            if math.hypot(float(artifact.x) - float(robot.x), float(artifact.y) - float(robot.y)) < cfg.physics.PICKUP_RANGE:
                # G402.B hard mask: block pickup of opponent pre-staged artifacts during AUTO.
                # Same philosophy as dry-fire / illegal-throw masking — the environment
                # enforces the rule so the agent cannot commit this foul.
                if state.period == GamePeriod.AUTONOMOUS and getattr(artifact, "pre_staged", False) and getattr(artifact, "side", robot.alliance) != robot.alliance:
                    hero = state.robots[controlled_robot_idx]
                    if robot_idx == controlled_robot_idx:
                        state.blocked_prestaged_pickup_hero += 1
                    elif robot.alliance == hero.alliance:
                        state.blocked_prestaged_pickup_team += 1
                    # Opponent robots also blocked silently.
                    continue

                artifact.pre_staged = False
                robot.artifacts_held.append(artifact)
                state.artifacts.remove(artifact)

                # Hero + AUTO diagnostics
                if robot_idx == controlled_robot_idx:
                    inc["hero_pick_success"] += 1
                if diag_active:
                    if robot.alliance == Alliance.RED:
                        state.auto_diag_pick_success_red += 1
                    else:
                        state.auto_diag_pick_success_blue += 1
                break

    # ------------------------------------------------------------
    # Launch: attempts + illegal throw diagnostics (foul assessment is done in the resolution block
    # where we can also detect G419 opponent-goal violations without double-counting).
    # ------------------------------------------------------------
    # Suppress launch outside legal zone (mechanical enforcement).
    # ActionMaskWrapper checks pre-physics position; this catches the edge case
    # where the robot moves out of the zone during the physics step.
    if launch and len(robot.artifacts_held) > 0 and not launch_is_legal_fn(robot):
        launch = False

    if launch and state.period != GamePeriod.TRANSITION:
        # Shot attempt always counts for hero metrics
        if robot_idx == controlled_robot_idx:
            inc["hero_shot_attempts"] += 1
            inc["hero_load_sum"] += len(robot.artifacts_held)  # balls held before this shot fires

        # AUTO diagnostics attempt count (frozen after TELEOP starts)
        if diag_active:
            if robot.alliance == Alliance.RED:
                state.auto_diag_shot_attempts_red += 1
            else:
                state.auto_diag_shot_attempts_blue += 1

        # Note: illegal launch attempts are hard-masked at line 186 (launch=False when
        # ammo > 0 and outside legal zone), so this branch can never fire. The
        # hero_illegal_throws counter and auto_diag_illegal_throws_* are therefore
        # always 0 and have been removed. See reward_shaping.py (illegal_throw weight=0).


    # ------------------------------------------------------------
    # Launch resolution (legal OR illegal): a launch is a throw.
    #
    # Rule alignment:
    # - G416 assesses a MINOR FOUL per LAUNCHED SCORING ELEMENT outside the LAUNCH ZONE/LINE,
    #   and a MAJOR FOUL if it enters the open top of the GOAL.
    # - The excerpt does not state that such a scored element "does not score"; therefore we
    #   keep scoring behavior unchanged and apply the foul in addition.
    #
    # Simulation simplification:
    # - If it doesn't score, we still remove the artifact from the robot and place it on the field
    #   in the direction the robot is facing (a rough "throw" landing point).
    # ------------------------------------------------------------
    if launch and (len(robot.artifacts_held) > 0) and (state.period != GamePeriod.TRANSITION):
        is_red = (robot.alliance == Alliance.RED)
        ramp = state.red_ramp if is_red else state.blue_ramp
        opp_alliance = Alliance.BLUE if is_red else Alliance.RED

        # Determine which goal (if any) this throw would enter.
        goal_choice = _choose_scoring_goal(robot, cfg)  # (goal_alliance, goal_pos) or None
        would_score_any_goal = goal_choice is not None
        would_score_opponent_goal = (goal_choice is not None) and (goal_choice[0] != robot.alliance)
        scored_in_own_goal = (goal_choice is not None) and (goal_choice[0] == robot.alliance)

        # Consume the selected artifact slot (clamped to valid range).
        # ball_select_idx=0 matches legacy FIFO behaviour; other values enable
        # pattern-selective shooting (agent chooses which held ball to fire).
        idx = min(max(ball_select_idx, 0), len(robot.artifacts_held) - 1)
        art = robot.artifacts_held.pop(idx)
        art.pre_staged = False
        art.side = None

        # G419: launching into the opponent goal is a MAJOR FOUL per artifact + opponent "Pattern RP".
        # In this environment, "Pattern RP" is modeled as +2 points via *_rp_bonus_events.
        if would_score_opponent_goal:
            if robot.alliance == Alliance.RED:
                state.red_major_fouls += 1
                state.blue_rp_bonus_events += 1
            else:
                state.blue_major_fouls += 1
                state.red_rp_bonus_events += 1
            if robot_idx == controlled_robot_idx:
                inc["hero_major_fouls"] += 1
                inc["hero_major_foul_g419"] += 1

            # Do NOT score this artifact. Drop it back onto the field just in front of the target goal.
            gx, gy = goal_choice[1]
            art.classified = False
            art.overflow = False
            art.in_depot = False
            art.scored_period = None
            art.alliance_scored = None

            art_rad = cfg.physics.ARTIFACT_DIAMETER / 2.0
            nx = float(gx)
            ny = float(gy) - 12.0

            fs = cfg.field.FIELD_SIZE
            nx = max(art_rad, min(fs - art_rad, nx))
            ny = max(art_rad, min(fs - art_rad, ny))

            # Ensure it doesn't land inside ramps
            if _in_rect(nx, ny, cfg.field.BLUE_RAMP_RECT):
                rx, ry, rw, rh = cfg.field.BLUE_RAMP_RECT
                nx = (rx + rw) + art_rad + 1e-6
            elif _in_rect(nx, ny, cfg.field.RED_RAMP_RECT):
                rx, ry, rw, rh = cfg.field.RED_RAMP_RECT
                nx = rx - art_rad - 1e-6

            art.x = float(nx)
            art.y = float(ny)
            state.artifacts.append(art)

        else:
            # If the throw is illegal (outside Launch Zone/Line), assess G416 foul (minor or major).
            if not launch_is_legal_fn(robot):
                fouls.record_illegal_throw_foul(
                    state=state,
                    robot=robot,
                    robot_idx=robot_idx,
                    controlled_robot_idx=controlled_robot_idx,
                    scored_like_goal=bool(would_score_any_goal),
                )
                if robot_idx == controlled_robot_idx:
                    if would_score_any_goal:
                        inc["hero_major_fouls"] += 1
                        inc["hero_major_foul_g416"] += 1
                    else:
                        inc["hero_minor_fouls"] += 1

            if scored_in_own_goal:
                # Count as a scored shot for metrics regardless of legality.
                if robot_idx == controlled_robot_idx:
                    inc["hero_shot_scored"] += 1
                if diag_active:
                    if robot.alliance == Alliance.RED:
                        state.auto_diag_shot_scored_red += 1
                    else:
                        state.auto_diag_shot_scored_blue += 1

                art.alliance_scored = robot.alliance
                art.scored_period = state.period

                if not ramp.is_full():
                    art.classified = True
                    art.overflow = False
                    # Shot color match/miss: compare fired ball to expected motif slot.
                    # ramp.count() is the pre-append index = the slot this ball occupies.
                    if robot_idx == controlled_robot_idx:
                        _motif = getattr(state, "motif", "")
                        if _motif:
                            _expected_full = _motif * 3
                            _slot = ramp.count()  # pre-append
                            if _slot < len(_expected_full):
                                _expected_char = _expected_full[_slot]
                                _color_match = (art.color == ArtifactColor.PURPLE) == (_expected_char == "P")
                                if _color_match:
                                    inc["hero_shot_color_match"] += 1
                                else:
                                    inc["hero_shot_color_miss"] += 1
                    ramp.artifacts.append(art)
                    if robot_idx == controlled_robot_idx:
                        inc["hero_launch_points"] += int(cfg.scoring.CLASSIFIED_POINTS)
                    if is_red:
                        state.red_classified_count += 1
                    else:
                        state.blue_classified_count += 1
                else:
                    # Overflow: balls come off the ramp into tunnel/loading zone on own side
                    art.classified = False
                    art.overflow = True
                    if robot_idx == controlled_robot_idx:
                        inc["hero_launch_points"] += int(cfg.scoring.OVERFLOW_POINTS)
                    if is_red:
                        state.red_overflow_count += 1
                    else:
                        state.blue_overflow_count += 1
                    move_artifact_to_tunnel(state, cfg, np_random, art, robot.alliance)
            else:
                # Miss: it still leaves the robot (a throw). Place it on the field in front of the robot.
                art.classified = False
                art.overflow = False
                art.in_depot = False
                art.scored_period = None
                art.alliance_scored = None

                art_rad = cfg.physics.ARTIFACT_DIAMETER / 2.0
                # Use a longer distance than an "eject" so it behaves like a throw.
                throw_dist = min(cfg.physics.LAUNCH_RANGE * 0.5, 30.0)
                nx = float(robot.x) + math.cos(float(robot.angle)) * throw_dist
                ny = float(robot.y) + math.sin(float(robot.angle)) * throw_dist
                # Add small lateral scatter so repeats don't stack perfectly.
                scatter = float(np_random.uniform(-3.0, 3.0))
                nx += -math.sin(float(robot.angle)) * scatter
                ny += math.cos(float(robot.angle)) * scatter

                fs = cfg.field.FIELD_SIZE
                nx = max(art_rad, min(fs - art_rad, nx))
                ny = max(art_rad, min(fs - art_rad, ny))

                # Ramp Artifact violation (G418-style): if the throw would place the artifact on a ramp.
                if _in_rect(nx, ny, cfg.field.BLUE_RAMP_RECT) or _in_rect(nx, ny, cfg.field.RED_RAMP_RECT):
                    fouls.record_ramp_artifact_contact_foul(
                        state=state,
                        offender_alliance=robot.alliance,
                    )
                    if robot_idx == controlled_robot_idx:
                        inc["hero_major_fouls"] += 1
                        inc["hero_major_foul_g418"] += 1

                # Ensure it doesn't remain inside ramps (hard constraint safety net)
                if _in_rect(nx, ny, cfg.field.BLUE_RAMP_RECT):
                    rx, ry, rw, rh = cfg.field.BLUE_RAMP_RECT
                    nx = (rx + rw) + art_rad + 1e-6
                elif _in_rect(nx, ny, cfg.field.RED_RAMP_RECT):
                    rx, ry, rw, rh = cfg.field.RED_RAMP_RECT
                    nx = rx - art_rad - 1e-6

                art.x = float(nx)
                art.y = float(ny)
                state.artifacts.append(art)

    # ------------------------------------------------------------
    # Gate push (release ramp -> opponent loading)
    # ------------------------------------------------------------
    if push:
        is_red = (robot.alliance == Alliance.RED)

        our_gate = state.red_gate if is_red else state.blue_gate
        our_ramp = state.red_ramp if is_red else state.blue_ramp
        opp_alliance = Alliance.BLUE if is_red else Alliance.RED

        our_gate_zone = cfg.field.RED_GATE_ZONE_RECT if is_red else cfg.field.BLUE_GATE_ZONE_RECT
        opp_gate_zone = cfg.field.BLUE_GATE_ZONE_RECT if is_red else cfg.field.RED_GATE_ZONE_RECT

        is_hero = (robot_idx == controlled_robot_idx)
        if is_hero:
            inc["hero_push_attempts"] += 1

        # G417: contacting/attempting to push the opponent gate is a MAJOR FOUL + opponent "Pattern RP".
        if _in_rect(float(robot.x), float(robot.y), opp_gate_zone):
            if robot.alliance == Alliance.RED:
                state.red_major_fouls += 1
                state.blue_rp_bonus_events += 1
            else:
                state.blue_major_fouls += 1
                state.red_rp_bonus_events += 1
            if is_hero:
                inc["hero_major_fouls"] += 1
                inc["hero_major_foul_g417"] += 1
                inc["hero_push_wrong_gate_fouls"] += 1
        # Legal push only if within the exact gate zone rectangle (2.75" × 10").
        elif _in_rect(float(robot.x), float(robot.y), our_gate_zone):
            if our_gate.cooldown_remaining <= 0 and our_gate.is_closed:
                balls_on_ramp = len(our_ramp.artifacts)
                our_gate.is_closed = False
                our_gate.cooldown_remaining = cfg.scoring.GATE_COOLDOWN
                for art in our_ramp.artifacts:
                    art.classified = False
                    move_artifact_to_tunnel(state, cfg, np_random, art, robot.alliance)
                our_ramp.artifacts.clear()
                if is_hero:
                    inc["hero_push_legal_success"] += 1
                    inc["hero_ramp_cleared_balls"] += balls_on_ramp

    return inc
