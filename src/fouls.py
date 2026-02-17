"""
fouls.py - Centralized foul detection / foul-related diagnostics.

This module isolates "rule enforcement / foul counting" from the environment loop.

Design goals:
- Keep scoring.py as pure "points math".
- Keep robotzoo engine focused on simulation and calling helpers.
- Minimal dependencies: operates on GameState + Config + Robot objects.

IMPORTANT:
- This module DOES NOT add or subtract points directly.
  It only updates foul counters / diagnostics that scoring.py may convert to points.
"""

from __future__ import annotations

from typing import Callable, Set, Tuple

from src.decode_types import Alliance, GameState, Config, Robot


def handle_auto_contact_foul_pair(
    state: GameState,
    cfg: Config,
    r1: Robot,
    r2: Robot,
    i: int,
    j: int,
    new_auto_contact: Set[Tuple[int, int]],
    active_pairs: Set[Tuple[int, int]],
    controlled_robot_idx: int,
) -> int:
    """
    AUTO contact fouls (G402.A-style interference):
    - Only when opposing alliances collide during AUTO (caller enforces AUTO period).
    - Entering the opposing side is allowed; the foul is for contacting an opponent robot
      that is *completely within its own side*.
    - Avoid double-counting while the collision persists by tracking active pairs.

    Returns:
        hero_contact_fouls_increment (0 or 1) for the controlled robot (the foul offender).
    """
    new_auto_contact.add((i, j))

    # Only count once per continuous contact episode.
    if (i, j) in active_pairs:
        return 0

    mid = cfg.field.MIDLINE_X
    half_side = cfg.field.ROBOT_SIDE / 2.0

    def _is_fully_in_home_half(r: Robot) -> bool:
        # Field convention in this codebase:
        # - BLUE "home" is x <= MIDLINE_X (left half)
        # - RED  "home" is x >= MIDLINE_X (right half)
        if r.alliance == Alliance.BLUE:
            return (r.x + half_side) <= mid
        return (r.x - half_side) >= mid

    # If r1 is fully in its home half, then r2 (the opponent) is the offender.
    # If r2 is fully in its home half, then r1 is the offender.
    hero_inc = 0

    if _is_fully_in_home_half(r1):
        offender = r2
        offender_idx = j
        if offender.alliance == Alliance.RED:
            state.red_auto_contact_fouls += 1
            state.red_minor_fouls += 1
        else:
            state.blue_auto_contact_fouls += 1
            state.blue_minor_fouls += 1
        if offender_idx == controlled_robot_idx:
            hero_inc = 1
        return hero_inc

    if _is_fully_in_home_half(r2):
        offender = r1
        offender_idx = i
        if offender.alliance == Alliance.RED:
            state.red_auto_contact_fouls += 1
            state.red_minor_fouls += 1
        else:
            state.blue_auto_contact_fouls += 1
            state.blue_minor_fouls += 1
        if offender_idx == controlled_robot_idx:
            hero_inc = 1
        return hero_inc

    # Neither robot was fully within its own side; no G402.A foul.
    return 0


def record_auto_prestaged_pickup_foul(
    *,
    state: GameState,
    robot: Robot,
    robot_idx: int,
    controlled_robot_idx: int,
) -> int:
    """
    AUTO pre-staged artifact disruption (G402.B) — pickup-only (B1):
    - If a robot picks up a pre-staged artifact belonging to the opponent side during AUTO,
      count a MAJOR FOUL per artifact.
    - This function only updates foul counters; it does not block the pickup.

    Returns:
        hero_foul_increment (0 or 1) for the controlled robot.
    """
    if robot.alliance == Alliance.RED:
        state.red_major_fouls += 1
    else:
        state.blue_major_fouls += 1

    return 1 if robot_idx == controlled_robot_idx else 0



def record_launch_attempt_and_illegal_throw(
    state: GameState,
    robot: Robot,
    robot_idx: int,
    controlled_robot_idx: int,
    launch_is_legal_fn: Callable[[Robot], bool],
) -> tuple[int, int]:
    """
    Launch-related diagnostics (AUTO/TELEOP, caller enforces diag_active and non-TRANSITION):
    - Every press of launch counts as a shot attempt for that alliance.
    - If launch is pressed while holding an artifact AND launch is illegal, count an illegal throw.

    Returns:
        (hero_shot_attempts_increment, hero_illegal_throws_increment)
    """
    if robot.alliance == Alliance.RED:
        state.auto_diag_shot_attempts_red += 1
    else:
        state.auto_diag_shot_attempts_blue += 1

    hero_attempt_inc = 1 if robot_idx == controlled_robot_idx else 0
    hero_illegal_inc = 0

    if len(robot.artifacts_held) > 0 and (not launch_is_legal_fn(robot)):
        if robot.alliance == Alliance.RED:
            state.auto_diag_illegal_throws_red += 1
        else:
            state.auto_diag_illegal_throws_blue += 1
        if robot_idx == controlled_robot_idx:
            hero_illegal_inc = 1

    return hero_attempt_inc, hero_illegal_inc
def record_illegal_throw_foul(
    *,
    state: GameState,
    robot: Robot,
    robot_idx: int,
    controlled_robot_idx: int,
    scored_like_goal: bool,
) -> int:
    """
    Illegal throw foul (simplified):
    - If the robot attempts a launch while holding an artifact and launch is illegal,
      we record a foul for that alliance.
    - If the attempted throw would have satisfied the goal geometry (range + angle),
      treat as a MAJOR FOUL; otherwise MINOR FOUL.

    Returns:
        hero_illegal_increment (0 or 1) for the controlled robot.
    """
    if scored_like_goal:
        if robot.alliance == Alliance.RED:
            state.red_major_fouls += 1
        else:
            state.blue_major_fouls += 1
    else:
        if robot.alliance == Alliance.RED:
            state.red_minor_fouls += 1
        else:
            state.blue_minor_fouls += 1

    return 1 if robot_idx == controlled_robot_idx else 0


def record_ramp_artifact_contact_foul(
    *,
    state: GameState,
    offender_alliance: Alliance,
) -> None:
    """Ramp Artifact violation (G418-style) - MAJOR FOUL per artifact.

    In the official rules, placing/causing an Artifact to contact the Ramp is a
    major violation with an opponent "Pattern RP" implication. In this
    simplified environment we represent the RP implication as a flat +2 points
    to the opponent via state.*_rp_bonus_events.
    """
    if offender_alliance == Alliance.RED:
        state.red_major_fouls += 1
        state.blue_rp_bonus_events += 1
    else:
        state.blue_major_fouls += 1
        state.red_rp_bonus_events += 1
