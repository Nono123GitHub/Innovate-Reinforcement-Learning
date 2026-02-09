"""
match_flow.py - Match period/time state machine for the DECODE environment.

This module contains only match-timing / period-transition logic and the
associated "transition hooks" (end of AUTO, start of TELEOP diagnostics lock).

Design goals:
- Keep DecodeEnv.step() readable.
- Keep the logic environment-agnostic (operate on GameState + Config).
- Avoid importing heavy engine modules.
"""

from __future__ import annotations

from typing import Callable

from src.decode_types import GamePeriod, GameState, Config

def advance_time_and_period(
    *,
    state: GameState,
    cfg: Config,
    dt: float,
    assess_leave_end_of_auto_fn: Callable[[], None],
    assess_auto_pattern_end_of_auto_fn: Callable[[], None],
    assess_teleop_pattern_end_of_match_fn=None,

) -> None:
    """Advance match clock and update the match period if thresholds are crossed.

    This mirrors the period-transition logic previously in DecodeEnv.step():

    - AUTONOMOUS -> TRANSITION when time_elapsed >= AUTO_TIME
        * Calls end-of-auto hooks (LEAVE + AUTO pattern assessment)
    - TRANSITION -> TELEOPERATED when time_elapsed >= AUTO_TIME + TRANSITION_TIME
    - TELEOPERATED -> ENDED when time_elapsed >= AUTO_TIME + TRANSITION_TIME + TELEOP_TIME
    """
    period_before = state.period
    state.time_elapsed += float(dt)

    if state.period == GamePeriod.AUTONOMOUS and state.time_elapsed >= cfg.physics.AUTO_TIME:
        assess_leave_end_of_auto_fn()
        assess_auto_pattern_end_of_auto_fn()
        state.period = GamePeriod.TRANSITION

    elif state.period == GamePeriod.TRANSITION and state.time_elapsed >= (cfg.physics.AUTO_TIME + cfg.physics.TRANSITION_TIME):
        state.period = GamePeriod.TELEOPERATED

    elif state.period == GamePeriod.TELEOPERATED and state.time_elapsed >= (cfg.physics.AUTO_TIME + cfg.physics.TRANSITION_TIME + cfg.physics.TELEOP_TIME):
        state.period = GamePeriod.ENDED

        # Start post-match settling window (scores continue updating until timer completes).
        state.post_match_settling_started = True
        state.post_match_settling_timer = 0.0
        state.post_match_settling_complete = False

    # TELEOP end-of-match hook (runs exactly once on TELEOPERATED -> ENDED)
    if (
        period_before == GamePeriod.TELEOPERATED
        and state.period == GamePeriod.ENDED
        and assess_teleop_pattern_end_of_match_fn is not None
    ):
        assess_teleop_pattern_end_of_match_fn()

    # Post-match settling timer updates (runs while period is ENDED)
    if state.period == GamePeriod.ENDED:
        if not state.post_match_settling_started:
            state.post_match_settling_started = True
            state.post_match_settling_timer = 0.0
            state.post_match_settling_complete = False

        if not state.post_match_settling_complete:
            state.post_match_settling_timer += float(dt)
            if state.post_match_settling_timer >= float(cfg.physics.POST_MATCH_SETTLING_TIME):
                state.post_match_settling_complete = True


def freeze_auto_diagnostics_if_teleop_started(state: GameState, period_start: GamePeriod) -> None:
    """Freeze AUTO+TRANSITION diagnostics right as TELEOP begins.

    This preserves the exact behavior formerly in DecodeEnv.step().
    """
    if state.auto_diag_locked:
        return
    if not (period_start == GamePeriod.TRANSITION and state.period == GamePeriod.TELEOPERATED):
        return

    state.auto_diag_score_red = int(state.red_score)
    state.auto_diag_score_blue = int(state.blue_score)

    state.auto_diag_pattern_points_red = int(state.red_score_breakdown.get("pattern", 0))
    state.auto_diag_pattern_points_blue = int(state.blue_score_breakdown.get("pattern", 0))

    state.auto_diag_classified_points_red = int(state.red_score_breakdown.get("classified", 0))
    state.auto_diag_classified_points_blue = int(state.blue_score_breakdown.get("classified", 0))

    state.auto_diag_overflow_points_red = int(state.red_score_breakdown.get("overflow", 0))
    state.auto_diag_overflow_points_blue = int(state.blue_score_breakdown.get("overflow", 0))

    state.auto_diag_leave_red = bool(state.red_score_breakdown.get("leave", 0) > 0)
    state.auto_diag_leave_blue = bool(state.blue_score_breakdown.get("leave", 0) > 0)

    state.auto_diag_fouls_red = int(state.red_auto_contact_fouls) + int(state.auto_diag_illegal_throws_red)
    state.auto_diag_fouls_blue = int(state.blue_auto_contact_fouls) + int(state.auto_diag_illegal_throws_blue)

    state.auto_diag_locked = True
