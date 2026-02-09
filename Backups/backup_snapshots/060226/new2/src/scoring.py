"""
src.scoring

Scoring and endgame evaluation for the DECODE environment.

Boundary rules:
- This module MUST NOT import DecodeEnv, renderer code, or Gymnasium.
- It operates purely on (state, cfg) and helper geometry functions.
"""

from __future__ import annotations

from typing import Dict

from src.decode_types import Alliance, GamePeriod, GameState, Config
from src import geometry


def assess_auto_pattern_end_of_auto(state: GameState) -> None:
    """Record pattern matches achieved during AUTO (counted once at end of AUTO)."""
    state.red_pattern_auto_matches = state.red_ramp.count_pattern_matches(state.motif)
    state.blue_pattern_auto_matches = state.blue_ramp.count_pattern_matches(state.motif)


def assess_teleop_pattern_end_of_match(state: GameState) -> None:
    """Record pattern matches achieved during TELEOP (counted once at match end)."""
    state.red_pattern_teleop_matches = state.red_ramp.count_pattern_matches(state.motif)
    state.blue_pattern_teleop_matches = state.blue_ramp.count_pattern_matches(state.motif)


def check_base_zones(state: GameState, cfg: Config) -> None:
    """Update per-robot base zone flags used for endgame scoring."""
    f = cfg.field
    for r in state.robots:
        bx, by = (f.RED_BASE_X, f.RED_BASE_Y) if r.alliance == Alliance.RED else (f.BLUE_BASE_X, f.BLUE_BASE_Y)
        half = f.ROBOT_SIDE / 2.0
        rl, rr, rb, rt = r.x - half, r.x + half, r.y - half, r.y + half
        r.in_base_full = (rl >= bx[0] and rr <= bx[1] and rb >= by[0] and rt <= by[1])
        r.in_base_partial = (rr > bx[0] and rl < bx[1] and rt > by[0] and rb < by[1])


def update_scores(state: GameState, cfg: Config) -> None:
    """Update running score breakdowns and totals (when final scores are not locked)."""
    if state.final_scores_locked:
        return

    sc = cfg.scoring

    for alliance in (Alliance.RED, Alliance.BLUE):
        bd: Dict[str, int] = state.red_score_breakdown if alliance == Alliance.RED else state.blue_score_breakdown

        # Reset breakdown keys to 0 (keep existing keys stable)
        for k in bd:
            bd[k] = 0

        # LEAVE points (per robot)
        for r in state.robots:
            if r.alliance == alliance and r.leave_earned:
                bd["leave"] += sc.LEAVE_POINTS

        if alliance == Alliance.RED:
            bd["classified"] = state.red_classified_count * sc.CLASSIFIED_POINTS
            bd["overflow"] = state.red_overflow_count * sc.OVERFLOW_POINTS

            # Fouls: opponent committed; points awarded to this alliance
            bd["foul"] = state.blue_auto_contact_fouls * sc.MINOR_FOUL_POINTS

            # Pattern points are only added after AUTO (previous behavior)
            if state.period != GamePeriod.AUTONOMOUS:
                bd["pattern"] = state.red_pattern_auto_matches * sc.PATTERN_MATCH_POINTS

            state.red_score = int(sum(bd.values()))
        else:
            bd["classified"] = state.blue_classified_count * sc.CLASSIFIED_POINTS
            bd["overflow"] = state.blue_overflow_count * sc.OVERFLOW_POINTS

            bd["foul"] = state.red_auto_contact_fouls * sc.MINOR_FOUL_POINTS

            if state.period != GamePeriod.AUTONOMOUS:
                bd["pattern"] = state.blue_pattern_auto_matches * sc.PATTERN_MATCH_POINTS

            state.blue_score = int(sum(bd.values()))


def final_scoring(state: GameState, cfg: Config) -> None:
    """Apply final scoring at match end (endgame base + depot + total pattern)."""
    if state.final_scores_locked:
        return

    update_scores(state, cfg)
    assess_teleop_pattern_end_of_match(state)

    sc = cfg.scoring
    f = cfg.field

    for alliance in (Alliance.RED, Alliance.BLUE):
        is_red = (alliance == Alliance.RED)
        bd = state.red_score_breakdown if is_red else state.blue_score_breakdown
        depot_seg = f.RED_DEPOT_SEG if is_red else f.BLUE_DEPOT_SEG

        # Base
        robots = [r for r in state.robots if r.alliance == alliance]
        full = sum(1 for r in robots if r.in_base_full)
        part = sum(1 for r in robots if (r.in_base_partial and (not r.in_base_full)))
        base_pts = full * sc.BASE_FULL + part * sc.BASE_PARTIAL
        if full >= 2:
            base_pts += sc.BASE_BOTH_BONUS
        bd["base"] = int(base_pts)

        # Depot: count artifacts close enough to depot segment (incl held artifacts if robot overlaps segment)
        (ax, ay), (bx, by) = depot_seg
        tape_half = f.LAUNCH_LINE_TAPE_WIDTH / 2.0
        art_r = cfg.physics.ARTIFACT_DIAMETER / 2.0

        d_count = 0
        for art in state.artifacts:
            if geometry.point_to_segment_distance(art.x, art.y, ax, ay, bx, by) <= (tape_half + art_r + 1e-9):
                d_count += 1
        for r in state.robots:
            rr = geometry.robot_rect(r.x, r.y, f.ROBOT_SIDE)
            if geometry.segment_distance_to_rect((ax, ay), (bx, by), rr) <= (tape_half + 1e-9):
                d_count += len(r.artifacts_held)
        bd["depot"] = int(d_count * sc.DEPOT_POINTS)

        # Pattern total (auto + teleop)
        auto_m = state.red_pattern_auto_matches if is_red else state.blue_pattern_auto_matches
        tele_m = state.red_pattern_teleop_matches if is_red else state.blue_pattern_teleop_matches
        bd["pattern"] = int((auto_m + tele_m) * sc.PATTERN_MATCH_POINTS)

        if is_red:
            state.red_score = int(sum(bd.values()))
        else:
            state.blue_score = int(sum(bd.values()))

    state.final_scores_locked = True
