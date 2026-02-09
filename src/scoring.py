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
        # If base full credit was awarded by a late-match base protection violation,
        # keep it regardless of subsequent displacement.
        if getattr(r, "base_full_awarded", False):
            r.in_base_full = True
            r.in_base_partial = True
            continue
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

            # "Pattern RP" bonus events (modeled as flat +2 points per event)
            bd["rp_bonus"] = int(state.red_rp_bonus_events * sc.RP_BONUS_POINTS)

            # Fouls: opponent committed; points awarded to this alliance
            bd["foul"] = (state.blue_minor_fouls * sc.MINOR_FOUL_POINTS) + (state.blue_major_fouls * sc.MAJOR_FOUL_POINTS)

            # Pattern points are only added after AUTO (previous behavior)
            if state.period != GamePeriod.AUTONOMOUS:
                bd["pattern"] = state.red_pattern_auto_matches * sc.PATTERN_MATCH_POINTS

            state.red_score = int(sum(bd.values()))
        else:
            bd["classified"] = state.blue_classified_count * sc.CLASSIFIED_POINTS
            bd["overflow"] = state.blue_overflow_count * sc.OVERFLOW_POINTS

            bd["rp_bonus"] = int(state.blue_rp_bonus_events * sc.RP_BONUS_POINTS)

            bd["foul"] = (state.red_minor_fouls * sc.MINOR_FOUL_POINTS) + (state.red_major_fouls * sc.MAJOR_FOUL_POINTS)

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

        # Base
        robots = [r for r in state.robots if r.alliance == alliance]
        full = sum(1 for r in robots if r.in_base_full)
        part = sum(1 for r in robots if (r.in_base_partial and (not r.in_base_full)))
        base_pts = full * sc.BASE_FULL + part * sc.BASE_PARTIAL
        if full >= 2:
            base_pts += sc.BASE_BOTH_BONUS
        bd["base"] = int(base_pts)

        # Depot: count artifacts in the DEPOT TRIANGLE (bounded by field walls + diagonal tape)
        depot_tri = f.RED_DEPOT_TRI if is_red else f.BLUE_DEPOT_TRI
        a1, a2, a3 = depot_tri

        d_count = 0

        # Loose artifacts on field
        for art in state.artifacts:
            if geometry.point_in_triangle((float(art.x), float(art.y)), a1, a2, a3):
                d_count += 1

        # Held artifacts: count if robot footprint overlaps the depot triangle
        for r in state.robots:
            if r.alliance != alliance:
                continue
            rr = geometry.robot_rect(r.x, r.y, f.ROBOT_SIDE)
            if geometry.rect_intersects_triangle(rr, depot_tri):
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
