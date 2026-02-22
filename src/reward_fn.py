# src/reward_fn.py
"""
Reward computation for DECODE RL environment.

VERSION 11 (aligned with RewardWeights V11):
- Split foul penalty: minor_foul (3.0) + major_foul (9.0) replaces contact_foul (3.0 flat)
- carry_step raised to 0.20 (done in reward_shaping.py) — this module unchanged for that
- All V10 features: navigation, carry urgency, pattern matching, aim shaping
- Optional debug logging: DECODE_REWARD_DEBUG=1

All shaping weights come from src.reward_shaping.RewardWeights.
This module computes per-step rewards based on state changes.
"""
from __future__ import annotations

import math
import os
from typing import Any, Tuple

# Enable debug logging with environment variable: DECODE_REWARD_DEBUG=1
DEBUG = os.environ.get("DECODE_REWARD_DEBUG", "0") == "1"

# Single source of truth for reward knobs:
from src.decode_types import Alliance, ArtifactColor, GamePeriod
from src.reward_shaping import RewardWeights, DEFAULT_REWARD_WEIGHTS


# ---------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------

def _alliance_name(alliance_obj: Any) -> str:
    name = getattr(alliance_obj, "name", None)
    if isinstance(name, str) and name:
        return name
    return str(alliance_obj)


def _goal_pos_for_robot(env: Any, robot: Any) -> Tuple[float, float]:
    field = env.cfg.field
    if _alliance_name(getattr(robot, "alliance", "")) == "RED":
        gx, gy = field.RED_GOAL_POS
    else:
        gx, gy = field.BLUE_GOAL_POS
    return float(gx), float(gy)


def _normalize_angle(angle: float) -> float:
    """Wrap *angle* into the range (-pi, pi]."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _next_expected_color(env: Any, robot: Any, offset: int = 0) -> ArtifactColor | None:
    """Return the ArtifactColor needed at ramp position (current + offset), or None if no motif.

    offset=0: the very next ramp slot (used for navigation targeting).
    offset=N: N slots ahead (used when the agent already holds N artifacts,
              to check what color the N+1th pickup should be).
    """
    motif = getattr(env.state, "motif", "")
    if not motif:
        return None
    is_red = _alliance_name(getattr(robot, "alliance", "")) == "RED"
    ramp = env.state.red_ramp if is_red else env.state.blue_ramp
    expected_full = motif * 3  # e.g. "PGP" → "PGPPGPPGP"
    pos = ramp.count() + offset
    if pos >= len(expected_full):
        return None
    char = expected_full[pos]
    return ArtifactColor.PURPLE if char == "P" else ArtifactColor.GREEN


def _is_launch_legal(env: Any, robot: Any) -> bool:
    fn = getattr(env, "_launch_is_legal", None)
    if callable(fn):
        try:
            return bool(fn(robot))
        except Exception:
            return False
    return False


def _is_shot_ready(env: Any, robot: Any, _cached_legal: bool | None = None) -> bool:
    # Accept pre-computed legality result to avoid a second geometry call per step.
    is_legal = _cached_legal if _cached_legal is not None else _is_launch_legal(env, robot)
    if not is_legal:
        return False

    gx, gy = _goal_pos_for_robot(env, robot)
    dx = gx - float(robot.x)
    dy = gy - float(robot.y)
    dist = math.hypot(dx, dy)

    phy = env.cfg.physics
    max_range = float(getattr(phy, "LAUNCH_RANGE", 0.0))
    if max_range > 0.0 and dist > max_range:
        return False

    angle_to_goal = math.atan2(dy, dx)
    cur_angle = float(getattr(robot, "angle", 0.0))
    angle_diff = _normalize_angle(angle_to_goal - cur_angle)

    tol = float(getattr(phy, "LAUNCH_ANGLE_TOLERANCE", math.pi))
    return abs(angle_diff) <= tol


# ---------------------------------------------------------------
# Main reward function
# ---------------------------------------------------------------

def compute_reward(env: Any, weights: RewardWeights | None = None) -> float:
    """
    Compute and return per-step reward for DecodeEnv.

    REWARD HIERARCHY (V10):
    1. Scoring (shot_scored × load_bonus): 20-60 reward - DOMINANT
    2. Pickup (held_gain + correct_color_pickup): 12-16 per artifact - KEY MILESTONE
    3. Pattern match gain: +5 per ramp match increase after scoring
    4. Navigation (approach/orient/aim): Dense breadcrumbs, urgency-scaled, nearest-any-color targeting
    5. Penalties: stuck/spin/foul dense shaping; dry_fire/illegal MASKED by ActionMaskWrapper
    """
    w = weights if weights is not None else getattr(env, "reward_w", None) or DEFAULT_REWARD_WEIGHTS

    robot = env.state.robots[env.controlled_robot_idx]
    reward = 0.0

    # Step-local legality cache: compute once, reuse for enter_launch, enter_shot_ready,
    # and ready_zone checks below — avoids 2–3 redundant geometry calls per step.
    # Only relevant when carrying; skip when empty to avoid unnecessary geometry work.
    _cached_legal = _is_launch_legal(env, robot) if len(robot.artifacts_held) > 0 else False

    # Helper: compute positive deltas for counters
    def _delta_counter(attr: str) -> float:
        prev_attr = f"_prev_{attr}"
        prev_val = float(getattr(env, prev_attr, 0.0))
        cur_val = float(getattr(env, attr, 0.0))
        setattr(env, prev_attr, cur_val)
        d = cur_val - prev_val
        return d if d > 0.0 else 0.0

    # Task deltas from hero counters
    d_shot_attempt = _delta_counter("hero_shot_attempts")
    d_shot_scored = _delta_counter("hero_shot_scored")
    d_illegal = _delta_counter("hero_illegal_throws")
    d_minor_fouls = _delta_counter("hero_minor_fouls")
    d_major_fouls = _delta_counter("hero_major_fouls")
    d_stuck = _delta_counter("hero_stuck_steps")
    d_spin = _delta_counter("hero_spin_steps")

    # Artifact counts (prev_held needed before update for load_bonus calculation)
    held_count = int(len(robot.artifacts_held))
    prev_held = int(getattr(env, "_prev_artifacts_held", 0))

    # Carry urgency: scales goal-seeking rewards by held count (0,1→1.0, 2→1.5, 3→2.0)
    # Applied to: orientation_target, approach_target, carry_step, ready_zone
    # NOTE: carry_step=0.20 already makes camping net-negative at urgency=1.0 (-0.03/step).
    # Urgency adds proportional pressure when loaded but must stay moderate enough that
    # a random early-training policy can still discover the shoot reward (3-ball = 0.40/step,
    # not 1.00/step). Values (2.5, 5.0) caused entropy drift at ent_coef=0.005 over long runs.
    _CARRY_URGENCY = (1.0, 1.0, 1.5, 2.0)
    carry_urgency = _CARRY_URGENCY[min(held_count, 3)]

    # Score delta - DISABLED in V5 (redundant + delayed credit assignment)
    prev_red = float(getattr(env, "_last_red_score", 0.0))
    prev_blue = float(getattr(env, "_last_blue_score", 0.0))
    cur_red = float(env.state.red_score)
    cur_blue = float(env.state.blue_score)

    if _alliance_name(getattr(robot, "alliance", "")) == "RED":
        dscore = cur_red - prev_red
    else:
        dscore = cur_blue - prev_blue

    if d_shot_scored <= 0.0:  # Avoid double-count with shot_scored
        reward += float(getattr(w, "score_delta", 0.0)) * float(dscore)

    env._last_red_score = cur_red
    env._last_blue_score = cur_blue

    # Leave earned - one-time milestone
    leave_w = float(getattr(w, "leave_earned", 0.0))
    if leave_w != 0.0:
        cur_leave = bool(getattr(robot, "leave_earned", False))
        prev_leave = bool(getattr(env, "_prev_leave_earned", False))
        if cur_leave and not prev_leave:
            reward += leave_w
        env._prev_leave_earned = cur_leave

    # NAVIGATION: Dynamic targeting (carrying→goal, empty→nearest artifact)
    rx = float(robot.x)
    ry = float(robot.y)
    robot_angle = float(getattr(robot, "angle", 0.0))

    tx: float | None = None
    ty: float | None = None
    target_key: str = "none"  # Unique ID for anti-flicker logic

    if held_count > 0:
        # Carrying: target is goal/launch zone
        tx, ty = _goal_pos_for_robot(env, robot)
        target_key = "goal"
    else:
        # Empty: target is nearest any-color on-field artifact.
        # Color optimization happens at launch time via ball-sel override — the policy
        # should pick up whatever is closest to maximize pick efficiency. With a teammate
        # scoring simultaneously, the "correct" color slot shifts unpredictably, so
        # pre-optimizing at pick-up time is counterproductive. The policy learns color
        # awareness through the pattern_score reward (3pt classified vs 1pt overflow).
        fs = float(env.cfg.field.FIELD_SIZE)
        nearest_dist = float("inf")
        nx: float | None = None
        ny: float | None = None
        _in_auto = env.state.period == GamePeriod.AUTONOMOUS
        for a in env.state.artifacts:
            ax = float(a.x)
            ay = float(a.y)
            # During AUTO: skip opponent pre-staged artifacts — they're ungrabbable and
            # targeting them gives approach reward for futile trips (avg 24.85 blocked/ep).
            if (_in_auto and getattr(a, "pre_staged", False)
                    and getattr(a, "side", robot.alliance) != robot.alliance):
                continue
            if 0.0 <= ax <= fs and 0.0 <= ay <= fs:
                d = math.hypot(ax - rx, ay - ry)
                if d < nearest_dist:
                    nearest_dist = d
                    nx = ax
                    ny = ay
        if nx is not None and ny is not None:
            tx = nx
            ty = ny
            target_key = f"art:{nx:.4f},{ny:.4f}"

    # Reset distance cache on target change (anti-flicker, anti-oscillation)
    prev_target_key = str(getattr(env, "_prev_target_key", "none"))
    if target_key != prev_target_key:
        env._prev_dist_to_target = float("inf")
    env._prev_target_key = target_key

    # Apply navigation shaping if valid target exists
    if tx is not None and ty is not None:
        dx_target = tx - rx
        dy_target = ty - ry
        dist_to_target = math.hypot(dx_target, dy_target)

        angle_to_target = math.atan2(dy_target, dx_target)
        angle_error = abs(_normalize_angle(angle_to_target - robot_angle))

        # Orientation: smooth gradient (1.0 aligned → 0.0 opposite), urgency-scaled
        orient_w = float(getattr(w, "orientation_target", 0.0))
        if orient_w != 0.0 and dist_to_target > 1e-6:
            reward += orient_w * carry_urgency * (1.0 - (angle_error / math.pi))

        # Approach: distance progress, gated by angle (<45°), urgency-scaled
        approach_w = float(getattr(w, "approach_target", 0.0))
        if approach_w != 0.0 and math.isfinite(dist_to_target):
            prev_dist = float(getattr(env, "_prev_dist_to_target", float("inf")))
            if math.isfinite(prev_dist):
                dist_delta = prev_dist - dist_to_target
                if dist_delta > 0.0 and angle_error < (math.pi / 4.0):  # Anti-circle gate
                    reward += approach_w * carry_urgency * dist_delta
            env._prev_dist_to_target = dist_to_target
    else:
        env._prev_dist_to_target = float("inf")

    # Backward penalty - longitudinal velocity check (v_fwd = projection onto heading)
    backward_w = float(getattr(w, "backward_penalty", 0.0))
    if backward_w != 0.0:
        vx = float(getattr(robot, "velocity_x", 0.0))
        vy = float(getattr(robot, "velocity_y", 0.0))
        v_fwd = vx * math.cos(robot_angle) + vy * math.sin(robot_angle)
        bv_thresh = float(getattr(w, "backward_velocity_thresh", 0.5))
        if v_fwd < -bv_thresh:
            reward -= backward_w

    # Held gain - reward when artifact count increases
    cur_held = held_count
    d_held = cur_held - prev_held
    held_gain = float(getattr(w, "held_gain", 0.0))
    if d_held > 0 and held_gain != 0.0:
        reward += held_gain * float(d_held)

    # Color-correct pickup bonus: reward picking up an artifact whose color is needed
    # in any remaining unfilled motif slot (accounting for what is currently held).
    # With ball-selection shooting the agent can fire any slot in any order, so we
    # check whether the new ball's color appears anywhere in the remaining pattern
    # rather than at a specific FIFO position.
    correct_pickup_w = float(getattr(w, "correct_color_pickup", 0.0))
    if d_held > 0 and correct_pickup_w != 0.0:
        newly_picked = robot.artifacts_held[-d_held:]
        motif_str = getattr(env.state, "motif", "")
        is_red_r = _alliance_name(getattr(robot, "alliance", "")) == "RED"
        ramp_r = env.state.red_ramp if is_red_r else env.state.blue_ramp
        ramp_fill = ramp_r.count()
        if motif_str:
            expected_full = motif_str * 3      # e.g. "PGP" → "PGPPGPPGP"
            # Compute per-color deficit: how many of each color are needed in the next
            # MAX_HOLD slots of the pattern, minus what was ALREADY held before this pickup.
            # This avoids the set-based approach that becomes {'P','G'} for mixed motifs.
            _MAX_HOLD = 3
            window_end = min(ramp_fill + _MAX_HOLD, len(expected_full))
            needed_window = expected_full[ramp_fill:window_end]
            need_P = needed_window.count("P")
            need_G = needed_window.count("G")
            # Subtract colors already in hand BEFORE this pickup step
            prev_held_arts = robot.artifacts_held[:-d_held]  # held before new pickups
            for held_art in prev_held_arts:
                if held_art.color == ArtifactColor.PURPLE:
                    need_P = max(0, need_P - 1)
                else:
                    need_G = max(0, need_G - 1)
            # Reward each new pickup that fills a remaining deficit (consume deficit as we go)
            for a in newly_picked:
                if a.color == ArtifactColor.PURPLE and need_P > 0:
                    reward += correct_pickup_w
                    need_P -= 1
                    if DEBUG:
                        print(f"[REWARD] CORRECT COLOR PICKUP: +{correct_pickup_w} "
                              f"(got PURPLE, deficit P={need_P+1} G={need_G})")
                elif a.color != ArtifactColor.PURPLE and need_G > 0:
                    reward += correct_pickup_w
                    need_G -= 1
                    if DEBUG:
                        print(f"[REWARD] CORRECT COLOR PICKUP: +{correct_pickup_w} "
                              f"(got GREEN, deficit P={need_P} G={need_G+1})")

    env._prev_artifacts_held = cur_held

    # Carry cycle - time penalty + one-time enter bonuses (anti-double-dip state tracking)
    carry_step_pen = float(getattr(w, "carry_step", 0.0))
    enter_launch_bonus = float(getattr(w, "enter_launch_legal", 0.0))
    enter_ready_bonus = float(getattr(w, "enter_shot_ready", 0.0))

    if cur_held > 0:
        if not bool(getattr(env, "_carrycycle_active", False)):
            env._carrycycle_active = True
            env._carrycycle_enter_launch_paid = False
            env._carrycycle_enter_ready_paid = False

        if carry_step_pen != 0.0:
            reward -= carry_step_pen * carry_urgency

        if enter_launch_bonus != 0.0:
            if _cached_legal and not bool(getattr(env, "_carrycycle_enter_launch_paid", False)):
                reward += enter_launch_bonus
                env._carrycycle_enter_launch_paid = True

        if enter_ready_bonus != 0.0:
            if _is_shot_ready(env, robot, _cached_legal) and not bool(getattr(env, "_carrycycle_enter_ready_paid", False)):
                reward += enter_ready_bonus
                env._carrycycle_enter_ready_paid = True
    else:
        env._carrycycle_active = False
        env._carrycycle_enter_launch_paid = False
        env._carrycycle_enter_ready_paid = False

    # Ready zone - magnetic reward for staying in launch zone with artifacts, urgency-scaled
    ready_zone_w = float(getattr(w, "ready_zone", 0.0))
    in_legal_zone = cur_held > 0 and _cached_legal
    if ready_zone_w != 0.0 and in_legal_zone:
        reward += ready_zone_w * carry_urgency

    # Aim quality - dense cos(angle_error) gradient when carrying + in legal zone.
    # Teaches the agent to turn toward the goal to unlock the shot-ready mask.
    # NOT scaled by carry_urgency — this is a fine-tuning signal, not a goal-seeking
    # one. Scaling it would make camping-while-aimed more profitable than scoring.
    aim_w = float(getattr(w, "aim_quality_step", 0.0))
    if aim_w != 0.0 and in_legal_zone:
        gx, gy = _goal_pos_for_robot(env, robot)
        dx_aim = gx - rx
        dy_aim = gy - ry
        dist_aim = math.hypot(dx_aim, dy_aim)
        if dist_aim > 1e-6:
            angle_to_goal = math.atan2(dy_aim, dx_aim)
            angle_err = abs(_normalize_angle(angle_to_goal - robot_angle))
            # cos gives smooth gradient: 1.0 at perfect aim, 0 at 90°, <0 beyond
            reward += aim_w * max(0.0, math.cos(angle_err))

    # Dry fire detection - 4-way evidence check (prev_held, d_held, scored, illegal)
    attempt_w = float(getattr(w, "shot_attempt", 0.0))
    dry_fire_w = float(getattr(w, "dry_fire", 0.0))

    if d_shot_attempt > 0.0:
        had_ammo_evidence = (
            prev_held > 0 or      # Had ammo at start
            d_held < 0 or         # Inventory decreased
            d_shot_scored > 0 or  # Scored a goal
            d_illegal > 0         # Illegal throw (wrong spot)
        )

        if had_ammo_evidence:
            d_legal_attempts = float(d_shot_attempt - d_illegal)
            if attempt_w != 0.0 and d_legal_attempts > 0.0:
                reward += attempt_w * d_legal_attempts

            if DEBUG:
                print(f"[REWARD] LEGIT SHOT: prev_held={prev_held}, d_held={d_held}, "
                      f"scored={d_shot_scored}, illegal={d_illegal}")
        else:
            # Dry fire - no ammo but pressed launch (anti-spam penalty)
            if dry_fire_w != 0.0:
                reward -= dry_fire_w * float(d_shot_attempt)

                if DEBUG:
                    print(f"[REWARD] DRY FIRE PENALTY: -{dry_fire_w * d_shot_attempt} "
                          f"(prev_held={prev_held}, cur_held={cur_held})")

    # Shot scored - scaled by load_bonus (prev_held) to incentivize full-load scoring
    scored_w = float(getattr(w, "shot_scored", 0.0))
    if d_shot_scored > 0.0 and scored_w != 0.0:
        load_bonus = float(max(prev_held, 1))
        reward += scored_w * load_bonus * float(d_shot_scored)

    # Pattern match gain - reward when ramp pattern matches increase (after scoring)
    pattern_scored_w = float(getattr(w, "pattern_match_scored", 0.0))
    if pattern_scored_w != 0.0:
        is_red = _alliance_name(getattr(robot, "alliance", "")) == "RED"
        ramp = env.state.red_ramp if is_red else env.state.blue_ramp
        motif = getattr(env.state, "motif", "")
        cur_pattern_matches = float(ramp.count_pattern_matches(motif)) if motif else 0.0
        prev_pattern_matches = float(getattr(env, "_prev_pattern_matches", 0.0))
        d_pattern = cur_pattern_matches - prev_pattern_matches
        if d_pattern > 0.0:
            reward += pattern_scored_w * d_pattern
            if DEBUG:
                print(f"[REWARD] PATTERN MATCH GAIN: +{pattern_scored_w * d_pattern} "
                      f"(matches {prev_pattern_matches} → {cur_pattern_matches})")
        env._prev_pattern_matches = cur_pattern_matches

    # Shot color match/miss - immediate reward for correct ball selection at fire time.
    # hero_shot_color_match/miss are set by interactions.py for classified shots only
    # (not overflow, not fouls).  Uses _delta_counter which auto-updates _prev_*.
    d_color_match = _delta_counter("hero_shot_color_match")
    d_color_miss  = _delta_counter("hero_shot_color_miss")
    color_match_w = float(getattr(w, "shot_color_match", 0.0))
    color_miss_w  = float(getattr(w, "shot_color_miss", 0.0))
    if d_color_match > 0.0 and color_match_w != 0.0:
        reward += color_match_w * d_color_match
        if DEBUG:
            print(f"[REWARD] SHOT COLOR MATCH: +{color_match_w * d_color_match}")
    if d_color_miss > 0.0 and color_miss_w != 0.0:
        reward -= color_miss_w * d_color_miss
        if DEBUG:
            print(f"[REWARD] SHOT COLOR MISS: -{color_miss_w * d_color_miss}")

    # Penalties - sparse (illegal, foul) and dense (stuck, spin, proximity)
    illegal_w = float(getattr(w, "illegal_throw", 0.0))
    if d_illegal > 0.0 and illegal_w != 0.0:
        reward -= illegal_w * float(d_illegal)

    minor_foul_w = float(getattr(w, "minor_foul", 0.0))
    if d_minor_fouls > 0.0 and minor_foul_w != 0.0:
        reward -= minor_foul_w * float(d_minor_fouls)
    major_foul_w = float(getattr(w, "major_foul", 0.0))
    if d_major_fouls > 0.0 and major_foul_w != 0.0:
        reward -= major_foul_w * float(d_major_fouls)

    # AUTO contact foul (G402.A) — separate heavier penalty for contacting
    # an opponent fully in their own half during AUTO.
    auto_foul_w = float(getattr(w, "auto_contact_foul", 0.0))
    if auto_foul_w != 0.0 and env.state.period == GamePeriod.AUTONOMOUS:
        # Use the true AUTO contact foul counter for the hero's alliance.
        # This is the rule-level signal (G402.A), not the generic hero collision proxy.
        if robot.alliance == Alliance.RED:
            cur_auto_fouls = float(getattr(env.state, "red_auto_contact_fouls", 0.0))
        else:
            cur_auto_fouls = float(getattr(env.state, "blue_auto_contact_fouls", 0.0))
        prev_auto_fouls = float(getattr(env, "_prev_auto_contact_fouls", 0.0))
        d_auto_fouls = cur_auto_fouls - prev_auto_fouls
        if d_auto_fouls > 0.0:
            reward -= auto_foul_w * d_auto_fouls
        env._prev_auto_contact_fouls = cur_auto_fouls

    # Dense opponent proximity penalty (AUTO only) — gradient signal to steer
    # away from opponents before a collision/foul occurs.
    prox_w = float(getattr(w, "auto_opponent_proximity_step", 0.0))
    prox_radius = float(getattr(w, "auto_opponent_proximity_radius", 30.0))
    if prox_w != 0.0 and env.state.period == GamePeriod.AUTONOMOUS and prox_radius > 0.0:
        hero_alliance = robot.alliance
        for other in env.state.robots:
            if other is robot:
                continue
            if other.alliance == hero_alliance:
                continue
            ox = float(other.x)
            oy = float(other.y)
            dist_opp = math.hypot(ox - rx, oy - ry)
            if dist_opp < prox_radius and dist_opp > 1e-6:
                # Forward component toward opponent: dot(heading, direction_to_opp)
                dir_x = (ox - rx) / dist_opp
                dir_y = (oy - ry) / dist_opp
                fwd_toward = math.cos(robot_angle) * dir_x + math.sin(robot_angle) * dir_y
                if fwd_toward > 0.0:
                    # Scale: stronger when closer (linear falloff)
                    closeness = 1.0 - (dist_opp / prox_radius)
                    reward -= prox_w * fwd_toward * closeness

    # Blocked pre-staged pickup penalty (AUTO G402.B) — fires when agent tries to grab an
    # opponent pre-staged artifact; approach-target filtering (above) removes the positive pull,
    # this penalty adds an explicit negative signal to reinforce avoidance.
    pick_blocked_w = float(getattr(w, "pick_foul_blocked", 0.0))
    if pick_blocked_w != 0.0:
        cur_blocked = float(getattr(env.state, "blocked_prestaged_pickup_hero", 0.0))
        prev_blocked = float(getattr(env, "_prev_blocked_prestaged_hero", 0.0))
        d_blocked = cur_blocked - prev_blocked
        if d_blocked > 0.0:
            reward -= pick_blocked_w * d_blocked
        env._prev_blocked_prestaged_hero = cur_blocked

    stuck_w = float(getattr(w, "stuck_step", 0.0))
    if d_stuck > 0.0 and stuck_w != 0.0:
        reward -= stuck_w * float(d_stuck)

    spin_w = float(getattr(w, "spin_step", 0.0))
    if d_spin > 0.0 and spin_w != 0.0:
        reward -= spin_w * float(d_spin)

    # Safety check
    if not math.isfinite(reward):
        return 0.0
    return float(reward)
