from __future__ import annotations

import math
import random
from typing import Tuple

import numpy as np

from src.decode_types import AILevel, Alliance, Config, GamePeriod, GameState, Robot

def simple_scripted_policy(
    robot: Robot,
    state: GameState,
    cfg: Config,
    launch_legal_fn=None,
    launch_legal_at_fn=None,
    level: AILevel = AILevel.SMART,
    debug_out=None,
) -> np.ndarray:
    """
    Multi-level rule-based policy.
    
    Levels:
    - RANDOM: Random valid actions
    - BASIC: Simple greedy (1 ball, immediate shoot)
    - SMART: Pattern-aware, 3-ball collection, nearby check
    - EXPERT: Full strategic with endgame BASE priority
    """

    # Use per-env RNG if provided (via debug_out["__py_rng"]); fall back to module-level random.
    py_rng = None
    if isinstance(debug_out, dict):
        py_rng = debug_out.get("__py_rng", None)
    if py_rng is None:
        py_rng = random

    # ========================================
    # LEVEL 0: RANDOM
    # ========================================
    if level == AILevel.RANDOM:
        return np.array([
            py_rng.uniform(-1, 1),   # move
            py_rng.uniform(-1, 1),   # turn
            1.0 if py_rng.random() > 0.7 else 0.0,  # pickup
            1.0 if py_rng.random() > 0.9 else 0.0,  # launch
            0.0,                     # gate
            0.0,                     # ball_sel (slot 0 default)
        ], dtype=np.float32)
    # Stuck-tracking (per-env if a dict is provided via debug_out)
    # ----------------------------------------------------------
    mem = None
    if isinstance(debug_out, dict):
        mem = debug_out.setdefault("__mem__", {})
    if mem is None:
        if not hasattr(simple_scripted_policy, "_mem"):
            simple_scripted_policy._mem = {}
        mem = simple_scripted_policy._mem

    stuck = mem.setdefault("stuck", {})
    key = (robot.alliance, robot.robot_id)

    st = stuck.get(key)
    if st is None:
        st = {"last_x": robot.x, "last_y": robot.y, "still_steps": 0, "escape_steps": 0, "escape_angle": 0.0, "nav_x": robot.x, "nav_y": robot.y, "prev_tgt_dist": None, "no_progress_steps": 0, "force_replan": 0}
        stuck[key] = st

    # ========================================
    # COMMON SETUP (for BASIC, SMART, EXPERT)
    # ========================================
    action = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    # action layout: [move, turn, pickup, launch, gate, ball_sel]
    aiming_at_goal = False
    nav_x, nav_y = robot.x, robot.y
    turn_x, turn_y = robot.x, robot.y

    # Local helpers
    def _dist(a: Tuple[float, float], b: Tuple[float, float]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def _point_to_segment_distance(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
        abx, aby = bx - ax, by - ay
        apx, apy = px - ax, py - ay
        denom = abx * abx + aby * aby
        if denom <= 1e-9:
            return math.hypot(px - ax, py - ay)
        t = (apx * abx + apy * aby) / denom
        t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
        cx, cy = ax + t * abx, ay + t * aby
        return math.hypot(px - cx, py - cy)

    def _obstacle_penalty(spot: Tuple[float, float]) -> float:
        sx, sy = spot
        penalty = 0.0
        for other in state.robots:
            if other is robot:
                continue
            d = math.hypot(other.x - sx, other.y - sy)
            near0 = cfg.field.ROBOT_SIDE
            near1 = cfg.field.ROBOT_SIDE * 1.5
            near2 = cfg.field.ROBOT_SIDE * 2.25
            if d < near0:
                penalty += 250.0
            elif d < near1:
                penalty += 90.0
            elif d < near2:
                penalty += 25.0

        gx, gy = goal_pos
        for other in state.robots:
            if other is robot:
                continue
            if _dist((sx, sy), (other.x, other.y)) < _dist((sx, sy), (gx, gy)):
                dseg = _point_to_segment_distance(other.x, other.y, sx, sy, gx, gy)
                if dseg < 8.0:
                    penalty += 160.0
                elif dseg < 14.0:
                    penalty += 60.0
        return penalty

    def _is_legal_candidate(xy: Tuple[float, float]) -> bool:
        # 1. Geometry check
        if launch_legal_at_fn is not None:
            if not launch_legal_at_fn(xy[0], xy[1], robot_side=cfg.field.ROBOT_SIDE):
                return False
        
        # 2. AUTO Boundary Check (Fix for Crossing)
        if state.period == GamePeriod.AUTONOMOUS:
            # Blue must stay Left (< 72), Red must stay Right (>= 72)
            # We add a small buffer (e.g. 8 inches) to ensure they don't even touch the line
            buffer = 8.0
            if robot.alliance == Alliance.RED and xy[0] < (cfg.field.MIDLINE_X + buffer):
                return False
            if robot.alliance == Alliance.BLUE and xy[0] > (cfg.field.MIDLINE_X - buffer):
                return False
                
        return True

    # Own goal / gate / ramp
    if robot.alliance == Alliance.RED:
        goal_pos = cfg.field.RED_GOAL_POS
        gate = state.red_gate
        ramp = state.red_ramp
        own_depot_seg = 5
    else:
        goal_pos = cfg.field.BLUE_GOAL_POS
        gate = state.blue_gate
        ramp = state.blue_ramp
        own_depot_seg = 4

    # Candidate shooting points caching
    if not hasattr(simple_scripted_policy, "_shot_cache"):
        simple_scripted_policy._shot_cache = {}

    cache_key = (cfg.field.TOP_LAUNCH_TRI, cfg.field.BOTTOM_LAUNCH_TRI, cfg.field.LAUNCH_LINE_SEGMENTS)
    if cache_key not in simple_scripted_policy._shot_cache:
        def _sign(px, py, ax, ay, bx, by):
            return (px - bx) * (ay - by) - (ax - bx) * (py - by)

        def _point_in_triangle(px, py, tri):
            (x1, y1), (x2, y2), (x3, y3) = tri
            b1 = _sign(px, py, x1, y1, x2, y2) < 0.0
            b2 = _sign(px, py, x2, y2, x3, y3) < 0.0
            b3 = _sign(px, py, x3, y3, x1, y1) < 0.0
            return (b1 == b2) and (b2 == b3)

        def _grid_points_in_triangle(tri, step: float, margin: float):
            xs = [p[0] for p in tri]
            ys = [p[1] for p in tri]
            minx, maxx = min(xs), max(xs)
            miny, maxy = min(ys), max(ys)
            pts = []
            x = minx + margin
            while x <= (maxx - margin + 1e-6):
                y = miny + margin
                while y <= (maxy - margin + 1e-6):
                    if _point_in_triangle(x, y, tri):
                        pts.append((float(x), float(y)))
                    y += step
                x += step
            return pts

        top_zone_pts = _grid_points_in_triangle(cfg.field.TOP_LAUNCH_TRI, step=12.0, margin=6.0)
        bot_zone_pts = _grid_points_in_triangle(cfg.field.BOTTOM_LAUNCH_TRI, step=8.0, margin=3.0)

        line_pts = []
        for seg_idx, (p1, p2) in enumerate(cfg.field.LAUNCH_LINE_SEGMENTS):
            ax, ay = p1
            bx, by = p2
            for t in (0.25, 0.50, 0.75):
                x = ax + t * (bx - ax)
                y = ay + t * (by - ay)
                line_pts.append((seg_idx, (float(x), float(y))))

        def _dedup_points(points, tol=0.5):
            out = []
            for pt in points:
                if all(math.hypot(pt[0] - q[0], pt[1] - q[1]) > tol for q in out):
                    out.append(pt)
            return out

        top_zone_pts = _dedup_points(top_zone_pts)
        bot_zone_pts = _dedup_points(bot_zone_pts)

        dedup_lines = []
        for seg_idx, pt in line_pts:
            if all(math.hypot(pt[0] - qpt[1][0], pt[1] - qpt[1][1]) > 0.5 for qpt in dedup_lines):
                dedup_lines.append((seg_idx, pt))

        simple_scripted_policy._shot_cache[cache_key] = {
            "top_zone": top_zone_pts,
            "bot_zone": bot_zone_pts,
            "lines": dedup_lines,
        }
    
    # --------------------------------------------------------
    # EXPERT: Endgame BASE priority (check first!)
    # --------------------------------------------------------
    time_remaining = (cfg.physics.AUTO_TIME + cfg.physics.TRANSITION_TIME + cfg.physics.TELEOP_TIME) - state.time_elapsed
    
    if level == AILevel.EXPERT and state.period == GamePeriod.TELEOPERATED and time_remaining < 12.0:
        # ENDGAME: Go to BASE zone!
        if robot.alliance == Alliance.RED:
            base_center = ((cfg.field.RED_BASE_X[0] + cfg.field.RED_BASE_X[1]) / 2,
                          (cfg.field.RED_BASE_Y[0] + cfg.field.RED_BASE_Y[1]) / 2)
        else:
            base_center = ((cfg.field.BLUE_BASE_X[0] + cfg.field.BLUE_BASE_X[1]) / 2,
                          (cfg.field.BLUE_BASE_Y[0] + cfg.field.BLUE_BASE_Y[1]) / 2)
        
        nav_x, nav_y = base_center
        turn_x, turn_y = base_center
        
        # Still try to shoot if we're holding and in range
        if len(robot.artifacts_held) > 0:
            legal = launch_legal_fn(robot) if launch_legal_fn else True
            dist_to_goal = _dist((robot.x, robot.y), goal_pos)
            if legal and dist_to_goal < cfg.physics.LAUNCH_RANGE:
                turn_x, turn_y = goal_pos
                aiming_at_goal = True
        
        # Skip to movement control
        # (We'll handle this at the end with the common movement code)
    
    # --------------------------------------------------------
    # BASIC LEVEL: Simple greedy (shoot immediately with 1+ ball)
    # --------------------------------------------------------
    elif level == AILevel.BASIC:
        shot_cache = simple_scripted_policy._shot_cache[cache_key]
        
        if len(robot.artifacts_held) > 0:
            # Have artifact(s) - go shoot immediately
            legal_now = True if launch_legal_fn is None else bool(launch_legal_fn(robot))
            dist_to_goal_now = _dist((robot.x, robot.y), goal_pos)
            
            if legal_now and dist_to_goal_now < cfg.physics.LAUNCH_RANGE:
                nav_x, nav_y = robot.x, robot.y
                turn_x, turn_y = goal_pos
                aiming_at_goal = True
            else:
                # Go to a simple shooting spot (own depot line)
                if robot.alliance == Alliance.RED:
                    nav_x, nav_y = 132.0, 132.0
                else:
                    nav_x, nav_y = 12.0, 132.0
                
                if _dist((robot.x, robot.y), (nav_x, nav_y)) < 6.0:
                    turn_x, turn_y = goal_pos
                    aiming_at_goal = True
                else:
                    turn_x, turn_y = nav_x, nav_y
        else:
            # No artifacts - find nearest one (no pattern preference)
            nearest_artifact = None
            min_dist = float("inf")
            
            for artifact in state.artifacts:
                if 0 <= artifact.x <= cfg.field.FIELD_SIZE and 0 <= artifact.y <= cfg.field.FIELD_SIZE:
                    if state.period == GamePeriod.AUTONOMOUS:
                        if artifact.pre_staged and artifact.side != robot.alliance:
                            continue
                        if robot.alliance == Alliance.RED and artifact.x < cfg.field.MIDLINE_X:
                            continue
                        if robot.alliance == Alliance.BLUE and artifact.x > cfg.field.MIDLINE_X:
                            continue
                    
                    dist = math.hypot(artifact.x - robot.x, artifact.y - robot.y)
                    if dist < min_dist:
                        min_dist = dist
                        nearest_artifact = artifact
            
            if nearest_artifact:
                nav_x, nav_y = nearest_artifact.x, nearest_artifact.y
                turn_x, turn_y = nav_x, nav_y
                if min_dist < cfg.physics.PICKUP_RANGE:
                    action[2] = 1.0
            else:
                nav_x, nav_y = 72.0, 72.0
                turn_x, turn_y = nav_x, nav_y
    
# --------------------------------------------------------
    # SMART/EXPERT PICKUP LOGIC: Check for nearby reachable artifacts
    # --------------------------------------------------------
    elif level in (AILevel.SMART, AILevel.EXPERT):
        
        # --- EXPERT: Calculate strategic context ---
        if level == AILevel.EXPERT:
            # Score differential (positive = we're winning)
            if robot.alliance == Alliance.RED:
                score_diff = state.red_score - state.blue_score
            else:
                score_diff = state.blue_score - state.red_score
            
            # Pattern analysis
            pattern_matches = ramp.count_pattern_matches(state.motif)
            pattern_match_rate = pattern_matches / max(1, ramp.count())
        
        # --- Determine if robot is on opponent's side ---
        if robot.alliance == Alliance.RED:
            on_opponent_side = robot.x < cfg.field.MIDLINE_X
            own_side_x = cfg.field.MIDLINE_X + 20.0  # Safe retreat position
        else:
            on_opponent_side = robot.x > cfg.field.MIDLINE_X
            own_side_x = cfg.field.MIDLINE_X - 20.0
        
        # --- EXPERT AUTO: Check for nearby opponents (retreat trigger) ---
        must_retreat = False
        if level == AILevel.EXPERT and state.period == GamePeriod.AUTONOMOUS and on_opponent_side:
            for opp in state.robots:
                if opp.alliance != robot.alliance:
                    dist_to_opp = math.hypot(robot.x - opp.x, robot.y - opp.y)
                    # Opponent too close while we're on their side - RETREAT!
                    if dist_to_opp < 20.0:
                        must_retreat = True
                        break
        
        if must_retreat:
            # Emergency retreat to own side
            nav_x, nav_y = own_side_x, robot.y
            turn_x, turn_y = own_side_x, robot.y
            # Skip all other logic - just get out!
        
        else:
            # --- Helper: Check if crossing midline for a target is safe ---
            def is_crossing_safe_for_target(target_x, target_y):
                """Returns True if we can safely go to this target during AUTO."""
                if state.period != GamePeriod.AUTONOMOUS:
                    return True  # No restrictions in TELEOP
                
                # Is target on opponent's side?
                if robot.alliance == Alliance.RED:
                    target_on_opp_side = target_x < cfg.field.MIDLINE_X
                else:
                    target_on_opp_side = target_x > cfg.field.MIDLINE_X
                
                if not target_on_opp_side:
                    return True  # Target is on our side, always safe
                
                # Target is on opponent's side - check for nearby opponents
                for opp in state.robots:
                    if opp.alliance != robot.alliance:
                        # Is opponent on their own side? (where they're protected)
                        if opp.alliance == Alliance.RED:
                            opp_on_own_side = opp.x > cfg.field.MIDLINE_X
                        else:
                            opp_on_own_side = opp.x < cfg.field.MIDLINE_X
                        
                        if opp_on_own_side:
                            # Distance from opponent to our target
                            dist_opp_to_target = math.hypot(opp.x - target_x, opp.y - target_y)
                            # Distance from opponent to midline (how far into their side)
                            dist_opp_from_mid = abs(opp.x - cfg.field.MIDLINE_X)
                            
                            # UNSAFE if opponent is close to our target
                            if dist_opp_to_target < 30.0:
                                return False
                            
                            # UNSAFE if opponent is near midline (might intercept us)
                            if dist_opp_from_mid < 24.0 and dist_opp_to_target < 48.0:
                                return False
                
                return True  # Safe to cross
            
            # --- Helper: Check if artifact is a valuable target worth crossing for ---
            def is_valuable_cross_target(artifact):
                """Returns True if this artifact is worth the risk of crossing midline."""
                # Get preferred color for pattern
                expected_pattern = state.motif * 3
                next_idx = ramp.count()
                preferred_color = expected_pattern[next_idx] if next_idx < len(expected_pattern) else None
                
                # Is it the color we need?
                if preferred_color and artifact.color.value == preferred_color:
                    return True
                
                # Is it close to the midline (low risk)?
                dist_from_mid = abs(artifact.x - cfg.field.MIDLINE_X)
                if dist_from_mid < 12.0:
                    return True  # Close to midline, low risk
                
                return False  # Not worth the risk
            
            # --- Build list of reachable artifacts ---
            reachable_artifacts = []
            for artifact in state.artifacts:
                if not (0 <= artifact.x <= cfg.field.FIELD_SIZE and 0 <= artifact.y <= cfg.field.FIELD_SIZE):
                    continue
                
                # AUTO period restrictions
                if state.period == GamePeriod.AUTONOMOUS:
                    # Rule: Cannot touch opponent's pre-staged artifacts on their side
                    if artifact.pre_staged and artifact.side != robot.alliance:
                        continue
                    
                    # SMART: Conservative - stay on own side
                    if level == AILevel.SMART:
                        if robot.alliance == Alliance.RED and artifact.x < cfg.field.MIDLINE_X:
                            continue
                        if robot.alliance == Alliance.BLUE and artifact.x > cfg.field.MIDLINE_X:
                            continue
                    
                    # EXPERT: Can cross if safe and valuable
                    if level == AILevel.EXPERT:
                        # Check if artifact is on opponent's side
                        if robot.alliance == Alliance.RED:
                            artifact_on_opp_side = artifact.x < cfg.field.MIDLINE_X
                        else:
                            artifact_on_opp_side = artifact.x > cfg.field.MIDLINE_X
                        
                        if artifact_on_opp_side:
                            # Only consider if it's safe AND valuable
                            if not is_crossing_safe_for_target(artifact.x, artifact.y):
                                continue
                            if not is_valuable_cross_target(artifact):
                                continue
                
                reachable_artifacts.append(artifact)
            
            # --- Determine nearby artifacts (within 40") ---
            nearby_artifacts = []
            for artifact in reachable_artifacts:
                dist = math.hypot(artifact.x - robot.x, artifact.y - robot.y)
                if dist < 40.0:
                    nearby_artifacts.append(artifact)
            
            # --- Determine preferred color for pattern matching ---
            expected_pattern = state.motif * 3
            next_idx = ramp.count()
            preferred_color = expected_pattern[next_idx] if next_idx < len(expected_pattern) else None
            
            # --- EXPERT: Check if correct color exists anywhere ---
            correct_color_exists = False
            if level == AILevel.EXPERT and preferred_color:
                for art in reachable_artifacts:
                    if art.color.value == preferred_color:
                        correct_color_exists = True
                        break
            
            # --- EXPERT: Smart GATE strategy ---
            gate_priority = False
            if level == AILevel.EXPERT and ramp.count() >= 5 and gate.is_closed:
                if pattern_match_rate < 0.35:
                    dist_to_gate = math.hypot(gate.x - robot.x, gate.y - robot.y)
                    if dist_to_gate < cfg.scoring.GATE_PUSH_RANGE * 1.5:
                        nav_x, nav_y = gate.x, gate.y
                        turn_x, turn_y = gate.x, gate.y
                        if dist_to_gate < cfg.scoring.GATE_PUSH_RANGE:
                            action[4] = 1.0
                        gate_priority = True
            
            if not gate_priority:
                # --- Decide: Should we shoot or keep collecting? ---
                should_shoot = False
                
                # EXPERT time-aware: shoot with anything if <20 sec left
                if level == AILevel.EXPERT and time_remaining < 20.0 and len(robot.artifacts_held) > 0:
                    should_shoot = True
                # Full load - definitely shoot
                elif len(robot.artifacts_held) >= 3:
                    should_shoot = True
                # Have artifacts but nothing nearby - shoot what we have
                elif len(robot.artifacts_held) > 0 and len(nearby_artifacts) == 0:
                    should_shoot = True
                # EXPERT: Have 2+ and no correct colors nearby - shoot rather than grab wrong color
                elif level == AILevel.EXPERT and len(robot.artifacts_held) >= 2:
                    correct_nearby = any(a.color.value == preferred_color for a in nearby_artifacts) if preferred_color else False
                    if not correct_nearby:
                        should_shoot = True
                # EXPERT score management: if winning big, be more conservative (shoot with 2)
                elif level == AILevel.EXPERT and len(robot.artifacts_held) >= 2 and score_diff > 15:
                    should_shoot = True
                
                shot_cache = simple_scripted_policy._shot_cache[cache_key]
                
                if should_shoot:
                    # --- SHOOTING MODE ---
                    legal_now = True if launch_legal_fn is None else bool(launch_legal_fn(robot))
                    dist_to_goal_now = _dist((robot.x, robot.y), goal_pos)
                    if legal_now and dist_to_goal_now < cfg.physics.LAUNCH_RANGE:
                        if _obstacle_penalty((robot.x, robot.y)) < 200.0:
                            nav_x, nav_y = robot.x, robot.y
                            turn_x, turn_y = goal_pos
                            aiming_at_goal = True

                    if not aiming_at_goal:
                        candidates = []
                        for seg_idx, pt in shot_cache["lines"]:
                            candidates.append(("line", seg_idx, pt))
                        for pt in shot_cache["top_zone"]:
                            candidates.append(("top_zone", None, pt))
                        for pt in shot_cache["bot_zone"]:
                            candidates.append(("bot_zone", None, pt))

                        candidates.sort(key=lambda c: _dist((robot.x, robot.y), c[2]))
                        if len(candidates) > 80:
                            candidates = candidates[:60] + candidates[-20:]

                        best_xy, best_score = None, float("inf")
                        for kind, seg_idx, xy in candidates:
                            if not _is_legal_candidate(xy):
                                continue

                            move_cost = _dist((robot.x, robot.y), xy)
                            shot_dist = _dist(xy, goal_pos)
                            shot_cost = 30.0 * (shot_dist / max(1e-6, cfg.physics.LAUNCH_RANGE))
                            obs_cost = _obstacle_penalty(xy)

                            bias = 0.0
                            if kind == "line" and seg_idx == own_depot_seg:
                                bias -= 10.0
                            if kind in ("top_zone", "bot_zone"):
                                bias -= 1.0

                            score = move_cost + shot_cost + obs_cost + bias
                            if score < best_score:
                                best_score = score
                                best_xy = xy

                        if best_xy is None:
                            if state.period == GamePeriod.AUTONOMOUS:
                                if robot.alliance == Alliance.RED: best_xy = (108.0, 72.0)
                                else: best_xy = (36.0, 72.0)
                            else:
                                best_xy = (72.0, 110.0)

                        nav_x, nav_y = best_xy
                        dist_to_spot = _dist((robot.x, robot.y), best_xy)
                        if dist_to_spot < 6.0:
                            turn_x, turn_y = goal_pos
                            aiming_at_goal = True
                        else:
                            turn_x, turn_y = best_xy

                else:
                    # --- ARTIFACT SEEKING MODE ---
                    nearest_artifact = None
                    min_dist = float("inf")

                    # Stickiness: keep a chosen target artifact for a bit to avoid thrashing
                    target_mem = mem.setdefault("targets", {})
                    if st.get("force_replan", 0):
                        target_mem.pop(key, None)
                        st["force_replan"] = 0

                    sticky = target_mem.get(key)
                    if sticky is not None and sticky.get("mode") == "seek":
                        cand = sticky.get("artifact")
                        if cand in reachable_artifacts:
                            # Respect EXPERT strict pattern enforcement if applicable
                            if not (level == AILevel.EXPERT and correct_color_exists and preferred_color and cand.color.value != preferred_color):
                                nearest_artifact = cand
                                min_dist = math.hypot(cand.x - robot.x, cand.y - robot.y)

                    for artifact in (reachable_artifacts if nearest_artifact is None else ()):
                        # EXPERT: Strict pattern enforcement
                        if level == AILevel.EXPERT and correct_color_exists and preferred_color:
                            if artifact.color.value != preferred_color:
                                continue
                        
                        dist = math.hypot(artifact.x - robot.x, artifact.y - robot.y)
                        
                        # Pattern preference
                        if preferred_color and artifact.color.value == preferred_color:
                            dist *= 0.7

                        if dist < min_dist:
                            min_dist = dist
                            nearest_artifact = artifact

                    # AFTER finding nearest, check if teammate is MUCH closer
                    if nearest_artifact is not None:
                        should_defer = False
                        for other in state.robots:
                            if other is robot or other.alliance != robot.alliance:
                                continue
                            if len(other.artifacts_held) >= 3:
                                continue  # Teammate is full, they won't grab it
                            
                            their_dist = math.hypot(nearest_artifact.x - other.x, nearest_artifact.y - other.y)
                            # Only defer if teammate is SIGNIFICANTLY closer (20+ inches)
                            if their_dist < min_dist - 20.0:
                                should_defer = True
                                break
                        
                        if should_defer:
                            # Find second-best artifact instead
                            for artifact in reachable_artifacts:
                                if artifact is nearest_artifact:
                                    continue
                                alt_dist = math.hypot(artifact.x - robot.x, artifact.y - robot.y)
                                
                                # Pattern preference
                                if preferred_color and artifact.color.value == preferred_color:
                                    alt_dist *= 0.7

                                if alt_dist < min_dist + 30.0:  # Accept if reasonably close
                                    nearest_artifact = artifact
                                    min_dist = alt_dist
                                    break  # Take first alternative

                    if nearest_artifact:
                        # EXPERT: Final safety check before committing to cross-midline target
                        if level == AILevel.EXPERT and state.period == GamePeriod.AUTONOMOUS:
                            if robot.alliance == Alliance.RED:
                                target_on_opp_side = nearest_artifact.x < cfg.field.MIDLINE_X
                            else:
                                target_on_opp_side = nearest_artifact.x > cfg.field.MIDLINE_X
                            
                            if target_on_opp_side:
                                # Re-check safety (opponents may have moved)
                                if not is_crossing_safe_for_target(nearest_artifact.x, nearest_artifact.y):
                                    # Abort - stay on own side
                                    nearest_artifact = None
                        
                        if nearest_artifact:
                            # Remember chosen target to reduce re-selection oscillations
                            mem.setdefault("targets", {})[key] = {"mode": "seek", "artifact": nearest_artifact}
                            nav_x, nav_y = nearest_artifact.x, nearest_artifact.y
                            turn_x, turn_y = nav_x, nav_y
                            if min_dist < cfg.physics.PICKUP_RANGE:
                                action[2] = 1.0
                    
                    if nearest_artifact is None:
                        # No valid artifacts - idle or strategic position
                        if state.period == GamePeriod.AUTONOMOUS:
                            if robot.alliance == Alliance.RED: nav_x, nav_y = 108.0, 72.0
                            else: nav_x, nav_y = 36.0, 72.0
                        else:
                            # EXPERT: Position near overflow zone
                            if level == AILevel.EXPERT:
                                if robot.alliance == Alliance.RED:
                                    nav_x, nav_y = 30.0, 20.0
                                else:
                                    nav_x, nav_y = 114.0, 20.0
                            else:
                                nav_x, nav_y = 72.0, 72.0
                        turn_x, turn_y = nav_x, nav_y

    # =========================================================
    # Movement controller: target vector + repulsion + stuck escape
    # =========================================================

    # --- 1) Base desired direction ---
    tgt_dx = nav_x - robot.x
    tgt_dy = nav_y - robot.y
    tgt_dist = math.hypot(tgt_dx, tgt_dy)

    if tgt_dist > 1e-6:
        ux, uy = tgt_dx / tgt_dist, tgt_dy / tgt_dist
    else:
        ux, uy = 0.0, 0.0

    # --- 2) Repulsion field (walls + robots + auto-midline safety) ---
    rx, ry = 0.0, 0.0

    # Walls
    margin = 8.0
    k_wall = 2.5
    if robot.x < margin: rx += (margin - robot.x) * k_wall
    if robot.x > cfg.field.FIELD_SIZE - margin: rx -= (robot.x - (cfg.field.FIELD_SIZE - margin)) * k_wall
    if robot.y < margin: ry += (margin - robot.y) * k_wall
    if robot.y > cfg.field.FIELD_SIZE - margin: ry -= (robot.y - (cfg.field.FIELD_SIZE - margin)) * k_wall

    # Other robots - REDUCED repulsion when holding artifacts (need to score!)
    k_bot_base = 6.0
    if len(robot.artifacts_held) >= 2:
        k_bot = k_bot_base * 0.4  # Much less avoidance when loaded
    elif len(robot.artifacts_held) == 1:
        k_bot = k_bot_base * 0.7
    else:
        k_bot = k_bot_base
    
    repel_r = 18.0
    for other in state.robots:
        if other is robot:
            continue
        dx = robot.x - other.x
        dy = robot.y - other.y
        d = math.hypot(dx, dy)
        if d < 1e-6:
            continue
        if d < repel_r:
            w = (repel_r - d) / repel_r
            rx += (dx / d) * (k_bot * w * w)
            ry += (dy / d) * (k_bot * w * w)

    # AUTO midline "push away"
    if state.period == GamePeriod.AUTONOMOUS:
        mid = cfg.field.MIDLINE_X
        safe = 10.0
        k_mid = 4.0
        if robot.alliance == Alliance.RED:
            if robot.x < mid + safe:
                rx += (mid + safe - robot.x) * k_mid
        else:
            if robot.x > mid - safe:
                rx -= (robot.x - (mid - safe)) * k_mid

    # Combine: target pull + repulsion
    pull = 30.0 if tgt_dist > 12.0 else (30.0 * (tgt_dist / 12.0))
    vx = ux * pull + rx
    vy = uy * pull + ry

    # --- 3) Stuck detection with IMPROVED escape ---
    moved = math.hypot(robot.x - st["last_x"], robot.y - st["last_y"])
    st["last_x"], st["last_y"] = robot.x, robot.y

    trying_to_move = (tgt_dist > 6.0)

    # Progress-to-target tracking: detect jams/oscillation even if the robot is "moving a bit"
    nav_changed = (abs(nav_x - st.get("nav_x", nav_x)) + abs(nav_y - st.get("nav_y", nav_y))) > 1.0
    if nav_changed:
        st["nav_x"], st["nav_y"] = nav_x, nav_y
        st["prev_tgt_dist"] = tgt_dist
        st["no_progress_steps"] = 0
    else:
        prev_d = st.get("prev_tgt_dist", None)
        if prev_d is None:
            st["prev_tgt_dist"] = tgt_dist
            st["no_progress_steps"] = 0
        else:
            if trying_to_move and st.get("escape_steps", 0) == 0:
                if tgt_dist < prev_d - 0.4:
                    st["no_progress_steps"] = 0
                else:
                    st["no_progress_steps"] = st.get("no_progress_steps", 0) + 1
            st["prev_tgt_dist"] = tgt_dist

    if trying_to_move and moved < 0.25:
        st["still_steps"] += 1
    else:
        st["still_steps"] = 0
        st["escape_steps"] = max(0, st["escape_steps"] - 1)

    # Trigger escape after no movement OR after prolonged lack of progress toward the target
    if (st["still_steps"] >= 8 or st.get("no_progress_steps", 0) >= 18) and st["escape_steps"] == 0:
        st["escape_steps"] = 20  # Longer escape duration
        st["still_steps"] = 0
        st["no_progress_steps"] = 0
        st["force_replan"] = 1
        
        # IMPROVED: Use perpendicular dodge direction (go AROUND obstacles)
        # Calculate perpendicular to the target direction
        if tgt_dist > 1e-6:
            perp_x, perp_y = -tgt_dy / tgt_dist, tgt_dx / tgt_dist  # 90 degrees to target
        else:
            perp_x, perp_y = 1.0, 0.0
        
        # Randomly pick left or right, with slight bias based on robot position
        # This helps prevent two robots picking the same escape direction
        bias = (robot.x + robot.y) % 2  # Deterministic per-robot bias
        if py_rng.random() < (0.5 + bias * 0.1):
            perp_x, perp_y = -perp_x, -perp_y
        
        st["escape_dir_x"] = perp_x
        st["escape_dir_y"] = perp_y
        st["escape_angle"] = math.atan2(perp_y, perp_x)

    # Apply escape: move perpendicular to go AROUND the obstacle
    if st["escape_steps"] > 0:
        # Phase 1 (first half): Move sideways (perpendicular dodge)
        # Phase 2 (second half): Resume toward target with offset
        if st["escape_steps"] > 10:
            # Sideways dodge
            escape_heading = st["escape_angle"]
            vx = math.cos(escape_heading) * 25.0
            vy = math.sin(escape_heading) * 25.0
        else:
            # Resume toward target but keep some lateral offset
            vx = ux * 20.0 + st.get("escape_dir_x", 0) * 10.0
            vy = uy * 20.0 + st.get("escape_dir_y", 0) * 10.0
        st["escape_steps"] -= 1

    # --- 4) Turning target ---
    if aiming_at_goal:
        face_x, face_y = goal_pos
    else:
        if (vx * vx + vy * vy) > 1e-6:
            face_x, face_y = robot.x + vx, robot.y + vy
        else:
            face_x, face_y = turn_x, turn_y

    angle_to_face = math.atan2(face_y - robot.y, face_x - robot.x)
    angle_diff = (angle_to_face - robot.angle + math.pi) % (2 * math.pi) - math.pi

    if abs(angle_diff) < 0.05:
        action[1] = 0.0
    else:
        action[1] = np.clip(angle_diff * 3.0, -1.0, 1.0)

    # --- 5) Forward speed control + Launch ---
    dist_to_goal = math.hypot(goal_pos[0] - robot.x, goal_pos[1] - robot.y)
    legal = True if launch_legal_fn is None else bool(launch_legal_fn(robot))

    shoot_ready = (
        aiming_at_goal and legal and
        dist_to_goal < cfg.physics.LAUNCH_RANGE and
        abs(angle_diff) < 0.35
    )

    if shoot_ready:
        action[0] = 0.0
        action[3] = 1.0
        # Select the best ball slot for pattern matching (SMART / EXPERT only).
        # BASIC fires whatever is held (slot 0 default).
        if level in (AILevel.SMART, AILevel.EXPERT) and robot.artifacts_held and state.motif:
            ramp_count = ramp.count()
            expected_full = state.motif * 3   # e.g. "PGP" → "PGPPGPPGP"
            if ramp_count < len(expected_full):
                needed = expected_full[ramp_count]  # 'P' or 'G'
                from src.decode_types import ArtifactColor
                best_slot = 0
                for slot_i, held_art in enumerate(robot.artifacts_held):
                    color_ok = (needed == "P") == (held_art.color == ArtifactColor.PURPLE)
                    if color_ok:
                        best_slot = slot_i
                        break  # first matching slot is best
                # Map slot index to action[5] continuous value:
                # slot 0 → -0.67 (centre of [-1,-0.33]),
                # slot 1 →  0.0  (centre of [-0.33,+0.33]),
                # slot 2 → +0.67 (centre of [+0.33,+1])
                _slot_to_a5 = [-0.67, 0.0, 0.67]
                action[5] = _slot_to_a5[min(best_slot, 2)]
    else:
        if aiming_at_goal:
            action[0] = 0.20 if abs(angle_diff) < 0.35 else 0.10
        else:
            turn_slow = max(0.0, 1.0 - (abs(angle_diff) / 1.6))
            base_speed = 1.0 if tgt_dist > 12.0 else (tgt_dist / 12.0)
            action[0] = np.clip(base_speed * turn_slow, 0.0, 1.0)

    # Gate push (keep existing logic)
    if ramp.count() >= 7:
        dist_to_gate = math.hypot(gate.x - robot.x, gate.y - robot.y)
        if dist_to_gate < cfg.scoring.GATE_PUSH_RANGE and gate.is_closed:
            action[4] = 1.0

    # Debug Data Export
    if debug_out is not None:
        if action[3] > 0.2:
            d_mode = "FIRE"
        elif st["escape_steps"] > 0:
            d_mode = "ESCAPE"  # NEW: Show when escaping
        elif action[4] > 0.5:
            d_mode = "GATE"
        elif aiming_at_goal:
            d_mode = "AIM"
        elif len(robot.artifacts_held) > 0:
            d_mode = "RETURN"
        else:
            d_mode = "SEEK"

        is_legal = launch_legal_fn(robot) if launch_legal_fn else False

        debug_out.update({
            "mode": d_mode,
            "target": (nav_x, nav_y),
            "heading_err": angle_diff,
            "speed": math.hypot(robot.velocity_x, robot.velocity_y),
            "launch_legal": is_legal,
            "held_colors": [a.color for a in robot.artifacts_held],
        })

    return action
