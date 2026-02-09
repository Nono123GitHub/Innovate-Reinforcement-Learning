from __future__ import annotations

# Allow running this module as a script:
#   python src/scripted_ai.py
# without breaking absolute imports like `from src...`.
if __name__ == "__main__":
    import os
    import sys
    DOJO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if DOJO_ROOT not in sys.path:
        sys.path.insert(0, DOJO_ROOT)

import math
import random
from typing import Tuple, Optional, List

import numpy as np

from src.decode_types import AILevel, Alliance, Config, GamePeriod, GameState, Robot

# ============================================================
# CONSTANTS - Avoid magic numbers, make tuning easier
# ============================================================
MAX_TRACKED_ROBOTS = 100  # Memory limit for stuck tracking
NEARBY_ARTIFACT_RADIUS = 40.0  # inches
PATTERN_PREFERENCE_FACTOR = 0.7  # Distance multiplier for preferred colors
TEAMMATE_DEFER_DISTANCE = 20.0  # Only defer if teammate is this much closer
ESCAPE_DURATION = 20  # steps
STILL_THRESHOLD = 0.25  # inches - movement below this is "stuck"
STILL_STEPS_TRIGGER = 8  # steps before escape triggers
NO_PROGRESS_TRIGGER = 18  # steps without progress before escape
WALL_MARGIN = 8.0  # inches from wall for repulsion
REPEL_RADIUS = 18.0  # robot-robot repulsion radius
ENDGAME_BASE_TIME = 12.0  # seconds before end to prioritize BASE
ENDGAME_SHOOT_TIME = 20.0  # seconds before end to shoot anything held
LEAVE_PRIORITY_TIME = 25.0  # During AUTO, prioritize leaving launch line


def _artifact_matches(a, b) -> bool:
    """Compare artifacts by position and color (not identity) for robustness."""
    if a is None or b is None:
        return False
    return (abs(a.x - b.x) < 0.1 and abs(a.y - b.y) < 0.1 and a.color == b.color)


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
    Multi-level rule-based policy with robustness improvements.
    
    Levels:
    - RANDOM: Random valid actions
    - BASIC: Simple greedy (1 ball, immediate shoot)
    - SMART: Pattern-aware, 3-ball collection, nearby check
    - EXPERT: Full strategic with endgame BASE priority, team coordination
    
    Improvements over original:
    - Fixed closure timing issues
    - Added memory limits to prevent leaks
    - Boundary-aware escape directions
    - AUTO leave priority
    - Team coordination for endgame
    - Time-aware decision making
    - Artifact comparison by value not identity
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
            0.0                      # gate
        ], dtype=np.float32)

    # ========================================
    # MEMORY MANAGEMENT (with size limits)
    # ========================================
    mem = None
    if isinstance(debug_out, dict):
        mem = debug_out.setdefault("__mem__", {})
    if mem is None:
        if not hasattr(simple_scripted_policy, "_mem"):
            simple_scripted_policy._mem = {}
        mem = simple_scripted_policy._mem

    stuck = mem.setdefault("stuck", {})
    key = (robot.alliance, robot.robot_id)

    # Memory limit to prevent leaks in long training runs
    if len(stuck) > MAX_TRACKED_ROBOTS:
        oldest_keys = list(stuck.keys())[:-MAX_TRACKED_ROBOTS // 2]
        for k in oldest_keys:
            del stuck[k]

    st = stuck.get(key)
    if st is None:
        st = {
            "last_x": robot.x, "last_y": robot.y, 
            "still_steps": 0, "escape_steps": 0, "escape_angle": 0.0,
            "nav_x": robot.x, "nav_y": robot.y, 
            "prev_tgt_dist": None, "no_progress_steps": 0, "force_replan": 0,
            "escape_dir_x": 0.0, "escape_dir_y": 0.0
        }
        stuck[key] = st

    # ========================================
    # SETUP: Goal position FIRST (before helpers that need it)
    # ========================================
    if robot.alliance == Alliance.RED:
        goal_pos = cfg.field.RED_GOAL_POS
        gate = state.red_gate
        ramp = state.red_ramp
        own_depot_seg = 5
        own_base_x = cfg.field.RED_BASE_X
        own_base_y = cfg.field.RED_BASE_Y
        # Derive positions from config instead of hardcoding
        own_depot_corner = (cfg.field.RED_DEPOT_RECT[0] + cfg.field.RED_DEPOT_RECT[2] - 12.0,
                           cfg.field.RED_DEPOT_RECT[1] + cfg.field.RED_DEPOT_RECT[3] - 12.0)
        own_side_center = (cfg.field.MIDLINE_X + 36.0, cfg.field.FIELD_SIZE / 2)
        overflow_zone = (cfg.field.BLUE_BASE_X[0] + 6.0, cfg.field.BLUE_BASE_Y[0] - 4.0)
    else:
        goal_pos = cfg.field.BLUE_GOAL_POS
        gate = state.blue_gate
        ramp = state.blue_ramp
        own_depot_seg = 4
        own_base_x = cfg.field.BLUE_BASE_X
        own_base_y = cfg.field.BLUE_BASE_Y
        own_depot_corner = (cfg.field.BLUE_DEPOT_RECT[0] + 12.0,
                           cfg.field.BLUE_DEPOT_RECT[1] + cfg.field.BLUE_DEPOT_RECT[3] - 12.0)
        own_side_center = (cfg.field.MIDLINE_X - 36.0, cfg.field.FIELD_SIZE / 2)
        overflow_zone = (cfg.field.RED_BASE_X[1] - 6.0, cfg.field.RED_BASE_Y[0] - 4.0)

    # ========================================
    # COMMON SETUP (for BASIC, SMART, EXPERT)
    # ========================================
    action = np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    aiming_at_goal = False
    nav_x, nav_y = robot.x, robot.y
    turn_x, turn_y = robot.x, robot.y

    # ========================================
    # LOCAL HELPERS (goal_pos is now defined)
    # ========================================
    def _dist(a: Tuple[float, float], b: Tuple[float, float]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def _point_to_segment_distance(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
        abx, aby = bx - ax, by - ay
        apx, apy = px - ax, py - ay
        denom = abx * abx + aby * aby
        if denom <= 1e-9:
            return math.hypot(px - ax, py - ay)
        t = (apx * abx + apy * aby) / denom
        t = max(0.0, min(1.0, t))
        cx, cy = ax + t * abx, ay + t * aby
        return math.hypot(px - cx, py - cy)

    def _obstacle_penalty(spot: Tuple[float, float], goal: Tuple[float, float]) -> float:
        """Calculate penalty for shooting from a spot. Now takes goal as parameter."""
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

        gx, gy = goal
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
        
        # 2. AUTO Boundary Check
        if state.period == GamePeriod.AUTONOMOUS:
            buffer = 8.0
            if robot.alliance == Alliance.RED and xy[0] < (cfg.field.MIDLINE_X + buffer):
                return False
            if robot.alliance == Alliance.BLUE and xy[0] > (cfg.field.MIDLINE_X - buffer):
                return False
                
        return True

    def _get_teammate() -> Optional[Robot]:
        """Find our teammate robot."""
        for other in state.robots:
            if other.alliance == robot.alliance and other is not robot:
                return other
        return None

    def _is_in_base(r: Robot, base_x: Tuple[float, float], base_y: Tuple[float, float]) -> bool:
        """Check if robot is fully within base zone."""
        half_side = cfg.field.ROBOT_SIDE / 2
        return (base_x[0] <= r.x - half_side and r.x + half_side <= base_x[1] and
                base_y[0] <= r.y - half_side and r.y + half_side <= base_y[1])

    # ========================================
    # CANDIDATE SHOOTING POINTS CACHE
    # ========================================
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

    # ========================================
    # TIME CALCULATIONS
    # ========================================
    total_match_time = cfg.physics.AUTO_TIME + cfg.physics.TRANSITION_TIME + cfg.physics.TELEOP_TIME
    time_remaining = total_match_time - state.time_elapsed
    auto_time_remaining = cfg.physics.AUTO_TIME - state.time_elapsed if state.period == GamePeriod.AUTONOMOUS else 0.0

    # ========================================
    # INITIALIZE VARIABLES FOR SMART/EXPERT (robustness fix)
    # ========================================
    score_diff = 0
    pattern_match_rate = 0.0
    correct_color_exists = False

    # --------------------------------------------------------
    # AUTO LEAVE PRIORITY (NEW - guaranteed 3 points)
    # --------------------------------------------------------
    if (state.period == GamePeriod.AUTONOMOUS and 
        level in (AILevel.SMART, AILevel.EXPERT) and
        robot.started_on_launch_line and 
        not robot.leave_earned and
        auto_time_remaining > LEAVE_PRIORITY_TIME):
        # Prioritize getting off the launch line first
        if robot.alliance == Alliance.RED:
            leave_target_x = robot.x + 24.0  # Move into field
        else:
            leave_target_x = robot.x - 24.0
        nav_x, nav_y = leave_target_x, robot.y
        turn_x, turn_y = nav_x, nav_y
        # Don't skip other logic - this just sets initial target
    
    # --------------------------------------------------------
    # EXPERT: Endgame BASE priority with TEAM COORDINATION
    # --------------------------------------------------------
    elif level == AILevel.EXPERT and state.period == GamePeriod.TELEOPERATED and time_remaining < ENDGAME_BASE_TIME:
        # ENDGAME: Go to BASE zone with team coordination!
        base_center_x = (own_base_x[0] + own_base_x[1]) / 2
        base_center_y = (own_base_y[0] + own_base_y[1]) / 2
        
        # Team coordination: offset positions so both robots fit
        teammate = _get_teammate()
        if teammate is not None:
            teammate_in_base = _is_in_base(teammate, own_base_x, own_base_y)
            robot_in_base = _is_in_base(robot, own_base_x, own_base_y)
            
            # If teammate is heading to base or in base, offset our position
            if teammate_in_base or _dist((teammate.x, teammate.y), (base_center_x, base_center_y)) < 20.0:
                # Position on opposite side of base from teammate
                base_width = own_base_x[1] - own_base_x[0]
                offset = base_width / 4
                if teammate.x < base_center_x:
                    nav_x = base_center_x + offset  # Go to right side
                else:
                    nav_x = base_center_x - offset  # Go to left side
                nav_y = base_center_y
            else:
                nav_x, nav_y = base_center_x, base_center_y
        else:
            nav_x, nav_y = base_center_x, base_center_y
        
        turn_x, turn_y = nav_x, nav_y
        
        # Still try to shoot if we're holding and in range (opportunistic)
        if len(robot.artifacts_held) > 0:
            legal = launch_legal_fn(robot) if launch_legal_fn else True
            dist_to_goal = _dist((robot.x, robot.y), goal_pos)
            if legal and dist_to_goal < cfg.physics.LAUNCH_RANGE:
                turn_x, turn_y = goal_pos
                aiming_at_goal = True
    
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
                # Go to shooting spot (derived from config)
                nav_x, nav_y = own_depot_corner
                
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
                # Bounds check before pickup
                if min_dist < cfg.physics.PICKUP_RANGE and len(robot.artifacts_held) < cfg.scoring.MAX_ARTIFACTS_HELD:
                    action[2] = 1.0
            else:
                nav_x, nav_y = cfg.field.FIELD_SIZE / 2, cfg.field.FIELD_SIZE / 2
                turn_x, turn_y = nav_x, nav_y
    
    # --------------------------------------------------------
    # SMART/EXPERT PICKUP LOGIC
    # --------------------------------------------------------
    elif level in (AILevel.SMART, AILevel.EXPERT):
        
        # --- Calculate strategic context ---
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
            own_side_x = cfg.field.MIDLINE_X + 20.0
        else:
            on_opponent_side = robot.x > cfg.field.MIDLINE_X
            own_side_x = cfg.field.MIDLINE_X - 20.0
        
        # --- EXPERT AUTO: Check for nearby opponents (retreat trigger) ---
        must_retreat = False
        if level == AILevel.EXPERT and state.period == GamePeriod.AUTONOMOUS and on_opponent_side:
            for opp in state.robots:
                if opp.alliance != robot.alliance:
                    dist_to_opp = math.hypot(robot.x - opp.x, robot.y - opp.y)
                    if dist_to_opp < 20.0:
                        must_retreat = True
                        break
        
        if must_retreat:
            nav_x, nav_y = own_side_x, robot.y
            turn_x, turn_y = own_side_x, robot.y
        
        else:
            # --- Helper: Check if crossing midline for a target is safe ---
            def is_crossing_safe_for_target(target_x, target_y):
                if state.period != GamePeriod.AUTONOMOUS:
                    return True
                
                if robot.alliance == Alliance.RED:
                    target_on_opp_side = target_x < cfg.field.MIDLINE_X
                else:
                    target_on_opp_side = target_x > cfg.field.MIDLINE_X
                
                if not target_on_opp_side:
                    return True
                
                for opp in state.robots:
                    if opp.alliance != robot.alliance:
                        if opp.alliance == Alliance.RED:
                            opp_on_own_side = opp.x > cfg.field.MIDLINE_X
                        else:
                            opp_on_own_side = opp.x < cfg.field.MIDLINE_X
                        
                        if opp_on_own_side:
                            dist_opp_to_target = math.hypot(opp.x - target_x, opp.y - target_y)
                            dist_opp_from_mid = abs(opp.x - cfg.field.MIDLINE_X)
                            
                            if dist_opp_to_target < 30.0:
                                return False
                            if dist_opp_from_mid < 24.0 and dist_opp_to_target < 48.0:
                                return False
                
                return True
            
            # --- Helper: Check if artifact is valuable for crossing ---
            def is_valuable_cross_target(artifact):
                expected_pattern = state.motif * 3
                next_idx = ramp.count()
                preferred_color = expected_pattern[next_idx] if next_idx < len(expected_pattern) else None
                
                if preferred_color and artifact.color.value == preferred_color:
                    return True
                
                dist_from_mid = abs(artifact.x - cfg.field.MIDLINE_X)
                if dist_from_mid < 12.0:
                    return True
                
                return False
            
            # --- Build list of reachable artifacts ---
            reachable_artifacts = []
            for artifact in state.artifacts:
                if not (0 <= artifact.x <= cfg.field.FIELD_SIZE and 0 <= artifact.y <= cfg.field.FIELD_SIZE):
                    continue
                
                if state.period == GamePeriod.AUTONOMOUS:
                    if artifact.pre_staged and artifact.side != robot.alliance:
                        continue
                    
                    if level == AILevel.SMART:
                        if robot.alliance == Alliance.RED and artifact.x < cfg.field.MIDLINE_X:
                            continue
                        if robot.alliance == Alliance.BLUE and artifact.x > cfg.field.MIDLINE_X:
                            continue
                    
                    if level == AILevel.EXPERT:
                        if robot.alliance == Alliance.RED:
                            artifact_on_opp_side = artifact.x < cfg.field.MIDLINE_X
                        else:
                            artifact_on_opp_side = artifact.x > cfg.field.MIDLINE_X
                        
                        if artifact_on_opp_side:
                            if not is_crossing_safe_for_target(artifact.x, artifact.y):
                                continue
                            if not is_valuable_cross_target(artifact):
                                continue
                
                reachable_artifacts.append(artifact)
            
            # --- Determine nearby artifacts ---
            nearby_artifacts = []
            for artifact in reachable_artifacts:
                dist = math.hypot(artifact.x - robot.x, artifact.y - robot.y)
                if dist < NEARBY_ARTIFACT_RADIUS:
                    nearby_artifacts.append(artifact)
            
            # --- Determine preferred color for pattern matching ---
            expected_pattern = state.motif * 3
            next_idx = ramp.count()
            preferred_color = expected_pattern[next_idx] if next_idx < len(expected_pattern) else None
            
            # --- Check if correct color exists anywhere ---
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
                
                # Time-aware shooting decisions
                time_per_cycle = 8.0  # Approximate seconds per collect-and-score cycle
                remaining_cycles = time_remaining / time_per_cycle
                
                # EXPERT time-aware: shoot with anything if low time
                if level == AILevel.EXPERT and time_remaining < ENDGAME_SHOOT_TIME and len(robot.artifacts_held) > 0:
                    should_shoot = True
                # Full load - definitely shoot
                elif len(robot.artifacts_held) >= cfg.scoring.MAX_ARTIFACTS_HELD:
                    should_shoot = True
                # Have artifacts but nothing nearby - shoot what we have
                elif len(robot.artifacts_held) > 0 and len(nearby_artifacts) == 0:
                    should_shoot = True
                # If only ~1 cycle left, shoot with anything
                elif len(robot.artifacts_held) > 0 and remaining_cycles < 1.5:
                    should_shoot = True
                # EXPERT: Have 2+ and no correct colors nearby
                elif level == AILevel.EXPERT and len(robot.artifacts_held) >= 2:
                    correct_nearby = any(a.color.value == preferred_color for a in nearby_artifacts) if preferred_color else False
                    if not correct_nearby:
                        should_shoot = True
                # EXPERT score management: if winning big, be conservative
                elif level == AILevel.EXPERT and len(robot.artifacts_held) >= 2 and score_diff > 15:
                    should_shoot = True
                
                shot_cache = simple_scripted_policy._shot_cache[cache_key]
                
                if should_shoot:
                    # --- SHOOTING MODE ---
                    legal_now = True if launch_legal_fn is None else bool(launch_legal_fn(robot))
                    dist_to_goal_now = _dist((robot.x, robot.y), goal_pos)
                    if legal_now and dist_to_goal_now < cfg.physics.LAUNCH_RANGE:
                        if _obstacle_penalty((robot.x, robot.y), goal_pos) < 200.0:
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
                            # Fixed: use 1.0 minimum instead of 1e-6
                            shot_cost = 30.0 * (shot_dist / max(1.0, cfg.physics.LAUNCH_RANGE))
                            obs_cost = _obstacle_penalty(xy, goal_pos)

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
                                best_xy = own_side_center
                            else:
                                best_xy = (cfg.field.FIELD_SIZE / 2, cfg.field.FIELD_SIZE * 0.75)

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

                    # Stickiness: keep chosen target to avoid thrashing
                    target_mem = mem.setdefault("targets", {})
                    if st.get("force_replan", 0):
                        target_mem.pop(key, None)
                        st["force_replan"] = 0

                    sticky = target_mem.get(key)
                    if sticky is not None and sticky.get("mode") == "seek":
                        cand = sticky.get("artifact")
                        # Use position comparison instead of identity
                        cand_still_valid = any(_artifact_matches(cand, a) for a in reachable_artifacts)
                        if cand_still_valid:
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
                            dist *= PATTERN_PREFERENCE_FACTOR

                        if dist < min_dist:
                            min_dist = dist
                            nearest_artifact = artifact

                    # Check if teammate is much closer
                    if nearest_artifact is not None:
                        should_defer = False
                        for other in state.robots:
                            if other is robot or other.alliance != robot.alliance:
                                continue
                            if len(other.artifacts_held) >= cfg.scoring.MAX_ARTIFACTS_HELD:
                                continue
                            
                            their_dist = math.hypot(nearest_artifact.x - other.x, nearest_artifact.y - other.y)
                            if their_dist < min_dist - TEAMMATE_DEFER_DISTANCE:
                                should_defer = True
                                break
                        
                        if should_defer:
                            # Find second-best artifact
                            for artifact in reachable_artifacts:
                                if _artifact_matches(artifact, nearest_artifact):
                                    continue
                                alt_dist = math.hypot(artifact.x - robot.x, artifact.y - robot.y)
                                
                                if preferred_color and artifact.color.value == preferred_color:
                                    alt_dist *= PATTERN_PREFERENCE_FACTOR

                                if alt_dist < min_dist + 30.0:
                                    nearest_artifact = artifact
                                    min_dist = alt_dist
                                    break

                    if nearest_artifact:
                        # EXPERT: Final safety check for cross-midline
                        if level == AILevel.EXPERT and state.period == GamePeriod.AUTONOMOUS:
                            if robot.alliance == Alliance.RED:
                                target_on_opp_side = nearest_artifact.x < cfg.field.MIDLINE_X
                            else:
                                target_on_opp_side = nearest_artifact.x > cfg.field.MIDLINE_X
                            
                            if target_on_opp_side:
                                if not is_crossing_safe_for_target(nearest_artifact.x, nearest_artifact.y):
                                    nearest_artifact = None
                        
                        if nearest_artifact:
                            mem.setdefault("targets", {})[key] = {"mode": "seek", "artifact": nearest_artifact}
                            nav_x, nav_y = nearest_artifact.x, nearest_artifact.y
                            turn_x, turn_y = nav_x, nav_y
                            # Bounds check before pickup
                            if min_dist < cfg.physics.PICKUP_RANGE and len(robot.artifacts_held) < cfg.scoring.MAX_ARTIFACTS_HELD:
                                action[2] = 1.0
                    
                    if nearest_artifact is None:
                        # No valid artifacts - strategic positioning
                        if state.period == GamePeriod.AUTONOMOUS:
                            nav_x, nav_y = own_side_center
                        else:
                            if level == AILevel.EXPERT:
                                nav_x, nav_y = overflow_zone
                            else:
                                nav_x, nav_y = cfg.field.FIELD_SIZE / 2, cfg.field.FIELD_SIZE / 2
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
    k_wall = 2.5
    if robot.x < WALL_MARGIN: 
        rx += (WALL_MARGIN - robot.x) * k_wall
    if robot.x > cfg.field.FIELD_SIZE - WALL_MARGIN: 
        rx -= (robot.x - (cfg.field.FIELD_SIZE - WALL_MARGIN)) * k_wall
    if robot.y < WALL_MARGIN: 
        ry += (WALL_MARGIN - robot.y) * k_wall
    if robot.y > cfg.field.FIELD_SIZE - WALL_MARGIN: 
        ry -= (robot.y - (cfg.field.FIELD_SIZE - WALL_MARGIN)) * k_wall

    # Other robots - REDUCED repulsion when holding artifacts
    k_bot_base = 6.0
    if len(robot.artifacts_held) >= 2:
        k_bot = k_bot_base * 0.4
    elif len(robot.artifacts_held) == 1:
        k_bot = k_bot_base * 0.7
    else:
        k_bot = k_bot_base
    
    for other in state.robots:
        if other is robot:
            continue
        dx = robot.x - other.x
        dy = robot.y - other.y
        d = math.hypot(dx, dy)
        if d < 1e-6:
            continue
        if d < REPEL_RADIUS:
            w = (REPEL_RADIUS - d) / REPEL_RADIUS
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

    # --- 3) Stuck detection with BOUNDARY-AWARE escape ---
    moved = math.hypot(robot.x - st["last_x"], robot.y - st["last_y"])
    st["last_x"], st["last_y"] = robot.x, robot.y

    trying_to_move = (tgt_dist > 6.0)

    # Progress-to-target tracking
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

    if trying_to_move and moved < STILL_THRESHOLD:
        st["still_steps"] += 1
    else:
        st["still_steps"] = 0
        st["escape_steps"] = max(0, st["escape_steps"] - 1)

    # Trigger escape
    if (st["still_steps"] >= STILL_STEPS_TRIGGER or st.get("no_progress_steps", 0) >= NO_PROGRESS_TRIGGER) and st["escape_steps"] == 0:
        st["escape_steps"] = ESCAPE_DURATION
        st["still_steps"] = 0
        st["no_progress_steps"] = 0
        st["force_replan"] = 1
        
        # Calculate perpendicular escape direction
        if tgt_dist > 1e-6:
            perp_x, perp_y = -tgt_dy / tgt_dist, tgt_dx / tgt_dist
        else:
            perp_x, perp_y = 1.0, 0.0
        
        # Randomly pick left or right
        bias = (robot.x + robot.y) % 2
        if py_rng.random() < (0.5 + bias * 0.1):
            perp_x, perp_y = -perp_x, -perp_y
        
        # BOUNDARY AWARENESS: Check if escape direction is valid
        escape_dist = 20.0
        escape_target_x = robot.x + perp_x * escape_dist
        escape_target_y = robot.y + perp_y * escape_dist
        
        # Flip if escape would go out of bounds
        if escape_target_x < WALL_MARGIN or escape_target_x > cfg.field.FIELD_SIZE - WALL_MARGIN:
            perp_x = -perp_x
        if escape_target_y < WALL_MARGIN or escape_target_y > cfg.field.FIELD_SIZE - WALL_MARGIN:
            perp_y = -perp_y
        
        # Flip if escape would cross midline during AUTO
        if state.period == GamePeriod.AUTONOMOUS:
            new_escape_x = robot.x + perp_x * escape_dist
            if robot.alliance == Alliance.RED and new_escape_x < cfg.field.MIDLINE_X + 10:
                perp_x = abs(perp_x)  # Force escape toward own side (positive X for RED)
            elif robot.alliance == Alliance.BLUE and new_escape_x > cfg.field.MIDLINE_X - 10:
                perp_x = -abs(perp_x)  # Force escape toward own side (negative X for BLUE)
        
        st["escape_dir_x"] = perp_x
        st["escape_dir_y"] = perp_y
        st["escape_angle"] = math.atan2(perp_y, perp_x)

    # Apply escape
    if st["escape_steps"] > 0:
        if st["escape_steps"] > ESCAPE_DURATION // 2:
            # Sideways dodge
            escape_heading = st["escape_angle"]
            vx = math.cos(escape_heading) * 25.0
            vy = math.sin(escape_heading) * 25.0
        else:
            # Resume toward target with offset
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
    else:
        if aiming_at_goal:
            action[0] = 0.20 if abs(angle_diff) < 0.35 else 0.10
        else:
            turn_slow = max(0.0, 1.0 - (abs(angle_diff) / 1.6))
            base_speed = 1.0 if tgt_dist > 12.0 else (tgt_dist / 12.0)
            action[0] = np.clip(base_speed * turn_slow, 0.0, 1.0)

    # --- 6) Gate push ---
    if ramp.count() >= 7:
        dist_to_gate = math.hypot(gate.x - robot.x, gate.y - robot.y)
        if dist_to_gate < cfg.scoring.GATE_PUSH_RANGE and gate.is_closed:
            action[4] = 1.0

    # --- 7) Debug Data Export ---
    if debug_out is not None:
        if action[3] > 0.5:
            d_mode = "FIRE"
        elif st["escape_steps"] > 0:
            d_mode = "ESCAPE"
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
            "time_remaining": time_remaining,
            "pattern_match_rate": pattern_match_rate if level == AILevel.EXPERT else 0.0,
        })

    return action