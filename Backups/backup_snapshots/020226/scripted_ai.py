from __future__ import annotations

# Allow running this module as a script:
#   python src/scripted_ai.py
# without breaking absolute imports like `from src...`.
if __name__ == "__main__" and __package__ is None:
    import os
    import sys

    DOJO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if DOJO_ROOT not in sys.path:
        sys.path.insert(0, DOJO_ROOT)

import math
import random
from typing import Any, Dict, Optional, Tuple

import numpy as np

from src.decode_types import AILevel, Alliance, Config, GameState, Robot


def simple_scripted_policy(
    robot: Robot,
    state: GameState,
    cfg: Config,
    level: AILevel = AILevel.SMART,
    launch_legal_fn=None,
    launch_legal_at_fn=None,
    debug_out=None,
) -> np.ndarray:
    """
    Scripted NPC policy.

    This version is compatible with your current decode_types + robotzoo_3_7:
    - Does NOT use robot.drive_cmd (it doesn't exist)
    - Does NOT use cfg.field.RED_LAUNCH_ZONE / BLUE_LAUNCH_ZONE (they don't exist)
    - Accepts debug_out=... (robotzoo passes this)
    - Uses launch_legal_fn / launch_legal_at_fn if provided by env
    """

    # Action vector: [drive, turn, pickup, shoot, gate]
    action = np.zeros(5, dtype=np.float32)

    # ---------------------------
    # RNG (prefer per-env RNG)
    # ---------------------------
    rng = None
    if isinstance(debug_out, dict):
        rng = debug_out.get("__py_rng", None)
    if rng is None:
        rng = random

    # ------------------------------------------------------------
    # BASIC: random-ish jiggle (very weak)
    # ------------------------------------------------------------
    if level == AILevel.BASIC:
        action[0] = float(np.clip(np.random.normal(0.05, 0.10), -0.2, 0.2))
        action[1] = float(np.clip(np.random.normal(0.0, 0.50), -1.0, 1.0))
        action[2] = 1.0 if rng.random() < 0.03 else 0.0
        action[3] = 1.0 if rng.random() < 0.01 else 0.0
        action[4] = 1.0 if rng.random() < 0.02 else 0.0
        return action

    # ------------------------------------------------------------
    # SMART/EXPERT
    # ------------------------------------------------------------

    # ---------
    # Helpers
    # ---------
    def wrap_pi(a: float) -> float:
        return (a + math.pi) % (2 * math.pi) - math.pi

    def dist(ax: float, ay: float, bx: float, by: float) -> float:
        return math.hypot(bx - ax, by - ay)

    def clamp(x: float, lo: float, hi: float) -> float:
        return lo if x < lo else hi if x > hi else x

    def nearest_point_on_segment(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> Tuple[float, float, float]:
        # returns (nx, ny, t) where t in [0,1]
        vx, vy = (x2 - x1), (y2 - y1)
        denom = vx * vx + vy * vy
        if denom <= 1e-9:
            return x1, y1, 0.0
        t = ((px - x1) * vx + (py - y1) * vy) / denom
        t = clamp(t, 0.0, 1.0)
        nx = x1 + t * vx
        ny = y1 + t * vy
        return nx, ny, t

    # ---------------------------
    # State / field constants
    # ---------------------------
    fs = float(cfg.field.FIELD_SIZE)
    mid = float(cfg.field.MIDLINE_X)

    # Launch geometry (exists in your field config)
    launch_segments = getattr(cfg.field, "LAUNCH_LINE_SEGMENTS", ())

    # ---------------------------
    # Persistent per-robot memory
    # ---------------------------
    mem: Dict[int, Dict[str, Any]] = getattr(simple_scripted_policy, "_mem", None)
    if mem is None:
        mem = {}
        setattr(simple_scripted_policy, "_mem", mem)

    rid = id(robot)
    last = mem.get(rid)
    if last is None:
        last = {
            "x": float(robot.x),
            "y": float(robot.y),
            "attempted": False,
            "still_steps": 0,
            "no_progress_steps": 0,
            "escape_steps": 0,
            "escape_vx": 0.0,
            "escape_vy": 0.0,
        }
        mem[rid] = last

    # ---------------------------
    # Stuck detection (uses last-step "attempted")
    # ---------------------------
    moved = dist(float(robot.x), float(robot.y), float(last["x"]), float(last["y"]))
    last["x"], last["y"] = float(robot.x), float(robot.y)

    attempted_prev = bool(last.get("attempted", False))

    if attempted_prev and moved < 0.25:
        last["still_steps"] += 1
    else:
        last["still_steps"] = max(0, int(last["still_steps"]) - 1)

    if attempted_prev and moved < 0.10:
        last["no_progress_steps"] += 1
    else:
        last["no_progress_steps"] = max(0, int(last["no_progress_steps"]) - 1)

    # Escape mode if stuck-ish long enough
    if int(last["escape_steps"]) <= 0:
        if int(last["still_steps"]) >= 8 or int(last["no_progress_steps"]) >= 18:
            last["escape_steps"] = 20
            ang = float(robot.angle) + float(rng.uniform(-math.pi, math.pi))
            last["escape_vx"] = float(math.cos(ang))
            last["escape_vy"] = float(math.sin(ang))
            last["still_steps"] = 0
            last["no_progress_steps"] = 0

    # ---------------------------
    # Alliances / goals
    # ---------------------------
    our_all = robot.alliance
    goal_pos = cfg.field.RED_GOAL_POS if our_all == Alliance.RED else cfg.field.BLUE_GOAL_POS

    artifacts = state.artifacts
    robots = state.robots

    def in_bounds(x: float, y: float) -> bool:
        return 0.0 <= x <= fs and 0.0 <= y <= fs

    def opp_side(alliance: Alliance, x: float) -> bool:
        # "Opp side" means crossing the midline into the opponent half
        if alliance == Alliance.RED:
            return x < mid
        return x > mid

    # ---------------------------
    # Launch legality checks (NO launch rectangles)
    # ---------------------------
    def launch_legal_here(x: float, y: float) -> bool:
        # Prefer env callback
        if launch_legal_at_fn is not None:
            try:
                return bool(launch_legal_at_fn(float(x), float(y), robot_side=float(getattr(cfg.field, "ROBOT_SIDE", 18.0))))
            except TypeError:
                # older signature
                try:
                    return bool(launch_legal_at_fn(float(x), float(y)))
                except Exception:
                    pass
            except Exception:
                pass

        # Fallback: near launch-line segments
        best = float("inf")
        for (p1, p2) in launch_segments:
            nx, ny, _ = nearest_point_on_segment(
                float(x), float(y),
                float(p1[0]), float(p1[1]),
                float(p2[0]), float(p2[1]),
            )
            best = min(best, dist(float(x), float(y), float(nx), float(ny)))
        return best < 6.0

    def nearest_launch_point(px: float, py: float) -> Tuple[float, float]:
        # Nearest point on any launch-line segment
        best_xy = (float(goal_pos[0]), float(goal_pos[1]))
        best_d = float("inf")
        for (p1, p2) in launch_segments:
            nx, ny, _ = nearest_point_on_segment(
                float(px), float(py),
                float(p1[0]), float(p1[1]),
                float(p2[0]), float(p2[1]),
            )
            d = dist(float(px), float(py), float(nx), float(ny))
            if d < best_d:
                best_d = d
                best_xy = (float(nx), float(ny))
        return best_xy

    # ---------------------------
    # Target selection
    # ---------------------------
    def choose_target_artifact() -> Optional[Tuple[float, float]]:
        best = None
        best_d = 1e9

        for a in artifacts:
            ax, ay = float(a.x), float(a.y)
            if not in_bounds(ax, ay):
                continue

            # Soft avoid opponent side unless EXPERT
            if opp_side(our_all, ax) and level != AILevel.EXPERT:
                continue

            d = dist(float(robot.x), float(robot.y), ax, ay)
            if d < best_d:
                best_d = d
                best = (ax, ay)

        return best

    # ---------------------------
    # Steering (target + repulsions)
    # ---------------------------
    def compute_steer(target_xy: Tuple[float, float]) -> Tuple[float, float]:
        tx, ty = float(target_xy[0]), float(target_xy[1])
        dx = tx - float(robot.x)
        dy = ty - float(robot.y)
        d = math.hypot(dx, dy)

        if d < 1e-6:
            vx, vy = 0.0, 0.0
        else:
            vx, vy = dx / d, dy / d

        # Wall repulsion
        margin = 8.0
        k_wall = 2.5
        rx, ry = float(robot.x), float(robot.y)

        if rx < margin:
            vx += k_wall * (margin - rx) / margin
        if rx > fs - margin:
            vx -= k_wall * (rx - (fs - margin)) / margin
        if ry < margin:
            vy += k_wall * (margin - ry) / margin
        if ry > fs - margin:
            vy -= k_wall * (ry - (fs - margin)) / margin

        # Midline repulsion if on opponent side (non-expert)
        if level != AILevel.EXPERT and opp_side(our_all, rx):
            k_mid = 4.0
            safe = 10.0
            s = max(0.0, (safe - abs(rx - mid)) / safe)
            if our_all == Alliance.RED:
                vx += k_mid * s
            else:
                vx -= k_mid * s

        # Robot repulsion (avoid collisions)
        repel_r = 18.0
        k_bot_base = 6.0
        for r2 in robots:
            if r2 is robot:
                continue
            dd = dist(float(robot.x), float(robot.y), float(r2.x), float(r2.y))
            if dd < 1e-6:
                continue
            if dd < repel_r:
                k = k_bot_base * (1.2 if r2.alliance != our_all else 0.6)
                push = (repel_r - dd) / repel_r
                vx -= k * push * (float(r2.x) - float(robot.x)) / dd
                vy -= k * push * (float(r2.y) - float(robot.y)) / dd

        mag = math.hypot(vx, vy)
        if mag > 1e-6:
            vx /= mag
            vy /= mag
        return vx, vy

    # ---------------------------
    # Gate (optional)
    # ---------------------------
    want_gate = 0.0
    match_time = float(getattr(getattr(cfg, "game", None), "MATCH_TIME", 0.0))
    if match_time <= 0.0:
        # conservative fallback
        match_time = float(getattr(getattr(cfg, "physics", None), "AUTO_TIME", 30.0)) + 15.0

    time_elapsed = float(getattr(state, "time_elapsed", 0.0))
    time_remaining = max(0.0, match_time - time_elapsed)

    if level == AILevel.EXPERT and time_remaining < 12.0:
        try:
            gx, gy = cfg.field.RED_GATE_POS if our_all == Alliance.RED else cfg.field.BLUE_GATE_POS
            if dist(float(robot.x), float(robot.y), float(gx), float(gy)) < 18.0:
                want_gate = 1.0
        except Exception:
            want_gate = 0.0

    # ---------------------------
    # Main decision
    # ---------------------------
    held = int(len(robot.artifacts_held))
    aiming_at_goal = False

    if held >= 3:
        aiming_at_goal = True
        target = nearest_launch_point(float(robot.x), float(robot.y))
    else:
        target = choose_target_artifact()
        if target is None:
            # fallback: drift toward center of our side
            cx = mid + (fs * 0.25 if our_all == Alliance.RED else -fs * 0.25)
            cy = fs * 0.5
            target = (float(cx), float(cy))

    # Escape override
    if int(last["escape_steps"]) > 0:
        last["escape_steps"] = int(last["escape_steps"]) - 1
        vx, vy = float(last["escape_vx"]), float(last["escape_vy"])
        base_speed = 0.70
    else:
        vx, vy = compute_steer(target)
        base_speed = 0.85

    # Face logic
    if aiming_at_goal:
        face_x, face_y = float(goal_pos[0]), float(goal_pos[1])
    else:
        if (vx * vx + vy * vy) > 1e-6:
            face_x, face_y = float(robot.x) + vx, float(robot.y) + vy
        else:
            face_x, face_y = float(target[0]), float(target[1])

    angle_to_face = math.atan2(face_y - float(robot.y), face_x - float(robot.x))
    angle_diff = wrap_pi(angle_to_face - float(robot.angle))

    # Turn command
    action[1] = float(clamp(angle_diff * 3.0, -1.0, 1.0))

    # Drive command (slow when turning hard)
    turn_slow = max(0.15, 1.0 - min(1.0, abs(float(action[1])) / 1.6))
    action[0] = float(clamp(base_speed * turn_slow, -1.0, 1.0))

    # ---------------------------
    # Pickup / shoot / gate
    # ---------------------------
    want_pickup = 0.0
    want_shoot = 0.0

    # Pickup if near artifact and not full
    if held < 3:
        # Only pickup when our current target is an artifact-ish target
        if target is not None and dist(float(robot.x), float(robot.y), float(target[0]), float(target[1])) < 6.0:
            want_pickup = 1.0

    # Shooting: press when legal + aligned (env will enforce range/angle/legality anyway)
    if held > 0:
        aligned = abs(angle_diff) < 0.35

        legal = launch_legal_here(float(robot.x), float(robot.y))
        if launch_legal_fn is not None:
            try:
                legal = bool(launch_legal_fn(robot))
            except Exception:
                pass

        if legal and aligned:
            want_shoot = 1.0
        else:
            # If carrying >=1, bias toward launch line a bit (helps SMART+ dump points)
            if level != AILevel.BASIC and held >= 2 and not aiming_at_goal:
                # nudge target toward launch line without fully overriding artifact chasing
                lx, ly = nearest_launch_point(float(robot.x), float(robot.y))
                if dist(float(robot.x), float(robot.y), lx, ly) < 28.0:
                    # small slow-down to reduce jitter when we’re near launch line
                    action[0] = float(clamp(float(action[0]) * 0.85, -1.0, 1.0))

    action[2] = float(want_pickup)
    action[3] = float(want_shoot)
    action[4] = float(want_gate)

    # Store "attempted" for next call's stuck/progress detection
    last["attempted"] = (abs(float(action[0])) > 0.05) or (abs(float(action[1])) > 0.08)

    # Optional debug output
    if isinstance(debug_out, dict):
        debug_out["npc_level"] = getattr(level, "name", str(level))
        debug_out["npc_target"] = (float(target[0]), float(target[1])) if target is not None else None
        debug_out["npc_aiming"] = bool(aiming_at_goal)
        debug_out["npc_hold"] = int(held)
        debug_out["npc_escape"] = int(last.get("escape_steps", 0))

    return action
