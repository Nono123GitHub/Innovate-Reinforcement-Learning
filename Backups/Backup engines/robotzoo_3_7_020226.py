"""
DECODE Game Environment - FIRST Tech Challenge FTC 2025-2026
Version 3.2 - Slider UI for AI Levels & Bug Fixes

New Features:
- Mouse-operated sliders for Red (Hero/Team) and Blue (Opponent) AI levels.
- Visual feedback for current AI difficulty.
- Fixed 'UnboundLocalError' in expert AI logic.

Controls:
  - Click and drag the sliders at the bottom to change AI levels.
"""

from __future__ import annotations

import os
import math
import random
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import gymnasium as gym
from gymnasium import spaces
try:
    from src.reward_fn import compute_reward
except ModuleNotFoundError:
    import os as _os
    _ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))
    if _ROOT not in sys.path:
        sys.path.insert(0, _ROOT)
    from src.reward_fn import compute_reward

try:
    from src.reward_shaping import RewardWeights, DEFAULT_REWARD_WEIGHTS
except ModuleNotFoundError:
    _DOJO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    if _DOJO_ROOT not in sys.path:
        sys.path.insert(0, _DOJO_ROOT)
    from src.reward_shaping import RewardWeights, DEFAULT_REWARD_WEIGHTS


# ============================================================
# Import from decode_types
# ============================================================
from src.decode_types import (
    FieldConfig, PhysicsConfig, ScoringConfig, Config,
    Alliance, AILevel, ArtifactColor, GamePeriod,
    Artifact, Robot, Gate, Ramp, GameState,
)
# ============================================================
# UI UTILS 
# ============================================================

class DecodeEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 20}

    # PyGame Colors
    COLORS = {
        "BG": (26, 26, 26),
        "FIELD": (64, 64, 64),
        "WHITE": (255, 255, 255),
        "RED": (200, 50, 50),
        "BLUE": (50, 50, 200),
        "RED_DARK": (139, 0, 0),
        "BLUE_DARK": (0, 0, 139),
        "PURPLE": (181, 101, 216),
        "GREEN": (50, 205, 50),
        "GOLD": (255, 215, 0),
        "GRAY": (100, 100, 100),
        "YELLOW_ALPHA": (139, 139, 0, 100),
        "BLACK": (0, 0, 0),
        "TAPE": (240, 240, 240),
        "DEPOT_LBL_BLUE": (0, 136, 255),
        "DEPOT_LBL_RED": (255, 136, 0)
    }

    def __init__(self, cfg: Config = None, render_mode: str = None, reward_weights: RewardWeights | None = None):

        super().__init__()
        self.cfg = cfg if cfg is not None else Config()
        self.reward_w = reward_weights or DEFAULT_REWARD_WEIGHTS
        self.cfg.validate()
        self.render_mode = render_mode

        self.controlled_robot_idx = 0 

        self.observation_space = spaces.Box(
            low=np.array([-200.0]*21, dtype=np.float32),
            high=np.array([200.0]*21, dtype=np.float32),
            dtype=np.float32,
        )

        self.action_space = spaces.Box(
            low=np.array([-1, -1, -1, -1, -1], dtype=np.float32),
            high=np.array([1, 1, 1, 1, 1], dtype=np.float32),
            dtype=np.float32,
        )

        self.state: Optional[GameState] = None
        self.npc_policy_fn = None
        # Per-env RNGs & policy state (avoid global RNG coupling across vec envs)
        self._py_rng = random.Random()
        self._npc_policy_state: Dict[str, Any] = {}


        # AI Levels for each robot [HERO, TEAM, OPP1, OPP2]
        self.ai_levels = [
            AILevel.SMART,   # Robot 0 (HERO) - can be overridden by RL
            AILevel.SMART,   # Robot 1 (TEAM)
            AILevel.SMART,   # Robot 2 (OPP1)
            AILevel.SMART,   # Robot 3 (OPP2)
        ]

        self._last_red_score = 0
        self._last_blue_score = 0
        self._prev_dist_to_artifact = float('inf')
        self._prev_artifacts_held = 0
        self._last_red_auto_contact_fouls = 0
        self._last_blue_auto_contact_fouls = 0
        self._auto_contact_active_pairs = set()
        self.hero_steps = 0
        self.hero_stuck_steps = 0
        self.hero_spin_steps = 0
        self.hero_collisions = 0
        self.hero_contact_fouls = 0
        self.hero_pick_success = 0
        self.hero_shot_attempts = 0
        self.hero_shot_scored = 0
        self.hero_illegal_throws = 0
        self._init_prev_hero_counters()
        # Movement shaping state (set to hero position in reset())
        self._hero_prev_x = 0.0
        self._hero_prev_y = 0.0

        # AUTO/TRANSITION diagnostics helpers
        self._diag_pos_hist = None  # per-robot deque of recent positions

        # Display State for HUD
        self._disp_red_score_prev = 0
        self._disp_blue_score_prev = 0
        self._disp_red_delta = 0
        self._disp_blue_delta = 0
        self._disp_red_delta_timer = 0.0
        self._disp_blue_delta_timer = 0.0
        self.hero_debug_info = {}

        # PyGame rendering State
        # Renderer (pygame) moved to src/pygame_renderer.py; lazy-imported in render().
        self._renderer = None
    # ------------------------------
    # HELPERS
    # ------------------------------
    
    def _group_positions(self, cx: float, cy: float, spacing: float) -> List[Tuple[float, float]]:
        return [(cx - spacing, cy), (cx, cy), (cx + spacing, cy)]

    # ------------------------------
    # STAGING & LOGIC
    # ------------------------------

    def _build_artifact_staging(self) -> List[Artifact]:
        f = self.cfg.field
        s = f.GROUP_SPACING
        artifacts: List[Artifact] = []

        spike_patterns = {36.0: "GPP", 60.0: "PGP", 84.0: "PPG"}

        for (cx, cy) in f.SPIKE_MARK_GROUP_CENTERS:
            pattern = spike_patterns[cy]
            positions = self._group_positions(cx, cy, s)
            for j, (x, y) in enumerate(positions):
                color = ArtifactColor.PURPLE if pattern[j] == "P" else ArtifactColor.GREEN
                art = Artifact(color, float(x), float(y))
                art.pre_staged = True
                art.side = Alliance.BLUE if x < f.MIDLINE_X else Alliance.RED
                artifacts.append(art)

        # Loading zones
        red_load_pos = self._group_positions(12.0, 12.0, s)
        for j, (x, y) in enumerate(red_load_pos):
            color = ArtifactColor.PURPLE if "PGP"[j] == "P" else ArtifactColor.GREEN
            art = Artifact(color, float(x), float(y))
            art.pre_staged = True
            art.side = Alliance.BLUE
            artifacts.append(art)

        blue_load_pos = self._group_positions(132.0, 12.0, s)
        for j, (x, y) in enumerate(blue_load_pos):
            color = ArtifactColor.PURPLE if "PGP"[j] == "P" else ArtifactColor.GREEN
            art = Artifact(color, float(x), float(y))
            art.pre_staged = True
            art.side = Alliance.RED
            artifacts.append(art)

        # Alliance areas
        alliance_y_levels = [12.0, 24.0]
        
        red_cx = -f.ALLIANCE_AREA_WIDTH / 2.0
        red_colors = ["P", "P", "P", "P", "G", "G"]
        self._py_rng.shuffle(red_colors)
        idx = 0
        for cy in alliance_y_levels:
            positions = self._group_positions(red_cx, cy, s)
            for (x, y) in positions:
                if idx < len(red_colors):
                    color = ArtifactColor.PURPLE if red_colors[idx] == "P" else ArtifactColor.GREEN
                    art = Artifact(color, float(x), float(y))
                    art.pre_staged = True
                    art.side = Alliance.RED
                    artifacts.append(art)
                    idx += 1

        blue_cx = 144.0 + f.ALLIANCE_AREA_WIDTH / 2.0
        blue_colors = ["P", "P", "P", "P", "G", "G"]
        self._py_rng.shuffle(blue_colors)
        idx = 0
        for cy in alliance_y_levels:
            positions = self._group_positions(blue_cx, cy, s)
            for (x, y) in positions:
                if idx < len(blue_colors):
                    color = ArtifactColor.PURPLE if blue_colors[idx] == "P" else ArtifactColor.GREEN
                    art = Artifact(color, float(x), float(y))
                    art.pre_staged = True
                    art.side = Alliance.BLUE
                    artifacts.append(art)
                    idx += 1

        return artifacts

    # ------------------------------
    # GEOMETRY HELPERS
    # ------------------------------
    
    @staticmethod
    def _robot_rect(robot: Robot, side: float) -> Tuple[float, float, float, float]:
        half = side / 2.0
        return (robot.x - half, robot.y - half, robot.x + half, robot.y + half)

    @staticmethod
    def _point_in_rect(p: Tuple[float, float], r: Tuple[float, float, float, float]) -> bool:
        x, y = p
        l, b, rr, t = r
        return (l <= x <= rr) and (b <= y <= t)

    @staticmethod
    def _point_in_triangle(p: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]) -> bool:
        def sign(p1, p2, p3):
            return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
        d1 = sign(p, a, b)
        d2 = sign(p, b, c)
        d3 = sign(p, c, a)
        has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
        has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
        return not (has_neg and has_pos)

    @staticmethod
    def _segments_intersect(p1: Tuple[float, float], p2: Tuple[float, float], q1: Tuple[float, float], q2: Tuple[float, float]) -> bool:
        def orient(a, b, c):
            return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
        def on_seg(a, b, c):
            return min(a[0], b[0]) <= c[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= c[1] <= max(a[1], b[1])

        o1 = orient(p1, p2, q1)
        o2 = orient(p1, p2, q2)
        o3 = orient(q1, q2, p1)
        o4 = orient(q1, q2, p2)

        if (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0): return True
        if abs(o1) < 1e-9 and on_seg(p1, p2, q1): return True
        if abs(o2) < 1e-9 and on_seg(p1, p2, q2): return True
        if abs(o3) < 1e-9 and on_seg(q1, q2, p1): return True
        if abs(o4) < 1e-9 and on_seg(q1, q2, p2): return True
        return False

    @classmethod
    def _segment_intersects_rect(cls, p1: Tuple[float, float], p2: Tuple[float, float], r: Tuple[float, float, float, float]) -> bool:
        if cls._point_in_rect(p1, r) or cls._point_in_rect(p2, r): return True
        l, b, rr, t = r
        edges = [((l, b), (rr, b)), ((rr, b), (rr, t)), ((rr, t), (l, t)), ((l, t), (l, b))]
        return any(cls._segments_intersect(p1, p2, e1, e2) for (e1, e2) in edges)

    @staticmethod
    def _point_to_segment_distance(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
        abx, aby = bx - ax, by - ay
        apx, apy = px - ax, py - ay
        ab_len2 = abx * abx + aby * aby
        if ab_len2 <= 1e-12: return math.hypot(px - ax, py - ay)
        t = (apx * abx + apy * aby) / ab_len2
        t = max(0.0, min(1.0, t))
        cx, cy = ax + t * abx, ay + t * aby
        return math.hypot(px - cx, py - cy)

    @classmethod
    def _segment_distance_to_rect(cls, p1: Tuple[float, float], p2: Tuple[float, float], r: Tuple[float, float, float, float]) -> float:
        if cls._segment_intersects_rect(p1, p2, r): return 0.0
        l, b, rr, t = r
        edges = [((l, b), (rr, b)), ((rr, b), (rr, t)), ((rr, t), (l, t)), ((l, t), (l, b))]
        d = min(cls._segment_segment_distance(p1, p2, e1, e2) for (e1, e2) in edges)
        def point_rect_dist(pt):
            x, y = pt
            cx = min(max(x, l), rr)
            cy = min(max(y, b), t)
            return math.hypot(x - cx, y - cy)
        return min(d, point_rect_dist(p1), point_rect_dist(p2))

    @classmethod
    def _segment_segment_distance(cls, p1, p2, q1, q2) -> float:
        if cls._segments_intersect(p1, p2, q1, q2): return 0.0
        d1 = cls._point_to_segment_distance(p1[0], p1[1], q1[0], q1[1], q2[0], q2[1])
        d2 = cls._point_to_segment_distance(p2[0], p2[1], q1[0], q1[1], q2[0], q2[1])
        d3 = cls._point_to_segment_distance(q1[0], q1[1], p1[0], p1[1], p2[0], p2[1])
        d4 = cls._point_to_segment_distance(q2[0], q2[1], p1[0], p1[1], p2[0], p2[1])
        return min(d1, d2, d3, d4)

    @classmethod
    def _rect_intersects_triangle(cls, r, tri) -> bool:
        a, b, c = tri
        l, bb, rr, t = r
        rect_pts = [(l, bb), (rr, bb), (rr, t), (l, t)]
        if any(cls._point_in_triangle(p, a, b, c) for p in rect_pts): return True
        if any(cls._point_in_rect(v, r) for v in (a, b, c)): return True
        tri_edges = [(a, b), (b, c), (c, a)]
        rect_edges = [((l, bb), (rr, bb)), ((rr, bb), (rr, t)), ((rr, t), (l, t)), ((l, t), (l, bb))]
        for e1, e2 in tri_edges:
            for f1, f2 in rect_edges:
                if cls._segments_intersect(e1, e2, f1, f2): return True
        return False

    def _robot_overlaps_launch_line(self, robot: Robot) -> bool:
        r = self._robot_rect(robot, self.cfg.field.ROBOT_SIDE)
        tape_half = self.cfg.field.LAUNCH_LINE_TAPE_WIDTH / 2.0
        for (p1, p2) in self.cfg.field.LAUNCH_LINE_SEGMENTS:
            if self._segment_distance_to_rect(p1, p2, r) <= tape_half + 1e-9:
                return True
        return False

    def _robot_in_launch_zone(self, robot: Robot) -> bool:
        r = self._robot_rect(robot, self.cfg.field.ROBOT_SIDE)
        for tri in (self.cfg.field.TOP_LAUNCH_TRI, self.cfg.field.BOTTOM_LAUNCH_TRI):
            if self._rect_intersects_triangle(r, tri):
                return True
        return False

    def _launch_is_legal(self, robot: Robot) -> bool:
        return self._robot_in_launch_zone(robot) or self._robot_overlaps_launch_line(robot)

    def _launch_is_legal_at(self, x: float, y: float, robot_side: Optional[float] = None) -> bool:
        side = self.cfg.field.ROBOT_SIDE if robot_side is None else float(robot_side)
        half = side / 2.0
        r = (x - half, y - half, x + half, y + half)
        for tri in (self.cfg.field.TOP_LAUNCH_TRI, self.cfg.field.BOTTOM_LAUNCH_TRI):
            if self._rect_intersects_triangle(r, tri): return True
        for (p1, p2) in self.cfg.field.LAUNCH_LINE_SEGMENTS:
            if self._segment_intersects_rect(p1, p2, r): return True
        return False

    def _assess_leave_end_of_auto(self) -> None:
        for robot in self.state.robots:
            if robot.leave_earned: continue
            if robot.started_on_launch_line and (not self._robot_overlaps_launch_line(robot)):
                robot.leave_earned = True

    def _move_artifact_to_loading_zone(self, artifact: Artifact, target_alliance: Alliance) -> None:
        if target_alliance == Alliance.RED:
            artifact.x = float(self.np_random.uniform(4.0, 20.0))
            artifact.y = float(self.np_random.uniform(4.0, 20.0))
        else:
            artifact.x = float(self.np_random.uniform(124.0, 140.0))
            artifact.y = float(self.np_random.uniform(4.0, 20.0))
        artifact.classified = False
        artifact.overflow = False
        self.state.artifacts.append(artifact)

    # ------------------------------
    # GYM CORE
    # ------------------------------


    def _init_prev_hero_counters(self) -> None:
        """Initialize per-episode 'previous' hero counters used for reward deltas."""
        # Use current values if already present, else 0.
        self._prev_hero_stuck_steps = float(getattr(self, "hero_stuck_steps", 0.0))
        self._prev_hero_spin_steps = float(getattr(self, "hero_spin_steps", 0.0))
        self._prev_hero_collisions = float(getattr(self, "hero_collisions", 0.0))
        self._prev_hero_contact_fouls = float(getattr(self, "hero_contact_fouls", 0.0))
        self._prev_hero_pick_success = float(getattr(self, "hero_pick_success", 0.0))
        self._prev_hero_shot_attempts = float(getattr(self, "hero_shot_attempts", 0.0))
        self._prev_hero_shot_scored = float(getattr(self, "hero_shot_scored", 0.0))
        self._prev_hero_illegal_throws = float(getattr(self, "hero_illegal_throws", 0.0))

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        # IMPORTANT: avoid seeding global RNGs (fragile under vectorized envs).
        # Use per-env RNGs instead.
        self._py_rng = random.Random(seed)
        self._npc_policy_state.clear()

        self.state = GameState(config=self.cfg)
        self.state.motif = self._py_rng.choice(["GPP", "PGP", "PPG"])
        artifacts = self._build_artifact_staging()
        object.__setattr__(self.state, "artifacts", artifacts)

        f = self.cfg.field
        half = f.ROBOT_SIDE / 2.0

        blue_positions = [
            (half + 24, 130.0, -math.pi/2),
            (half + 48, 130.0, -math.pi/2),
            (36.0, half, math.pi/2),
            (48.0, half, math.pi/2),
            (60.0, half, math.pi/2),
        ]
        red_positions = [
            (144.0 - half - 24, 130.0, -math.pi/2),
            (144.0 - half - 48, 130.0, -math.pi/2),
            (84.0, half, math.pi/2),
            (96.0, half, math.pi/2),
            (108.0, half, math.pi/2),
        ]

        hero_pos_idx = self._py_rng.randrange(0, len(red_positions))
        hx, hy, ha = red_positions[hero_pos_idx]
        available_red = [i for i in range(len(red_positions)) if i != hero_pos_idx]
        tx, ty, ta = red_positions[self._py_rng.choice(available_red)]
        blue_indices = self._py_rng.sample(range(len(blue_positions)), 2)
        e0x, e0y, e0a = blue_positions[blue_indices[0]]
        e1x, e1y, e1a = blue_positions[blue_indices[1]]

        hero = Robot(Alliance.RED, 0, hx, hy, angle=ha)
        team = Robot(Alliance.RED, 1, tx, ty, angle=ta)
        enemy0 = Robot(Alliance.BLUE, 0, e0x, e0y, angle=e0a)
        enemy1 = Robot(Alliance.BLUE, 1, e1x, e1y, angle=e1a)

        alliance_artifacts = [a for a in artifacts if a.side == Alliance.RED and a.x < 0]
        num_preload = self._py_rng.randint(0, min(3, len(alliance_artifacts)))
        for i in range(num_preload):
            if alliance_artifacts:
                art = alliance_artifacts.pop(0)
                art.pre_staged = False
                hero.artifacts_held.append(art)
                artifacts.remove(art)

        object.__setattr__(self.state, "robots", [hero, team, enemy0, enemy1])

        # Initialize per-robot position history for AUTO/TRANSITION pathfinding diagnostics
        self._diag_pos_hist = [deque(maxlen=20) for _ in self.state.robots]
        for i, r in enumerate(self.state.robots):
            self._diag_pos_hist[i].append((r.x, r.y))


        for r in self.state.robots:
            r.started_on_launch_line = self._robot_overlaps_launch_line(r)
            r.leave_earned = False
        
        object.__setattr__(self.state, "artifacts", artifacts)
        
        self._last_red_score = 0
        self._last_blue_score = 0
        self._prev_dist_to_artifact = float('inf')
        self._prev_artifacts_held = len(hero.artifacts_held)
        self._last_red_auto_contact_fouls = 0
        self._last_blue_auto_contact_fouls = 0
        self._auto_contact_active_pairs = set()
        self.hero_steps = 0
        self.hero_stuck_steps = 0
        self.hero_spin_steps = 0
        self.hero_collisions = 0
        self.hero_contact_fouls = 0
        self.hero_pick_success = 0
        self.hero_shot_attempts = 0
        self.hero_shot_scored = 0
        self.hero_illegal_throws = 0


        self._init_prev_hero_counters()
        
        # Movement shaping: initialize previous hero position at episode start
        hero = self.state.robots[self.controlled_robot_idx]
        self._hero_prev_x = float(hero.x)
        self._hero_prev_y = float(hero.y)


        return self._get_obs(), self._get_info()

    def step(self, action: np.ndarray):
        if self.state is None: raise RuntimeError("Call reset()")
        period_start = self.state.period
        diag_active = (not self.state.auto_diag_locked) and (period_start in (GamePeriod.AUTONOMOUS, GamePeriod.TRANSITION))
        prev_xy = [(r.x, r.y) for r in self.state.robots]
        prev_red = self.state.red_score
        prev_blue = self.state.blue_score
        cfg = self.cfg
        dt = cfg.physics.DT
        robots = self.state.robots
        n = len(robots)
        per_actions = np.zeros((n, 5), dtype=np.float32)
        for i, r in enumerate(robots):
            if i == self.controlled_robot_idx:
                a = np.asarray(action, dtype=np.float32).reshape(-1)
            else:
                if self.npc_policy_fn is not None and self.state.period != GamePeriod.ENDED:
                    # Pass AI level to policy function
                    if isinstance(self._npc_policy_state, dict):
                        self._npc_policy_state["__py_rng"] = self._py_rng
                    a = self.npc_policy_fn(
                        r, self.state, cfg,
                        launch_legal_fn=self._launch_is_legal,
                        launch_legal_at_fn=self._launch_is_legal_at,
                        level=self.ai_levels[i],
                        debug_out=self._npc_policy_state
                    )
                    a = np.asarray(a, dtype=np.float32).reshape(-1)
                else:
                    a = np.zeros(5, dtype=np.float32)
            
            # STRICT LENGTH CHECK
            if a.shape[0] != 5:
                raise ValueError(f"Action for robot {i} must be length 5 (got {a.shape})")
            per_actions[i, :] = a

        if self.state.period == GamePeriod.TRANSITION:
            per_actions.fill(0.0)

        pickup_cmds = [False] * n
        launch_cmds = [False] * n
        push_gate_cmds = [False] * n

        for i, r in enumerate(robots):
            move_input, turn_input = float(per_actions[i][0]), float(per_actions[i][1])
            pickup_cmds[i] = float(per_actions[i][2]) > 0.0
            launch_cmds[i] = float(per_actions[i][3]) > 0.0
            push_gate_cmds[i] = float(per_actions[i][4]) > 0.0

            r.desired_v = move_input * cfg.physics.MOVE_SPEED
            r.desired_w = turn_input * cfg.physics.TURN_SPEED

        alpha = cfg.physics.MOMENTUM_FACTOR
        for r in robots:
            r.velocity_x = (1 - alpha) * r.desired_v + alpha * r.velocity_x
            r.angular_velocity = (1 - alpha) * r.desired_w + alpha * r.angular_velocity

        half = cfg.field.ROBOT_SIDE / 2.0
        min_xy, max_xy = half, cfg.field.FIELD_SIZE - half

        for r in robots:
            r.angle = (r.angle + r.angular_velocity * dt + np.pi) % (2 * np.pi) - np.pi

            raw_x = r.x + r.velocity_x * dt * np.cos(r.angle)
            raw_y = r.y + r.velocity_x * dt * np.sin(r.angle)

            r.x = max(min_xy, min(max_xy, raw_x))
            r.y = max(min_xy, min(max_xy, raw_y))

            # Auto/Transition diagnostics: wall/edge clamping counts as a collision-ish event
            if diag_active and (raw_x != r.x or raw_y != r.y):
                if r.alliance == Alliance.RED:
                    self.state.auto_diag_collisions_red += 1
                else:
                    self.state.auto_diag_collisions_blue += 1

        new_auto_contact = set() if self.state.period == GamePeriod.AUTONOMOUS else None
        for i in range(len(robots)):
            for j in range(i + 1, len(robots)):
                r1, r2 = robots[i], robots[j]
                dist = math.hypot(r1.x - r2.x, r1.y - r2.y)
                min_dist = cfg.field.ROBOT_RADIUS * 2.0

                if dist < min_dist and dist > 0.001:
                    # Auto/Transition diagnostics: robot-robot collision involvement
                    if diag_active:
                        if r1.alliance == Alliance.RED:
                            self.state.auto_diag_collisions_red += 1
                        else:
                            self.state.auto_diag_collisions_blue += 1
                        if r2.alliance == Alliance.RED:
                            self.state.auto_diag_collisions_red += 1
                        else:
                            self.state.auto_diag_collisions_blue += 1

                        # HERO: collisions involving the controlled robot
                        if i == self.controlled_robot_idx or j == self.controlled_robot_idx:
                            self.hero_collisions += 1

                    # AUTO contact fouls (only when opposing alliances collide during AUTO)
                    if new_auto_contact is not None and r1.alliance != r2.alliance:
                        new_auto_contact.add((i, j))
                        if (i, j) not in self._auto_contact_active_pairs:
                            mid = cfg.field.MIDLINE_X
                            r1_opp = (r1.alliance == Alliance.BLUE and r1.x > mid) or (r1.alliance == Alliance.RED and r1.x < mid)
                            r2_opp = (r2.alliance == Alliance.BLUE and r2.x > mid) or (r2.alliance == Alliance.RED and r2.x < mid)

                            if r1_opp:
                                if r1.alliance == Alliance.RED:
                                    self.state.red_auto_contact_fouls += 1
                                else:
                                    self.state.blue_auto_contact_fouls += 1

                                # HERO: if the controlled robot is r1 and it committed contact foul
                                if i == self.controlled_robot_idx:
                                    self.hero_contact_fouls += 1

                            if r2_opp:
                                if r2.alliance == Alliance.RED:
                                    self.state.red_auto_contact_fouls += 1
                                else:
                                    self.state.blue_auto_contact_fouls += 1

                                # HERO: if the controlled robot is r2 and it committed contact foul
                                if j == self.controlled_robot_idx:
                                    self.hero_contact_fouls += 1

                    overlap = min_dist - dist
                    nx, ny = (r1.x - r2.x) / dist, (r1.y - r2.y) / dist
                    push = overlap * 0.5
                    r1.x += nx * push
                    r1.y += ny * push
                    r2.x -= nx * push
                    r2.y -= ny * push
        if new_auto_contact is not None: self._auto_contact_active_pairs = new_auto_contact
        else: self._auto_contact_active_pairs = set()

        for r in robots:
            r.x = max(min_xy, min(max_xy, r.x))
            r.y = max(min_xy, min(max_xy, r.y))

        # Auto/Transition diagnostics: step count + "stuck/jitter" heuristic
        if diag_active:
            # Heuristic thresholds are intentionally simple/cheap:
            # - "attempted movement" based on desired_v / desired_w
            # - "stuck" if we moved very little despite attempting to move/turn
            for i, r in enumerate(robots):
                if r.alliance == Alliance.RED:
                    self.state.auto_diag_steps_red += 1
                else:
                    self.state.auto_diag_steps_blue += 1

                # HERO: per-step denominator for ratios
                if i == self.controlled_robot_idx:
                    self.hero_steps += 1

                px, py = prev_xy[i]
                moved = math.hypot(r.x - px, r.y - py)

                attempted = (abs(r.desired_v) > 0.35) or (abs(r.desired_w) > 0.25) or (abs(r.angular_velocity) > 0.6)

                # Use a short position history window (~2s) to detect "no progress" even with jittering/spinning.
                # Also compute a simple "spread" (bounding-box diagonal) to catch local jiggling that doesn't translate.
                if self._diag_pos_hist is None or len(self._diag_pos_hist) != len(robots):
                    self._diag_pos_hist = [deque(maxlen=20) for _ in robots]
                hist = self._diag_pos_hist[i]
                hist.append((r.x, r.y))

                drift = None
                spread = None
                if len(hist) >= hist.maxlen:
                    ox, oy = hist[0]
                    drift = math.hypot(r.x - ox, r.y - oy)

                    xs = [p[0] for p in hist]
                    ys = [p[1] for p in hist]
                    spread = math.hypot(max(xs) - min(xs), max(ys) - min(ys))

                # "Stuck-ish" if we attempted motion but made little progress over the window (or barely moved this step).
                tile = cfg.field.TILE_SIZE
                stuckish = attempted and (
                    (moved < 2.0) or
                    (drift is not None and drift < (tile * 0.90)) or
                    (spread is not None and spread < (tile * 1.10))
                )

                # "Spin-ish" if we're rotating hard while not translating (classic stuck spinning).
                spinish = attempted and (abs(r.angular_velocity) > 0.75) and (moved < 2.5) and (
                    (drift is not None and drift < (tile * 0.75)) or
                    (spread is not None and spread < (tile * 0.90))
                )

                if stuckish:
                    if r.alliance == Alliance.RED:
                        self.state.auto_diag_stuck_steps_red += 1
                    else:
                        self.state.auto_diag_stuck_steps_blue += 1

                    # HERO: stuck steps for controlled robot only
                    if i == self.controlled_robot_idx:
                        self.hero_stuck_steps += 1

                if spinish:
                    if r.alliance == Alliance.RED:
                        self.state.auto_diag_spin_steps_red += 1
                    else:
                        self.state.auto_diag_spin_steps_blue += 1

                    # HERO: spin steps for controlled robot only
                    if i == self.controlled_robot_idx:
                        self.hero_spin_steps += 1

        if self.state.period != GamePeriod.TRANSITION:
            for i, r in enumerate(robots):
                self._apply_interactions(i, r, pickup_cmds[i], launch_cmds[i], push_gate_cmds[i])

        for gate in (self.state.red_gate, self.state.blue_gate):
            if gate.cooldown_remaining > 0:
                gate.cooldown_remaining -= dt
            if not gate.is_closed and gate.cooldown_remaining <= 0:
                gate.is_closed = True

        self.state.time_elapsed += dt
        
        if self.state.period == GamePeriod.AUTONOMOUS and self.state.time_elapsed >= cfg.physics.AUTO_TIME:
            self._assess_leave_end_of_auto()
            self._assess_auto_pattern_end_of_auto()
            self.state.period = GamePeriod.TRANSITION
        elif self.state.period == GamePeriod.TRANSITION and self.state.time_elapsed >= (cfg.physics.AUTO_TIME + cfg.physics.TRANSITION_TIME):
            self.state.period = GamePeriod.TELEOPERATED
        elif self.state.period == GamePeriod.TELEOPERATED and self.state.time_elapsed >= (cfg.physics.AUTO_TIME + cfg.physics.TRANSITION_TIME + cfg.physics.TELEOP_TIME):
            self.state.period = GamePeriod.ENDED

        self._check_base_zones()
        if self.state.period == GamePeriod.ENDED and not self.state.final_scores_locked:
            self._final_scoring()
        elif not self.state.final_scores_locked:
            self._update_scores()

        # Freeze AUTO+TRANSITION diagnostics right as TELEOP begins
        if (not self.state.auto_diag_locked) and (period_start == GamePeriod.TRANSITION) and (self.state.period == GamePeriod.TELEOPERATED):
            self.state.auto_diag_score_red = int(self.state.red_score)
            self.state.auto_diag_score_blue = int(self.state.blue_score)
            self.state.auto_diag_pattern_points_red = int(self.state.red_score_breakdown.get("pattern", 0))
            self.state.auto_diag_pattern_points_blue = int(self.state.blue_score_breakdown.get("pattern", 0))
            
            self.state.auto_diag_classified_points_red = int(self.state.red_score_breakdown.get("classified", 0))
            self.state.auto_diag_classified_points_blue = int(self.state.blue_score_breakdown.get("classified", 0))
            self.state.auto_diag_overflow_points_red = int(self.state.red_score_breakdown.get("overflow", 0))
            self.state.auto_diag_overflow_points_blue = int(self.state.blue_score_breakdown.get("overflow", 0))
            self.state.auto_diag_leave_red = bool(self.state.red_score_breakdown.get("leave", 0) > 0)
            self.state.auto_diag_leave_blue = bool(self.state.blue_score_breakdown.get("leave", 0) > 0)
            self.state.auto_diag_fouls_red = int(self.state.red_auto_contact_fouls) + int(self.state.auto_diag_illegal_throws_red)
            self.state.auto_diag_fouls_blue = int(self.state.blue_auto_contact_fouls) + int(self.state.auto_diag_illegal_throws_blue)
            self.state.auto_diag_locked = True

        # --- HUD DELTA LOGIC (With Timer) ---
        # Red
        diff_red = self.state.red_score - prev_red
        if diff_red != 0:
            self._disp_red_delta = diff_red
            self._disp_red_delta_timer = 1.5  # visible for 1.5s
        elif self._disp_red_delta_timer > 0:
            self._disp_red_delta_timer -= dt
            if self._disp_red_delta_timer <= 0:
                self._disp_red_delta = 0

        # Blue
        diff_blue = self.state.blue_score - prev_blue
        if diff_blue != 0:
            self._disp_blue_delta = diff_blue
            self._disp_blue_delta_timer = 1.5  # visible for 1.5s
        elif self._disp_blue_delta_timer > 0:
            self._disp_blue_delta_timer -= dt
            if self._disp_blue_delta_timer <= 0:
                self._disp_blue_delta = 0

        return self._get_obs(), self._calculate_reward(), self.state.period == GamePeriod.ENDED, False, self._get_info()

    def _apply_interactions(self, robot_idx, r, pickup_cmd, launch_cmd, push_gate_cmd):
        cfg = self.cfg
        robot = r
        pickup = bool(pickup_cmd)
        launch = bool(launch_cmd)
        push = bool(push_gate_cmd)

        diag_active = (not self.state.auto_diag_locked) and (self.state.period in (GamePeriod.AUTONOMOUS, GamePeriod.TRANSITION))

        # Pickup
        if pickup and len(robot.artifacts_held) < cfg.scoring.MAX_ARTIFACTS_HELD:
            for artifact in list(self.state.artifacts):
                if not (0 <= artifact.x <= cfg.field.FIELD_SIZE and 0 <= artifact.y <= cfg.field.FIELD_SIZE): continue
                if self.state.period == GamePeriod.AUTONOMOUS and artifact.pre_staged and artifact.side != robot.alliance: continue
                if math.hypot(artifact.x - robot.x, artifact.y - robot.y) < cfg.physics.PICKUP_RANGE:
                    artifact.pre_staged = False
                    robot.artifacts_held.append(artifact)
                    self.state.artifacts.remove(artifact)
                    # Auto/Transition diagnostics: successful pickup
                    if diag_active:
                        if robot.alliance == Alliance.RED:
                            self.state.auto_diag_pick_success_red += 1
                        else:
                            self.state.auto_diag_pick_success_blue += 1

                        # HERO: pickup success for controlled robot only
                        if robot_idx == self.controlled_robot_idx:
                            self.hero_pick_success += 1
                    break

        # Launch (diagnostic: count attempts even if it fails)
        if launch and self.state.period != GamePeriod.TRANSITION and diag_active:
            if robot.alliance == Alliance.RED:
                self.state.auto_diag_shot_attempts_red += 1
            else:
                self.state.auto_diag_shot_attempts_blue += 1

            # HERO: shot attempts for controlled robot only
            if robot_idx == self.controlled_robot_idx:
                self.hero_shot_attempts += 1

            # Illegal throw attempt (launch pressed with ammo outside a legal launch state/area)
            if len(robot.artifacts_held) > 0 and (not self._launch_is_legal(robot)):
                if robot.alliance == Alliance.RED:
                    self.state.auto_diag_illegal_throws_red += 1
                else:
                    self.state.auto_diag_illegal_throws_blue += 1

                # HERO: illegal throws for controlled robot only
                if robot_idx == self.controlled_robot_idx:
                    self.hero_illegal_throws += 1

        # Launch
        if launch and len(robot.artifacts_held) > 0 and self.state.period != GamePeriod.TRANSITION:
            is_red = robot.alliance == Alliance.RED
            goal_pos = cfg.field.RED_GOAL_POS if is_red else cfg.field.BLUE_GOAL_POS
            ramp = self.state.red_ramp if is_red else self.state.blue_ramp
            
            dist = math.hypot(goal_pos[0] - robot.x, goal_pos[1] - robot.y)
            angle_to_goal = math.atan2(goal_pos[1] - robot.y, goal_pos[0] - robot.x)
            angle_diff = abs((angle_to_goal - robot.angle + np.pi) % (2 * np.pi) - np.pi)

            if self._launch_is_legal(robot) and dist < cfg.physics.LAUNCH_RANGE and angle_diff < cfg.physics.LAUNCH_ANGLE_TOLERANCE:
                                # Auto/Transition diagnostics: successful scored launch
                if diag_active:
                    if robot.alliance == Alliance.RED:
                        self.state.auto_diag_shot_scored_red += 1
                    else:
                        self.state.auto_diag_shot_scored_blue += 1

                    # HERO: shots scored for controlled robot only
                    if robot_idx == self.controlled_robot_idx:
                        self.hero_shot_scored += 1
                art = robot.artifacts_held.pop(0)
                art.alliance_scored = robot.alliance
                art.scored_period = self.state.period
                if not ramp.is_full():
                    art.classified = True
                    ramp.artifacts.append(art)
                    if is_red: self.state.red_classified_count += 1
                    else: self.state.blue_classified_count += 1
                else:
                    art.overflow = True
                    if is_red: self.state.red_overflow_count += 1
                    else: self.state.blue_overflow_count += 1
                    self._move_artifact_to_loading_zone(art, Alliance.BLUE if is_red else Alliance.RED)

        # Gate
        if push:
            is_red = robot.alliance == Alliance.RED
            gate = self.state.red_gate if is_red else self.state.blue_gate
            ramp = self.state.red_ramp if is_red else self.state.blue_ramp
            opp = Alliance.BLUE if is_red else Alliance.RED
            
            if math.hypot(gate.x - robot.x, gate.y - robot.y) < cfg.scoring.GATE_PUSH_RANGE and gate.cooldown_remaining <= 0 and gate.is_closed:
                gate.is_closed = False
                gate.cooldown_remaining = cfg.scoring.GATE_COOLDOWN
                for art in ramp.artifacts:
                    art.classified = False
                    self._move_artifact_to_loading_zone(art, opp)
                ramp.artifacts.clear()

    # ------------------------------
    # SCORING & OBS
    # ------------------------------

    def _assess_auto_pattern_end_of_auto(self):
        self.state.red_pattern_auto_matches = self.state.red_ramp.count_pattern_matches(self.state.motif)
        self.state.blue_pattern_auto_matches = self.state.blue_ramp.count_pattern_matches(self.state.motif)

    def _assess_teleop_pattern_end_of_match(self):
        self.state.red_pattern_teleop_matches = self.state.red_ramp.count_pattern_matches(self.state.motif)
        self.state.blue_pattern_teleop_matches = self.state.blue_ramp.count_pattern_matches(self.state.motif)

    def _update_scores(self):
        if self.state.final_scores_locked: return
        cfg = self.cfg.scoring
        for alliance in [Alliance.RED, Alliance.BLUE]:
            bd = self.state.red_score_breakdown if alliance == Alliance.RED else self.state.blue_score_breakdown
            for k in bd: bd[k] = 0
            
            for r in self.state.robots:
                if r.alliance == alliance and r.leave_earned: bd["leave"] += cfg.LEAVE_POINTS
            
            if alliance == Alliance.RED:
                bd["classified"] = self.state.red_classified_count * cfg.CLASSIFIED_POINTS
                bd["overflow"] = self.state.red_overflow_count * cfg.OVERFLOW_POINTS
                bd["foul"] = self.state.blue_auto_contact_fouls * cfg.MINOR_FOUL_POINTS
                if self.state.period != GamePeriod.AUTONOMOUS:
                    bd["pattern"] = self.state.red_pattern_auto_matches * cfg.PATTERN_MATCH_POINTS
                self.state.red_score = sum(bd.values())
            else:
                bd["classified"] = self.state.blue_classified_count * cfg.CLASSIFIED_POINTS
                bd["overflow"] = self.state.blue_overflow_count * cfg.OVERFLOW_POINTS
                bd["foul"] = self.state.red_auto_contact_fouls * cfg.MINOR_FOUL_POINTS
                if self.state.period != GamePeriod.AUTONOMOUS:
                    bd["pattern"] = self.state.blue_pattern_auto_matches * cfg.PATTERN_MATCH_POINTS
                self.state.blue_score = sum(bd.values())

    def _final_scoring(self):
        if self.state.final_scores_locked: return
        self._update_scores()
        self._assess_teleop_pattern_end_of_match()
        cfg = self.cfg.scoring
        f = self.cfg.field

        for alliance in [Alliance.RED, Alliance.BLUE]:
            is_red = (alliance == Alliance.RED)
            bd = self.state.red_score_breakdown if is_red else self.state.blue_score_breakdown
            depot_seg = f.RED_DEPOT_SEG if is_red else f.BLUE_DEPOT_SEG
            
            # Base
            robots = [r for r in self.state.robots if r.alliance == alliance]
            full = sum(1 for r in robots if r.in_base_full)
            part = sum(1 for r in robots if r.in_base_partial and not r.in_base_full)
            base_pts = full * cfg.BASE_FULL + part * cfg.BASE_PARTIAL
            if full >= 2: base_pts += cfg.BASE_BOTH_BONUS
            bd["base"] = base_pts

            # Depot
            (ax, ay), (bx, by) = depot_seg
            tape_half = f.LAUNCH_LINE_TAPE_WIDTH / 2.0
            art_r = self.cfg.physics.ARTIFACT_DIAMETER / 2.0
            d_count = 0
            for art in self.state.artifacts:
                if self._point_to_segment_distance(art.x, art.y, ax, ay, bx, by) <= (tape_half + art_r + 1e-9):
                    d_count += 1
            for r in self.state.robots:
                rr = self._robot_rect(r, f.ROBOT_SIDE)
                if self._segment_distance_to_rect((ax, ay), (bx, by), rr) <= (tape_half + 1e-9):
                    d_count += len(r.artifacts_held)
            bd["depot"] = d_count * cfg.DEPOT_POINTS

            # Pattern Total
            auto_m = self.state.red_pattern_auto_matches if is_red else self.state.blue_pattern_auto_matches
            tele_m = self.state.red_pattern_teleop_matches if is_red else self.state.blue_pattern_teleop_matches
            bd["pattern"] = (auto_m + tele_m) * cfg.PATTERN_MATCH_POINTS

            if is_red: self.state.red_score = sum(bd.values())
            else: self.state.blue_score = sum(bd.values())
        
        self.state.final_scores_locked = True

    def _check_base_zones(self):
        f = self.cfg.field
        for r in self.state.robots:
            bx, by = (f.RED_BASE_X, f.RED_BASE_Y) if r.alliance == Alliance.RED else (f.BLUE_BASE_X, f.BLUE_BASE_Y)
            half = f.ROBOT_SIDE / 2.0
            rl, rr, rb, rt = r.x - half, r.x + half, r.y - half, r.y + half
            r.in_base_full = (rl >= bx[0] and rr <= bx[1] and rb >= by[0] and rt <= by[1])
            r.in_base_partial = (rr > bx[0] and rl < bx[1] and rt > by[0] and rb < by[1])

    def _get_obs(self) -> np.ndarray:
        robot = self.state.robots[self.controlled_robot_idx]
        nx, ny, min_d = 72.0, 72.0, float('inf')
        for a in self.state.artifacts:
            if 0 <= a.x <= self.cfg.field.FIELD_SIZE and 0 <= a.y <= self.cfg.field.FIELD_SIZE:
                d = math.hypot(a.x - robot.x, a.y - robot.y)
                if d < min_d: min_d, nx, ny = d, a.x, a.y
        
        goal_pos = self.cfg.field.RED_GOAL_POS if robot.alliance == Alliance.RED else self.cfg.field.BLUE_GOAL_POS
        ramp = self.state.red_ramp if robot.alliance == Alliance.RED else self.state.blue_ramp
        
        p_flag = {GamePeriod.AUTONOMOUS:0, GamePeriod.TRANSITION:1, GamePeriod.TELEOPERATED:2, GamePeriod.ENDED:3}[self.state.period]
        
        base = [robot.x, robot.y, robot.angle, float(len(robot.artifacts_held)), nx, ny, goal_pos[0], goal_pos[1], float(ramp.count()), self.state.time_elapsed, float(p_flag)]
        
        others = []
        for i, r in enumerate(self.state.robots):
            if i != self.controlled_robot_idx:
                others.append((math.hypot(r.x-robot.x, r.y-robot.y), r.x-robot.x, r.y-robot.y))
        others.sort(key=lambda t: t[0])
        others_flat = []
        for _, dx, dy in others[:3]: others_flat.extend([dx, dy])
        while len(others_flat) < 6: others_flat.extend([0.0, 0.0])

        held = [0.0]*3
        for i, a in enumerate(robot.artifacts_held[:3]): held[i] = 1.0 if a.color == ArtifactColor.PURPLE else 2.0
        
        return np.array(base + others_flat + held + [float(ramp.count_pattern_matches(self.state.motif))], dtype=np.float32)

    def _get_info(self) -> dict:
        # Base info
        info = {
            "red_score": self.state.red_score,
            "blue_score": self.state.blue_score,
            "period": self.state.period.value,
            "time": self.state.time_elapsed,
            "motif": self.state.motif,
            "red_pattern": self.state.red_ramp.pattern(),
            "blue_pattern": self.state.blue_ramp.pattern(),
            "red_breakdown": dict(self.state.red_score_breakdown),
            "blue_breakdown": dict(self.state.blue_score_breakdown),
            "red_auto_contact_fouls": self.state.red_auto_contact_fouls,
            "blue_auto_contact_fouls": self.state.blue_auto_contact_fouls,
        }

        # ------------------------------------------------------------
        # Diagnostics: expose internal counters so trainers/callbacks can log them
        # ------------------------------------------------------------
        diag_keys = [
            "auto_diag_score_red", "auto_diag_score_blue",
            "auto_diag_pattern_points_red", "auto_diag_pattern_points_blue",
            "auto_diag_classified_points_red", "auto_diag_classified_points_blue",
            "auto_diag_overflow_points_red", "auto_diag_overflow_points_blue",
            "auto_diag_leave_red", "auto_diag_leave_blue",
            "auto_diag_steps_red", "auto_diag_steps_blue",
            "auto_diag_stuck_steps_red", "auto_diag_stuck_steps_blue",
            "auto_diag_spin_steps_red", "auto_diag_spin_steps_blue",
            "auto_diag_collisions_red", "auto_diag_collisions_blue",
            "auto_diag_pick_success_red", "auto_diag_pick_success_blue",
            "auto_diag_shot_attempts_red", "auto_diag_shot_attempts_blue",
            "auto_diag_shot_scored_red", "auto_diag_shot_scored_blue",
            "auto_diag_illegal_throws_red", "auto_diag_illegal_throws_blue",
            "auto_diag_fouls_red", "auto_diag_fouls_blue",
        ]

        for k in diag_keys:
            info[k] = float(getattr(self.state, k, 0.0))

        # Helpful derived metrics (avoid division by zero)
        info["auto_diag_shot_acc_red"] = info["auto_diag_shot_scored_red"] / max(1.0, info["auto_diag_shot_attempts_red"])
        info["auto_diag_shot_acc_blue"] = info["auto_diag_shot_scored_blue"] / max(1.0, info["auto_diag_shot_attempts_blue"])

        info["auto_diag_stuck_ratio_red"] = info["auto_diag_stuck_steps_red"] / max(1.0, info["auto_diag_steps_red"])
        info["auto_diag_stuck_ratio_blue"] = info["auto_diag_stuck_steps_blue"] / max(1.0, info["auto_diag_steps_blue"])

        info["auto_diag_spin_ratio_red"] = info["auto_diag_spin_steps_red"] / max(1.0, info["auto_diag_steps_red"])
        info["auto_diag_spin_ratio_blue"] = info["auto_diag_spin_steps_blue"] / max(1.0, info["auto_diag_steps_blue"])

                # ------------------------------------------------------------
        # HERO-only diagnostics (controlled robot only)
        # ------------------------------------------------------------
        info["hero_steps"] = float(getattr(self, "hero_steps", 0.0))
        info["hero_stuck_steps"] = float(getattr(self, "hero_stuck_steps", 0.0))
        info["hero_spin_steps"] = float(getattr(self, "hero_spin_steps", 0.0))
        info["hero_collisions"] = float(getattr(self, "hero_collisions", 0.0))
        info["hero_contact_fouls"] = float(getattr(self, "hero_contact_fouls", 0.0))
        info["hero_pick_success"] = float(getattr(self, "hero_pick_success", 0.0))
        info["hero_shot_attempts"] = float(getattr(self, "hero_shot_attempts", 0.0))
        info["hero_shot_scored"] = float(getattr(self, "hero_shot_scored", 0.0))
        info["hero_illegal_throws"] = float(getattr(self, "hero_illegal_throws", 0.0))

        info["hero_stuck_ratio"] = info["hero_stuck_steps"] / max(1.0, info["hero_steps"])
        info["hero_spin_ratio"] = info["hero_spin_steps"] / max(1.0, info["hero_steps"])
        info["hero_shot_acc"] = info["hero_shot_scored"] / max(1.0, info["hero_shot_attempts"])


        return info

    # --------------------------------------------------------
    # Reward Shaping Logic (Checks Both X and Y Bounds)
    # --------------------------------------------------------
    def _calculate_reward(self) -> float:
        robot = self.state.robots[self.controlled_robot_idx]
        reward = 0.0
        if not hasattr(self, "_prev_hero_stuck_steps"):
            self._init_prev_hero_counters()
        score_delta = (self.state.red_score - self._last_red_score) if robot.alliance == Alliance.RED else (self.state.blue_score - self._last_blue_score)
        reward += score_delta * self.reward_w.score_delta

        
        if len(robot.artifacts_held) < 3:
            nearest_dist = float('inf')
            for artifact in self.state.artifacts:
                if (0.0 <= artifact.x <= self.cfg.field.FIELD_SIZE and
                    0.0 <= artifact.y <= self.cfg.field.FIELD_SIZE):
                    dist = math.hypot(artifact.x - robot.x, artifact.y - robot.y)
                    if dist < nearest_dist:
                        nearest_dist = dist

            if nearest_dist < float('inf'):
                # ✅ Guard: don't do (inf - nearest_dist) on the first step
                if math.isfinite(self._prev_dist_to_artifact) and nearest_dist < self._prev_dist_to_artifact:
                                reward += self.reward_w.approach_artifact * (self._prev_dist_to_artifact - nearest_dist)
                self._prev_dist_to_artifact = nearest_dist

        if len(robot.artifacts_held) > self._prev_artifacts_held:
            reward += self.reward_w.held_gain
        self._prev_artifacts_held = len(robot.artifacts_held)

        # --------------------------------------------------------
        # Hero diagnostics shaping (per-step deltas)
        # --------------------------------------------------------
        d_stuck = self.hero_stuck_steps - self._prev_hero_stuck_steps
        if d_stuck:
            reward -= self.reward_w.stuck_step * float(d_stuck)
        self._prev_hero_stuck_steps = self.hero_stuck_steps

        d_spin = self.hero_spin_steps - self._prev_hero_spin_steps
        if d_spin:
            reward -= self.reward_w.spin_step * float(d_spin)
        self._prev_hero_spin_steps = self.hero_spin_steps

        d_contact = self.hero_contact_fouls - self._prev_hero_contact_fouls
        if d_contact:
            reward -= self.reward_w.contact_foul * float(d_contact)
        self._prev_hero_contact_fouls = self.hero_contact_fouls

        d_illegal = self.hero_illegal_throws - self._prev_hero_illegal_throws
        if d_illegal:
            reward -= self.reward_w.illegal_throw * float(d_illegal)
        self._prev_hero_illegal_throws = self.hero_illegal_throws

        d_pick = self.hero_pick_success - self._prev_hero_pick_success
        if d_pick:
            reward += self.reward_w.pick_success * float(d_pick)
        self._prev_hero_pick_success = self.hero_pick_success

        d_attempt = self.hero_shot_attempts - self._prev_hero_shot_attempts
        if d_attempt:
            reward -= self.reward_w.shot_attempt * float(d_attempt)
        self._prev_hero_shot_attempts = self.hero_shot_attempts

        d_scored = self.hero_shot_scored - self._prev_hero_shot_scored
        if d_scored:
            reward += self.reward_w.shot_scored * float(d_scored)
        self._prev_hero_shot_scored = self.hero_shot_scored


        self._last_red_score = self.state.red_score
        self._last_blue_score = self.state.blue_score

        if not math.isfinite(reward):
            reward = 0.0
        # Small movement shaping to prevent "do nothing" collapse
        moved = math.hypot(robot.x - self._hero_prev_x, robot.y - self._hero_prev_y)
        reward += 0.01 * moved
        self._hero_prev_x = float(robot.x)
        self._hero_prev_y = float(robot.y)


        return float(reward)

    # ------------------------------
    # PYGAME RENDERER
    # ------------------------------

    def render(self):
        """Render (human mode) via src.pygame_renderer.PygameRenderer."""
        if self.render_mode != "human":
            return None
        if getattr(self, "_renderer", None) is None:
            from src.pygame_renderer import PygameRenderer
            self._renderer = PygameRenderer(self)
        return self._renderer.render()
    def close(self):
        r = getattr(self, "_renderer", None)
        if r is not None:
            try:
                r.close()
            finally:
                self._renderer = None

# ============================================================
# ENVIRONMENT FACTORY
# ============================================================

def make_decode_env(
    *,
    render_mode: str | None = None,
    cfg: Config | None = None,
    reward_weights: RewardWeights | None = None,
    npc_policy_fn=None,
    hero_level: AILevel = AILevel.SMART,
    opp_level: AILevel = AILevel.SMART,
    controlled_robot_idx: int = 0,
) -> "DecodeEnv":
    """
    Single source of truth for constructing DecodeEnv with consistent defaults.

    - Demo: render_mode="human", npc_policy_fn=simple_scripted_policy
    - Train: render_mode=None, npc_policy_fn=simple_scripted_policy (NPCs only)
    - Eval: render_mode="human" + load model and step policy actions

    NOTE: This function does NOT call reset(). Call env.reset(seed=...) at the call site
    so Gym/SB3 control seeding correctly.
    """
    if npc_policy_fn is None:
        from src.scripted_ai import simple_scripted_policy as npc_policy_fn

    env = DecodeEnv(cfg=cfg, render_mode=render_mode, reward_weights=reward_weights)


    # Who is controlled by the external agent (PPO) vs scripted NPC policy.
    env.controlled_robot_idx = int(controlled_robot_idx)

    # Scripted policy for non-controlled robots (NPCs).
    env.npc_policy_fn = npc_policy_fn

    # Default AI levels (demo sliders can override these at runtime).
    # Index mapping in this env:
    #   0 = HERO, 1 = TEAM, 2 = OPP1, 3 = OPP2
    try:
        env.ai_levels[0] = hero_level
        env.ai_levels[1] = hero_level
        env.ai_levels[2] = opp_level
        env.ai_levels[3] = opp_level
    except Exception:
        # If ai_levels structure changes later, we don't want construction to explode.
        pass

    return env


def make_decode_vec_env(
    *,
    n_envs: int = 8,
    seed: int | None = None,
    cfg: Config | None = None,
    reward_weights: RewardWeights | None = None,
    npc_policy_fn=None,
    hero_level: AILevel = AILevel.SMART,
    opp_level: AILevel = AILevel.SMART,
    controlled_robot_idx: int = 0,
    vecnormalize: bool = True,
    norm_obs: bool = True,
    norm_reward: bool = True,
    clip_obs: float = 10.0,
):
    """
    Factory for SB3 VecEnv + optional VecNormalize.

    Keeps all env construction centralized so training/eval runs are consistent.
    """
    try:
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    except ImportError:
        raise RuntimeError("stable-baselines3>=2.0.0 required for make_decode_vec_env()")

    n_envs = int(n_envs)

    def _make_thunk(rank: int):
        def _init():
            env = make_decode_env(
                render_mode=None,
                cfg=cfg,
                reward_weights=reward_weights,
                npc_policy_fn=npc_policy_fn,
                hero_level=hero_level,
                opp_level=opp_level,
                controlled_robot_idx=controlled_robot_idx,
            )
            return env
        return _init

    vec = DummyVecEnv([_make_thunk(i) for i in range(n_envs)])

    # Seed the vectorized env (SB3 will pass per-env seeds into reset()).
    if seed is not None:
        vec.seed(int(seed))

    if vecnormalize:
        vec = VecNormalize(vec, norm_obs=norm_obs, norm_reward=norm_reward, clip_obs=float(clip_obs))

    return vec

# ============================================================
# TRAINING
# ============================================================

def train_decode(total_timesteps: int = 100_000):
    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    except ImportError:
        raise RuntimeError("stable-baselines3>=2.0.0 required")

    env = make_decode_vec_env(
        n_envs=1,
        seed=None,
        cfg=None,
        reward_weights=None,
        npc_policy_fn=None,
        hero_level=AILevel.SMART,
        opp_level=AILevel.SMART,
        controlled_robot_idx=0,
        vecnormalize=True,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
    )

    model = PPO(
        "MlpPolicy", 
        env, 
        verbose=1, 
        learning_rate=3e-4,
        ent_coef=0.01,
        batch_size=64,
    )

    print(f"Training for {total_timesteps} steps...")
    try:
        model.learn(total_timesteps=total_timesteps)
    except KeyboardInterrupt:
        print("\nTraining interrupted by user. Attempting to save partial progress...")

    # --- NEW ROBUST SAVING LOGIC ---
 # 1. Identify where this script is (Dojo/src/engines/)
    script_path = os.path.abspath(__file__)
    script_dir = os.path.dirname(script_path)
    
    # 2. Navigate UP two levels to reach the main Dojo folder
    # One '..' gets you to src/, the second '..' gets you to Dojo/
    dojo_root = os.path.abspath(os.path.join(script_dir, "..", ".."))
    
    # 3. Build the target path: Dojo/outputs/models
    target_dir = os.path.join(dojo_root, "outputs", "models")
    
    print(f"Targeting Dojo Root: {dojo_root}")
    print(f"Checking for directory: {target_dir}")
    os.makedirs(target_dir, exist_ok=True)

    # 4. Set the full file paths
    model_path = os.path.join(target_dir, "decode_ppo")
    stats_path = os.path.join(target_dir, "vec_normalize.pkl")

    print("Attempting to save files...")
    model.save(model_path)
    env.save(stats_path)
    
    # 5. Verification
    if os.path.exists(stats_path):
        print(f"SUCCESS! Files saved in: {target_dir}")
    else:
        # If it fails, we print the script's current location to help you debug
        print(f"ERROR: Could not save. Script is running from: {script_dir}")
        print("Check if the network drive allows folder creation.")
    
    env.close()
# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    # Pull the scripted NPC policy from its new module location
    from src.scripted_ai import simple_scripted_policy

    import sys

    print("\n" + "="*60)
    print(" DECODE FTC 2025-2026 - ENVIRONMENT LAUNCHER")
    print("="*60)
    print("Select Mode:")
    print("  [1] DEMO  - Watch the scripted AI play a match")
    print("  [2] TRAIN - Train an agent using PPO (Stable Baselines3)")
    print("  [3] EXIT")
    print("-" * 60)
    
    choice = input("Enter choice (1-3): ").strip()

    # --- Seed Configuration (Optional) ---
    seed_val = None
    if choice in ["1", "2"]:
        s_input = input("Enter Random Seed (or press Enter for random): ").strip()
        if s_input.isdigit():
            seed_val = int(s_input)
            print(f"-> Using Seed: {seed_val}")
        else:
            print("-> Using Random Seed")

    if choice == "1":
        # --- DEMO MODE ---
        print("\nStarting Demo Mode...")
        env = DecodeEnv(render_mode="human")
        env = make_decode_env(
            render_mode="human",
            cfg=None,
            reward_weights=None,
            npc_policy_fn=simple_scripted_policy,
            hero_level=AILevel.SMART,
            opp_level=AILevel.SMART,
            controlled_robot_idx=0,
        )

        # Pass the seed here
        obs, info = env.reset(seed=seed_val)

        print("\n" + "=" * 70)
        print("DECODE GAME DEMO v3.2 - SLIDER UI")
        print("=" * 70)
        print("MOTIF:", info['motif'])
        print("-" * 70)
        print("CONTROLS:")
        print("  Use the sliders at the bottom of the window to change AI levels.")
        print("=" * 70)

        try:
            for step in range(20000):
                hero = env.state.robots[env.controlled_robot_idx]
                
                # Execute Policy with Debug Output AND AI Level
                action = simple_scripted_policy(
                    hero, env.state, env.cfg, 
                    launch_legal_fn=env._launch_is_legal, 
                    launch_legal_at_fn=env._launch_is_legal_at,
                    level=env.ai_levels[env.controlled_robot_idx],
                    debug_out=env.hero_debug_info
                )
                
                obs, reward, terminated, truncated, info = env.step(action)
                env.render()

                if terminated or truncated:
                    print("\n" + "=" * 70)
                    print("GAME ENDED!")
                    print(f"Final: Red {info['red_score']} - Blue {info['blue_score']}")
                    print(f"\nRED breakdown: {info['red_breakdown']}")
                    print(f"BLUE breakdown: {info['blue_breakdown']}")
                    print(f"\nPatterns (MOTIF: {info['motif']}):")
                    print(f"  Expected: {info['motif'] * 3}")
                    print(f"  RED:      {info['red_pattern']}")
                    print(f"  BLUE:     {info['blue_pattern']}")
                    print("=" * 70)
                    
                    print("\nRestarting in 3 seconds...")
                    time.sleep(3.0)
    
                    # Reset for new game
                    obs, info = env.reset(seed=seed_val)
                    print(f"\nNew MOTIF: {info['motif']} → Pattern: {info['motif'] * 3}\n")
                    # Continue loop instead of break

        except KeyboardInterrupt:
            print("\nDemo interrupted.")
        finally:
            env.close()

    elif choice == "2":
        # --- TRAIN MODE ---
        print("\nStarting Training Mode...")
        
        # Set global seeds if provided
        if seed_val is not None:
            random.seed(seed_val)
            np.random.seed(seed_val)
            try:
                import torch
                torch.manual_seed(seed_val)
            except ImportError:
                pass

        try:
            steps = int(input("Enter training timesteps (default 100000): ") or 100000)
            train_decode(total_timesteps=steps)
        except ValueError:
            print("Invalid number. using default 100,000.")
            train_decode(total_timesteps=100000)

    elif choice == "3":
        print("Exiting.")
        sys.exit()

    else:
        print("Invalid choice. Please run again and select 1, 2, or 3.")