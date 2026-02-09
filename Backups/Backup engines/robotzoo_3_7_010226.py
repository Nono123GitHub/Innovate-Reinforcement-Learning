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
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import pygame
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
# CONFIGURATION
# ============================================================

@dataclass(frozen=True)
class FieldConfig:
    """Field geometry following official DECODE specifications."""
    FIELD_SIZE: float = 144.0
    TILE_SIZE: float = 24.0

    # Robot footprint
    ROBOT_SIDE: float = 16.0
    ROBOT_RADIUS: float = 9.0

    # GOAL positions
    BLUE_GOAL_POS: Tuple[float, float] = (12.0, 132.0)
    RED_GOAL_POS: Tuple[float, float] = (132.0, 132.0)

    # RAMP rectangles
    BLUE_RAMP_RECT: Tuple[float, float, float, float] = (0.0, 72.0, 8.0, 72.0)
    RED_RAMP_RECT: Tuple[float, float, float, float] = (136.0, 72.0, 8.0, 72.0)

    # BASE ZONES
    RED_BASE_X: Tuple[float, float] = (30.0, 48.0)
    RED_BASE_Y: Tuple[float, float] = (24.0, 42.0)
    BLUE_BASE_X: Tuple[float, float] = (96.0, 114.0)
    BLUE_BASE_Y: Tuple[float, float] = (24.0, 42.0)

    # LOADING ZONES
    RED_LOADING_RECT: Tuple[float, float, float, float] = (0.0, 0.0, 24.0, 24.0)
    BLUE_LOADING_RECT: Tuple[float, float, float, float] = (120.0, 0.0, 24.0, 24.0)

    # DEPOT
    BLUE_DEPOT_RECT: Tuple[float, float, float, float] = (0.0, 120.0, 24.0, 24.0)
    RED_DEPOT_RECT: Tuple[float, float, float, float] = (120.0, 120.0, 24.0, 24.0)

    # DEPOT tape
    BLUE_DEPOT_SEG: Tuple[Tuple[float, float], Tuple[float, float]] = ((0.0, 120.0), (24.0, 144.0))
    RED_DEPOT_SEG: Tuple[Tuple[float, float], Tuple[float, float]] = ((120.0, 144.0), (144.0, 120.0))

    # GATE ZONE
    BLUE_GATE_POS: Tuple[float, float] = (8.0, 72.0)
    RED_GATE_POS: Tuple[float, float] = (136.0, 72.0)

    # Alliance areas
    ALLIANCE_AREA_WIDTH: float = 32.5
    ALLIANCE_AREA_HEIGHT: float = 96.0

    # Spike marks
    SPIKE_MARK_GROUP_CENTERS: Tuple[Tuple[float, float], ...] = (
        (36.0, 36.0), (108.0, 36.0),
        (36.0, 60.0), (108.0, 60.0),
        (36.0, 84.0), (108.0, 84.0),
    )
    GROUP_SPACING: float = 6.0

    # Launch lines and zones
    LAUNCH_LINE_Y: float = 72.0
    LAUNCH_LINE_TAPE_WIDTH: float = 1.0
    
    TOP_LAUNCH_TRI: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]] = ((24.0, 144.0), (120.0, 144.0), (72.0, 72.0))
    BOTTOM_LAUNCH_TRI: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]] = ((48.0, 0.0), (96.0, 0.0), (72.0, 24.0))

    LAUNCH_LINE_SEGMENTS: Tuple[Tuple[Tuple[float, float], Tuple[float, float]], ...] = (
        ((24.0, 144.0), (72.0, 72.0)),
        ((120.0, 144.0), (72.0, 72.0)),
        ((48.0, 0.0), (72.0, 24.0)),
        ((96.0, 0.0), (72.0, 24.0)),
        ((0.0, 120.0), (24.0, 144.0)),
        ((120.0, 144.0), (144.0, 120.0)),
    )

    MIDLINE_X: float = 72.0


@dataclass(frozen=True)
class PhysicsConfig:
    """Physics and timing parameters."""
    AUTO_TIME: float = 30.0
    TELEOP_TIME: float = 120.0
    TRANSITION_TIME: float = 8.0
    DT: float = 0.1

    MOVE_SPEED: float = 48.0
    TURN_SPEED: float = 4.0
    MOMENTUM_FACTOR: float = 0.2

    PICKUP_RANGE: float = 8.0
    LAUNCH_RANGE: float = 60.0
    LAUNCH_ANGLE_TOLERANCE: float = 0.4

    COLLISION_RADIUS: float = 9.0
    ARTIFACT_DIAMETER: float = 5.0


@dataclass(frozen=True)
class ScoringConfig:
    """Official DECODE scoring rules."""
    MAX_ARTIFACTS_HELD: int = 3
    RAMP_CAPACITY: int = 9

    LEAVE_POINTS: int = 3
    CLASSIFIED_POINTS: int = 3
    OVERFLOW_POINTS: int = 1
    DEPOT_POINTS: int = 1
    PATTERN_MATCH_POINTS: int = 2

    MINOR_FOUL_POINTS: int = 5

    BASE_PARTIAL: int = 5
    BASE_FULL: int = 10
    BASE_BOTH_BONUS: int = 10

    GATE_PUSH_RANGE: float = 12.0
    GATE_COOLDOWN: float = 3.0


@dataclass(frozen=True)
class Config:
    field: FieldConfig = None
    physics: PhysicsConfig = None
    scoring: ScoringConfig = None

    def __init__(self):
        object.__setattr__(self, "field", FieldConfig())
        object.__setattr__(self, "physics", PhysicsConfig())
        object.__setattr__(self, "scoring", ScoringConfig())

    def validate(self) -> None:
        assert self.field.FIELD_SIZE > 0


# ============================================================
# GAME STATE CLASSES
# ============================================================

class GamePeriod(Enum):
    AUTONOMOUS = "auto"
    TRANSITION = "transition"
    TELEOPERATED = "teleop"
    ENDED = "ended"


class ArtifactColor(Enum):
    PURPLE = "P"
    GREEN = "G"


class Alliance(Enum):
    RED = "red"
    BLUE = "blue"


class AILevel(Enum):
    """AI difficulty levels for scripted policies."""
    RANDOM = 0    # Random valid actions
    BASIC = 1     # Simple greedy (1 ball at a time)
    SMART = 2     # Pattern-aware, 3-ball collection, nearby check
    EXPERT = 3    # Full strategic AI with endgame awareness


@dataclass
class Artifact:
    color: ArtifactColor
    x: float
    y: float
    classified: bool = False
    overflow: bool = False
    in_depot: bool = False
    scored_period: Optional[GamePeriod] = None
    alliance_scored: Optional[Alliance] = None
    pre_staged: bool = False
    side: Optional[Alliance] = None


@dataclass
class Robot:
    alliance: Alliance
    robot_id: int
    x: float
    y: float
    angle: float = 0.0

    velocity_x: float = 0.0
    velocity_y: float = 0.0
    angular_velocity: float = 0.0

    desired_v: float = 0.0
    desired_w: float = 0.0

    artifacts_held: List[Artifact] = None
    started_on_launch_line: bool = False
    leave_earned: bool = False

    in_base_partial: bool = False
    in_base_full: bool = False

    def __post_init__(self):
        if self.artifacts_held is None:
            object.__setattr__(self, "artifacts_held", [])


@dataclass
class Gate:
    alliance: Alliance
    x: float
    y: float
    is_closed: bool = True
    cooldown_remaining: float = 0.0


@dataclass
class Ramp:
    alliance: Alliance
    artifacts: List[Artifact] = None

    def __post_init__(self):
        if self.artifacts is None:
            object.__setattr__(self, "artifacts", [])

    def count(self) -> int:
        return len(self.artifacts)

    def is_full(self) -> bool:
        return self.count() >= 9

    def pattern(self) -> str:
        return "".join(a.color.value for a in self.artifacts)

    def get_expected_pattern(self, motif: str) -> str:
        return motif * 3

    def count_pattern_matches(self, motif: str) -> int:
        expected = self.get_expected_pattern(motif)
        matches = 0
        for i, artifact in enumerate(self.artifacts):
            if i < len(expected) and artifact.color.value == expected[i]:
                matches += 1
        return matches


@dataclass
class GameState:
    config: Config
    time_elapsed: float = 0.0
    period: GamePeriod = GamePeriod.AUTONOMOUS

    artifacts: List[Artifact] = None
    robots: List[Robot] = None

    red_ramp: Ramp = None
    blue_ramp: Ramp = None
    red_gate: Gate = None
    blue_gate: Gate = None

    motif: str = ""
    
    red_classified_count: int = 0
    blue_classified_count: int = 0
    red_overflow_count: int = 0
    blue_overflow_count: int = 0

    red_pattern_auto_matches: int = 0
    blue_pattern_auto_matches: int = 0
    red_pattern_teleop_matches: int = 0
    blue_pattern_teleop_matches: int = 0

    final_scores_locked: bool = False

    red_auto_contact_fouls: int = 0
    blue_auto_contact_fouls: int = 0

    red_score: int = 0
    blue_score: int = 0

    red_score_breakdown: Dict[str, int] = None
    blue_score_breakdown: Dict[str, int] = None

    # ------------------------------------------------------------
    # AUTO/TRANSITION DIAGNOSTICS (for scoreboard/analysis only)
    # These counters accumulate during AUTONOMOUS + TRANSITION and
    # are frozen when TELEOP begins (so TELEOP doesn't pollute them).
    # ------------------------------------------------------------
    auto_diag_locked: bool = False

    # Frozen snapshots captured at start of TELEOP
    auto_diag_score_red: int = 0
    auto_diag_score_blue: int = 0
    auto_diag_pattern_points_red: int = 0
    auto_diag_pattern_points_blue: int = 0
    auto_diag_classified_points_red: int = 0
    auto_diag_classified_points_blue: int = 0
    auto_diag_overflow_points_red: int = 0
    auto_diag_overflow_points_blue: int = 0
    auto_diag_leave_red: bool = False
    auto_diag_leave_blue: bool = False
    auto_diag_fouls_red: int = 0   # fouls COMMITTED by red (count)
    auto_diag_fouls_blue: int = 0  # fouls COMMITTED by blue (count)

    # Accumulators (only updated during AUTO+TRANSITION)
    auto_diag_shot_attempts_red: int = 0
    auto_diag_shot_attempts_blue: int = 0
    auto_diag_shot_scored_red: int = 0
    auto_diag_shot_scored_blue: int = 0
    auto_diag_pick_success_red: int = 0
    auto_diag_pick_success_blue: int = 0
    auto_diag_steps_red: int = 0
    auto_diag_steps_blue: int = 0
    auto_diag_stuck_steps_red: int = 0
    auto_diag_stuck_steps_blue: int = 0
    auto_diag_collisions_red: int = 0
    auto_diag_collisions_blue: int = 0

    auto_diag_spin_steps_red: int = 0
    auto_diag_spin_steps_blue: int = 0
    auto_diag_illegal_throws_red: int = 0
    auto_diag_illegal_throws_blue: int = 0

    def __post_init__(self):
        if self.artifacts is None:
            object.__setattr__(self, "artifacts", [])
        if self.robots is None:
            object.__setattr__(self, "robots", [])
        if self.red_ramp is None:
            object.__setattr__(self, "red_ramp", Ramp(Alliance.RED))
        if self.blue_ramp is None:
            object.__setattr__(self, "blue_ramp", Ramp(Alliance.BLUE))
        if self.red_gate is None:
            f = self.config.field
            object.__setattr__(self, "red_gate", Gate(Alliance.RED, f.RED_GATE_POS[0], f.RED_GATE_POS[1]))
        if self.blue_gate is None:
            f = self.config.field
            object.__setattr__(self, "blue_gate", Gate(Alliance.BLUE, f.BLUE_GATE_POS[0], f.BLUE_GATE_POS[1]))
        if self.red_score_breakdown is None:
            object.__setattr__(self, "red_score_breakdown", {
                "leave": 0, "classified": 0, "overflow": 0,
                "depot": 0, "pattern": 0, "base": 0, "foul": 0
            })
        if self.blue_score_breakdown is None:
            object.__setattr__(self, "blue_score_breakdown", {
                "leave": 0, "classified": 0, "overflow": 0,
                "depot": 0, "pattern": 0, "base": 0, "foul": 0
            })

# ============================================================
# UI UTILS (SLIDER CLASS)
# ============================================================

class Slider:
    def __init__(self, x, y, w, h, min_val, max_val, initial_val, label, color):
        self.rect = pygame.Rect(x, y, w, h)
        self.min_val = min_val
        self.max_val = max_val
        self.value = initial_val
        self.label = label
        self.color = color
        self.dragging = False
        
        # Precompute value steps (0, 1, 2, 3)
        self.step_width = w / (max_val - min_val)

    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN:
            if self.rect.collidepoint(event.pos):
                self.dragging = True
                self._update_value(event.pos[0])
        elif event.type == pygame.MOUSEBUTTONUP:
            self.dragging = False
        elif event.type == pygame.MOUSEMOTION:
            if self.dragging:
                self._update_value(event.pos[0])

    def _update_value(self, mouse_x):
        rel_x = mouse_x - self.rect.x
        rel_x = max(0, min(rel_x, self.rect.width))
        # Snap to nearest integer step
        raw_val = (rel_x / self.rect.width) * (self.max_val - self.min_val) + self.min_val
        self.value = int(round(raw_val))

    def draw(self, screen, font):
        # Draw Label
        lbl_surf = font.render(f"{self.label}: {AILevel(self.value).name}", True, (255, 255, 255))
        screen.blit(lbl_surf, (self.rect.x, self.rect.y - 20))

        # Draw Track
        pygame.draw.rect(screen, (60, 60, 60), self.rect, border_radius=4)
        
        # Draw Ticks and Markings
        for i in range(self.min_val, self.max_val + 1):
            # Calculate accurate position (0.0 to 1.0)
            pct = (i - self.min_val) / (self.max_val - self.min_val)
            tx = self.rect.x + (pct * self.rect.width)
            
            # Draw tick line
            pygame.draw.line(screen, (200, 200, 200), (tx, self.rect.y + self.rect.height), (tx, self.rect.y + self.rect.height + 6), 2)
            
            # Draw number marking (0, 1, 2, 3)
            num_surf = font.render(str(i), True, (150, 150, 150))
            # Center the number under the tick
            screen.blit(num_surf, (tx - num_surf.get_width() // 2, self.rect.y + self.rect.height + 8))
            
            # Use step centers for handle logic, but draw ticks evenly
            # To render nicely, let's just place handle based on value
            pass

        # Draw Handle
        handle_x = self.rect.x + (self.value - self.min_val) / (self.max_val - self.min_val) * self.rect.width
        handle_rect = pygame.Rect(handle_x - 6, self.rect.y - 4, 12, self.rect.height + 8)
        pygame.draw.rect(screen, self.color, handle_rect, border_radius=2)
        pygame.draw.rect(screen, (255, 255, 255), handle_rect, 1, border_radius=2)

# ============================================================
# ENVIRONMENT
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
        self.screen = None
        self.clock = None
        self.font = None
        self.small_font = None
        
        # Rendering Scale & Offset
        self.RENDER_SCALE = 5.0
        self.RENDER_OFFSET_X = 50.0
        self.RENDER_OFFSET_Y = 180.0
        
        # Window size calculation
        self.window_width = int((self.cfg.field.FIELD_SIZE + self.cfg.field.ALLIANCE_AREA_WIDTH * 2) * self.RENDER_SCALE) + 100
        self.window_height = int(self.cfg.field.FIELD_SIZE * self.RENDER_SCALE) + 200

        # --- SLIDER UI INIT ---
        # We'll initialize them in render() once pygame is ready or init dummy here
        self.slider_red = None
        self.slider_blue = None

        # --- STATIC FIELD BACKGROUND CACHE (for fast rendering) ---
        self._static_bg = None
        self._static_bg_key = None
        self._static_bg_dirty = True

    # ------------------------------
    # HELPERS
    # ------------------------------
    
    def _to_screen(self, x: float, y: float) -> Tuple[int, int]:
        """Convert Field (x,y) to Screen (px, py). Field origin: Bottom-Left."""
        sx = int((x + self.cfg.field.ALLIANCE_AREA_WIDTH) * self.RENDER_SCALE + self.RENDER_OFFSET_X)
        sy = int((self.cfg.field.FIELD_SIZE - y) * self.RENDER_SCALE + self.RENDER_OFFSET_Y)
        return sx, sy

    def _to_screen_rect(self, x: float, y: float, w: float, h: float) -> Tuple[int, int, int, int]:
        # Top-left in screen coords corresponds to (x, y+h) in field coords (since field Y is up, screen Y is down)
        top_left_x, top_left_y = self._to_screen(x, y + h)
        width_px = int(w * self.RENDER_SCALE)
        height_px = int(h * self.RENDER_SCALE)
        return (top_left_x, top_left_y, width_px, height_px)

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

    def _draw_text(self, text, x, y, color, size=15, rotation=0, surface=None):
        """Draws text at FIELD coordinate (x, y) with optional rotation."""
        if not hasattr(self, "_font_cache"): self._font_cache = {}
        if size not in self._font_cache:
            self._font_cache[size] = pygame.font.SysFont("monospace", size, bold=True)
        
        font = self._font_cache[size]
        surf = font.render(text, True, color)
        if rotation != 0:
            surf = pygame.transform.rotate(surf, rotation)
        
        rect = surf.get_rect()
        screen_pos = self._to_screen(x, y)
        rect.center = screen_pos
        dst = self.screen if surface is None else surface
        dst.blit(surf, rect)

    def _get_ui_font(self, name: str, size: int, bold: bool = False):
        """Cached pygame SysFont getter for HUD/UI rendering."""
        if not hasattr(self, "_ui_font_cache"):
            self._ui_font_cache = {}
        key = (name, int(size), bool(bold))
        if key not in self._ui_font_cache:
            self._ui_font_cache[key] = pygame.font.SysFont(name, int(size), bold=bool(bold))
        return self._ui_font_cache[key]


    def _draw_dashed_line(self, color, start_pos, end_pos, width=1, dash_len=10, surface=None):
        dst = self.screen if surface is None else surface
        x1, y1 = start_pos
        x2, y2 = end_pos
        dl = dash_len
        if x1 == x2: # Vertical
            y_coords = [y for y in range(min(y1, y2), max(y1, y2), dl * 2)]
            for y in y_coords:
                pygame.draw.line(dst, color, (x1, y), (x1, min(y + dl, max(y1, y2))), width)
        elif y1 == y2: # Horizontal
            x_coords = [x for x in range(min(x1, x2), max(x1, x2), dl * 2)]
            for x in x_coords:
                pygame.draw.line(dst, color, (x, y1), (min(x + dl, max(x1, x2)), y1), width)

    def _draw_dashed_rect(self, color, rect, width=1, surface=None):
        x, y, w, h = rect
        self._draw_dashed_line(color, (x, y), (x + w, y), width, surface=surface)
        self._draw_dashed_line(color, (x + w, y), (x + w, y + h), width, surface=surface)
        self._draw_dashed_line(color, (x + w, y + h), (x, y + h), width, surface=surface)
        self._draw_dashed_line(color, (x, y + h), (x, y), width, surface=surface)

    def _ensure_static_bg(self):
        """Build (or rebuild) cached static background for the field."""
        if self.screen is None:
            return
        key = (self.window_width, self.window_height, float(self.RENDER_SCALE), float(self.RENDER_OFFSET_X), float(self.RENDER_OFFSET_Y))
        if self._static_bg is None or self._static_bg_key != key or self._static_bg_dirty:
            self._build_static_bg()
            self._static_bg_key = key
            self._static_bg_dirty = False

    def _build_static_bg(self):
        """Render all static field artwork to an offscreen surface."""
        bg = pygame.Surface((self.window_width, self.window_height)).convert()
        bg.fill(self.COLORS.get("BLACK", (0, 0, 0)))

        f = self.cfg.field

        # --- DRAW FIELD PERIMETER ---
        fx, fy, fw, fh = self._to_screen_rect(0, 0, f.FIELD_SIZE, f.FIELD_SIZE)
        pygame.draw.rect(bg, self.COLORS["FIELD"], (fx, fy, fw, fh))
        pygame.draw.rect(bg, self.COLORS["WHITE"], (fx, fy, fw, fh), 2)

        # Grid lines
        for i in range(0, int(f.FIELD_SIZE) + 1, int(f.TILE_SIZE)):
            p1 = self._to_screen(i, 0)
            p2 = self._to_screen(i, f.FIELD_SIZE)
            pygame.draw.line(bg, self.COLORS["GRAY"], p1, p2, 1)
            p3 = self._to_screen(0, i)
            p4 = self._to_screen(f.FIELD_SIZE, i)
            pygame.draw.line(bg, self.COLORS["GRAY"], p3, p4, 1)

        # Midline (Dashed)
        mp1 = self._to_screen(f.MIDLINE_X, 0)
        mp2 = self._to_screen(f.MIDLINE_X, f.FIELD_SIZE)
        self._draw_dashed_line(self.COLORS["WHITE"], mp1, mp2, 3, surface=bg)

        # --- DRAW ALLIANCE AREAS (Transparent + Labels) ---
        overlay = pygame.Surface((self.window_width, self.window_height), pygame.SRCALPHA)

        # Red Alliance Area
        ra_rect = self._to_screen_rect(-f.ALLIANCE_AREA_WIDTH, 0, f.ALLIANCE_AREA_WIDTH, f.ALLIANCE_AREA_HEIGHT)
        pygame.draw.rect(overlay, (*self.COLORS["RED_DARK"][:3], 100), ra_rect)
        pygame.draw.rect(bg, self.COLORS["RED"], ra_rect, 2)

        # Blue Alliance Area
        ba_rect = self._to_screen_rect(f.FIELD_SIZE, 0, f.ALLIANCE_AREA_WIDTH, f.ALLIANCE_AREA_HEIGHT)
        pygame.draw.rect(overlay, (*self.COLORS["BLUE_DARK"][:3], 100), ba_rect)
        pygame.draw.rect(bg, self.COLORS["BLUE"], ba_rect, 2)

        
        # --- ALLIANCE AREA LABELS (Rotated) ---
        self._draw_text("ALLIANCE AREA RED", -f.ALLIANCE_AREA_WIDTH/2, f.ALLIANCE_AREA_HEIGHT/2, self.COLORS["WHITE"], 12, rotation=90, surface=bg)
        self._draw_text("ALLIANCE AREA BLUE", f.FIELD_SIZE + f.ALLIANCE_AREA_WIDTH/2, f.ALLIANCE_AREA_HEIGHT/2, self.COLORS["WHITE"], 12, rotation=90, surface=bg)

# --- GOALS & DEPOTS & RAMPS ---
        br_rect = self._to_screen_rect(*f.BLUE_RAMP_RECT)
        rr_rect = self._to_screen_rect(*f.RED_RAMP_RECT)

        pygame.draw.rect(bg, self.COLORS["GRAY"], br_rect)
        pygame.draw.rect(bg, self.COLORS["BLUE"], br_rect, 2)
        self._draw_text("RAMP", f.BLUE_RAMP_RECT[0]+4, f.BLUE_RAMP_RECT[1]+36, self.COLORS["WHITE"], 10, rotation=90, surface=bg)

        pygame.draw.rect(bg, self.COLORS["GRAY"], rr_rect)
        pygame.draw.rect(bg, self.COLORS["RED"], rr_rect, 2)
        self._draw_text("RAMP", f.RED_RAMP_RECT[0]+4, f.RED_RAMP_RECT[1]+36, self.COLORS["WHITE"], 10, rotation=90, surface=bg)

        # Goals
        blue_goal_rect = (0.0, 132.0, 12.0, 12.0)
        bg_rect = self._to_screen_rect(*blue_goal_rect)
        pygame.draw.rect(bg, self.COLORS["BLUE_DARK"], bg_rect)
        pygame.draw.rect(bg, self.COLORS["BLUE"], bg_rect, 2)
        self._draw_text("GOAL", 6, 138, self.COLORS["WHITE"], 8, surface=bg)
        self._draw_text("DEPOT", 16, 124, self.COLORS["DEPOT_LBL_BLUE"], 8, surface=bg)

        red_goal_rect = (132.0, 132.0, 12.0, 12.0)
        rg_rect = self._to_screen_rect(*red_goal_rect)
        pygame.draw.rect(bg, self.COLORS["RED_DARK"], rg_rect)
        pygame.draw.rect(bg, self.COLORS["RED"], rg_rect, 2)
        self._draw_text("GOAL", 138, 138, self.COLORS["WHITE"], 8, surface=bg)
        self._draw_text("DEPOT", 128, 124, self.COLORS["DEPOT_LBL_RED"], 8, surface=bg)

        # Bases
        rb_tuple = self._to_screen_rect(f.RED_BASE_X[0], f.RED_BASE_Y[0], f.RED_BASE_X[1]-f.RED_BASE_X[0], f.RED_BASE_Y[1]-f.RED_BASE_Y[0])
        rx, ry, rw, rh = rb_tuple
        surf_red = pygame.Surface((rw, rh), pygame.SRCALPHA)
        surf_red.fill((*self.COLORS["RED"], 60))
        bg.blit(surf_red, (rx, ry))
        self._draw_dashed_rect(self.COLORS["RED"], rb_tuple, 2, surface=bg)
        self._draw_text("BASE", (f.RED_BASE_X[0]+f.RED_BASE_X[1])/2, (f.RED_BASE_Y[0]+f.RED_BASE_Y[1])/2+4, self.COLORS["RED"], 10, surface=bg)
        self._draw_text("RED", (f.RED_BASE_X[0]+f.RED_BASE_X[1])/2, (f.RED_BASE_Y[0]+f.RED_BASE_Y[1])/2-4, self.COLORS["RED"], 10, surface=bg)

        bb_tuple = self._to_screen_rect(f.BLUE_BASE_X[0], f.BLUE_BASE_Y[0], f.BLUE_BASE_X[1]-f.BLUE_BASE_X[0], f.BLUE_BASE_Y[1]-f.BLUE_BASE_Y[0])
        bx, by, bw, bh = bb_tuple
        surf_blue = pygame.Surface((bw, bh), pygame.SRCALPHA)
        surf_blue.fill((*self.COLORS["BLUE"], 60))
        bg.blit(surf_blue, (bx, by))
        self._draw_dashed_rect(self.COLORS["BLUE"], bb_tuple, 2, surface=bg)
        self._draw_text("BASE", (f.BLUE_BASE_X[0]+f.BLUE_BASE_X[1])/2, (f.BLUE_BASE_Y[0]+f.BLUE_BASE_Y[1])/2+4, self.COLORS["BLUE"], 10, surface=bg)
        self._draw_text("BLUE", (f.BLUE_BASE_X[0]+f.BLUE_BASE_X[1])/2, (f.BLUE_BASE_Y[0]+f.BLUE_BASE_Y[1])/2-4, self.COLORS["BLUE"], 10, surface=bg)

        # Loading zones
        rlz_rect = self._to_screen_rect(*f.RED_LOADING_RECT)
        pygame.draw.rect(overlay, (*self.COLORS["RED"][:3], 80), rlz_rect)
        pygame.draw.rect(bg, self.COLORS["RED"], rlz_rect, 2)
        self._draw_text("LOADING", f.RED_LOADING_RECT[0]+6, f.RED_LOADING_RECT[1]+6, self.COLORS["WHITE"], 9, surface=bg)

        blz_rect = self._to_screen_rect(*f.BLUE_LOADING_RECT)
        pygame.draw.rect(overlay, (*self.COLORS["BLUE"][:3], 80), blz_rect)
        pygame.draw.rect(bg, self.COLORS["BLUE"], blz_rect, 2)
        self._draw_text("LOADING", f.BLUE_LOADING_RECT[0]+6, f.BLUE_LOADING_RECT[1]+6, self.COLORS["WHITE"], 9, surface=bg)

        # Start lines (optional; older FieldConfig versions may not define them)
        if hasattr(f, "BLUE_START_LINE") and hasattr(f, "RED_START_LINE"):
            p1 = self._to_screen(f.BLUE_START_LINE[0][0], f.BLUE_START_LINE[0][1])
            p2 = self._to_screen(f.BLUE_START_LINE[1][0], f.BLUE_START_LINE[1][1])
            pygame.draw.line(bg, self.COLORS["BLUE"], p1, p2, 4)
            p3 = self._to_screen(f.RED_START_LINE[0][0], f.RED_START_LINE[0][1])
            p4 = self._to_screen(f.RED_START_LINE[1][0], f.RED_START_LINE[1][1])
            pygame.draw.line(bg, self.COLORS["RED"], p3, p4, 4)
        else:
            # Fallback: draw thin start lines along the bottom edge of each BASE zone (visual only)
            try:
                y_red = float(f.RED_BASE_Y[0])
                y_blue = float(f.BLUE_BASE_Y[0])
                p3 = self._to_screen(float(f.RED_BASE_X[0]), y_red)
                p4 = self._to_screen(float(f.RED_BASE_X[1]), y_red)
                pygame.draw.line(bg, self.COLORS["RED"], p3, p4, 3)
                p1 = self._to_screen(float(f.BLUE_BASE_X[0]), y_blue)
                p2 = self._to_screen(float(f.BLUE_BASE_X[1]), y_blue)
                pygame.draw.line(bg, self.COLORS["BLUE"], p1, p2, 3)
            except Exception:
                pass

        # Launch zones
        def draw_poly(pts):
            scr_pts = [self._to_screen(x, y) for x, y in pts]
            pygame.draw.polygon(overlay, self.COLORS["YELLOW_ALPHA"], scr_pts)

        draw_poly(f.TOP_LAUNCH_TRI)
        draw_poly(f.BOTTOM_LAUNCH_TRI)

        # Apply overlays
        bg.blit(overlay, (0, 0))

        self._draw_text("LAUNCH ZONE", 72, 110, self.COLORS["WHITE"], 12, surface=bg)
        self._draw_text("LAUNCH", 72, 8, self.COLORS["WHITE"], 10, surface=bg)

        # Launch lines (Tape)
        for p1, p2 in f.LAUNCH_LINE_SEGMENTS:
            sp1 = self._to_screen(*p1)
            sp2 = self._to_screen(*p2)
            pygame.draw.line(bg, self.COLORS["TAPE"], sp1, sp2, 3)

        self._static_bg = bg


    def render(self):
        if self.render_mode != "human": return
        
        # Init Pygame on first render call
        if self.screen is None:
            pygame.init()
            pygame.display.set_caption("DECODE FTC 2025-2026 (PyGame)")
            self.screen = pygame.display.set_mode((self.window_width, self.window_height))
            self.clock = pygame.time.Clock()
            self.font = pygame.font.SysFont("monospace", 15, bold=True)
            self.small_font = pygame.font.SysFont("monospace", 12)
            
        # --- INIT SLIDERS (Above Alliance Areas) ---
        if self.slider_red is None or self.slider_blue is None:
            slider_w = 120  # Shortened width
            slider_h = 10

            # Calculate Screen Y for the "top" of the alliance boxes (Field Y=ALLIANCE_AREA_HEIGHT)
            # We subtract extra pixels to float above the box
            _, area_top_y = self._to_screen(0, self.cfg.field.ALLIANCE_AREA_HEIGHT)
            y_pos = area_top_y - 50

            # Calculate Center X for Red Area (Left Side)
            red_center_x, _ = self._to_screen(-self.cfg.field.ALLIANCE_AREA_WIDTH / 2, 0)

            # Calculate Center X for Blue Area (Right Side)
            blue_center_x, _ = self._to_screen(self.cfg.field.FIELD_SIZE + self.cfg.field.ALLIANCE_AREA_WIDTH / 2, 0)

            # Red/Hero Slider (Left, over Red Area)
            self.slider_red = Slider(
                red_center_x - slider_w // 2, y_pos, slider_w, slider_h,
                0, 3, self.ai_levels[0].value,
                "HERO AI", self.COLORS["RED"]
            )

            # Blue/Opponent Slider (Right, over Blue Area)
            self.slider_blue = Slider(
                blue_center_x - slider_w // 2, y_pos, slider_w, slider_h,
                0, 3, self.ai_levels[2].value,
                "OPP AI", self.COLORS["BLUE"]
            )

        # Keep slider thumbs synced to current levels when not dragging
        if self.slider_red is not None and not self.slider_red.dragging:
            self.slider_red.value = int(self.ai_levels[0].value)
        if self.slider_blue is not None and not self.slider_blue.dragging:
            self.slider_blue.value = int(self.ai_levels[2].value)

        # Handle Window Events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                sys.exit()
            
            # Pass events to sliders
            if self.slider_red: self.slider_red.handle_event(event)
            if self.slider_blue: self.slider_blue.handle_event(event)

        # Update AI Levels from Sliders
        if self.slider_red:
            new_lvl = AILevel(self.slider_red.value)
            self.ai_levels[0] = new_lvl # Hero
            self.ai_levels[1] = new_lvl # Team
        
        if self.slider_blue:
            new_lvl = AILevel(self.slider_blue.value)
            self.ai_levels[2] = new_lvl # Opp1
            self.ai_levels[3] = new_lvl # Opp2

        # Fill Background
        self.screen.fill(self.COLORS["BG"])
        
        f = self.cfg.field

        # --- DRAW STATIC BACKGROUND (cached) ---
        self._ensure_static_bg()
        if self._static_bg is not None:
            self.screen.blit(self._static_bg, (0, 0))

                # --- OBELISK & 2-ROW STATS HUD ---
        
        # 1. Draw Central Obelisk 
        #    Tip at y=165, Base at y=155
        obelisk_pts = [(72, 165), (66, 155), (78, 155)]
        scr_obelisk = [self._to_screen(x,y) for x,y in obelisk_pts]
        
        pygame.draw.polygon(self.screen, self.COLORS["WHITE"], scr_obelisk)
        pygame.draw.polygon(self.screen, self.COLORS["BLACK"], scr_obelisk, 2)
        
        # Obelisk Text (Motif)
        self._draw_text(self.state.motif, 72, 158, self.COLORS["BLACK"], 14)
        self._draw_text("OBELISK", 72, 152, self.COLORS["WHITE"], 10)
        # 2. Define Rows (Labels + 2 team rows)
        # Top row = RED, second row = BLUE (easier side-by-side comparison)
        y_red_row = self._to_screen(0, 162)[1]
        y_blue_row = self._to_screen(0, 153)[1]
        y_label = y_red_row - 24

        # Move this diagnostic scoreboard closer to the field
        diag_y_shift = 24
        y_red_row += diag_y_shift
        y_blue_row += diag_y_shift
        y_label += diag_y_shift

        font_val = self._get_ui_font("Arial", 20, bold=True)
        font_lbl = self._get_ui_font("Arial", 12, bold=True)

        def _fmt_pct(x: float) -> str:
            return f"{int(round(x))}%"

        # Use frozen AUTO+TRANSITION snapshots in TELEOP; live values during AUTO/TRANSITION
        if self.state.auto_diag_locked:
            score_red = self.state.auto_diag_score_red
            score_blue = self.state.auto_diag_score_blue
            pattern_pts_red = self.state.auto_diag_pattern_points_red
            pattern_pts_blue = self.state.auto_diag_pattern_points_blue
            classified_pts_red = self.state.auto_diag_classified_points_red
            classified_pts_blue = self.state.auto_diag_classified_points_blue
            overflow_pts_red = self.state.auto_diag_overflow_points_red
            overflow_pts_blue = self.state.auto_diag_overflow_points_blue
            leave_red = self.state.auto_diag_leave_red
            leave_blue = self.state.auto_diag_leave_blue
            fouls_red = self.state.auto_diag_fouls_red
            fouls_blue = self.state.auto_diag_fouls_blue
        else:
            score_red = int(self.state.red_score)
            score_blue = int(self.state.blue_score)
            pattern_pts_red = int(self.state.red_score_breakdown.get("pattern", 0))
            pattern_pts_blue = int(self.state.blue_score_breakdown.get("pattern", 0))
            classified_pts_red = int(self.state.red_score_breakdown.get("classified", 0))
            classified_pts_blue = int(self.state.blue_score_breakdown.get("classified", 0))
            overflow_pts_red = int(self.state.red_score_breakdown.get("overflow", 0))
            overflow_pts_blue = int(self.state.blue_score_breakdown.get("overflow", 0))
            leave_red = bool(self.state.red_score_breakdown.get("leave", 0) > 0)
            leave_blue = bool(self.state.blue_score_breakdown.get("leave", 0) > 0)
            fouls_red = int(self.state.red_auto_contact_fouls) + int(self.state.auto_diag_illegal_throws_red)
            fouls_blue = int(self.state.blue_auto_contact_fouls) + int(self.state.auto_diag_illegal_throws_blue)

        shots_red = int(self.state.auto_diag_shot_attempts_red)
        shots_blue = int(self.state.auto_diag_shot_attempts_blue)
        scored_red = int(self.state.auto_diag_shot_scored_red)
        scored_blue = int(self.state.auto_diag_shot_scored_blue)

        picks_red = int(self.state.auto_diag_pick_success_red)
        picks_blue = int(self.state.auto_diag_pick_success_blue)

        # Goals% = successful scored launches / tries
        goals_red = (100.0 * scored_red / max(1, shots_red)) if shots_red > 0 else 0.0
        goals_blue = (100.0 * scored_blue / max(1, shots_blue)) if shots_blue > 0 else 0.0

        # Classified% = classified launch points / (classified + overflow) launch points
        launch_pts_red = classified_pts_red + overflow_pts_red
        launch_pts_blue = classified_pts_blue + overflow_pts_blue
        class_red = (100.0 * classified_pts_red / max(1, launch_pts_red)) if launch_pts_red > 0 else 0.0
        class_blue = (100.0 * classified_pts_blue / max(1, launch_pts_blue)) if launch_pts_blue > 0 else 0.0

        # Pattern% = pattern points / total score
        patt_red = (100.0 * pattern_pts_red / max(1, score_red)) if score_red > 0 else 0.0
        patt_blue = (100.0 * pattern_pts_blue / max(1, score_blue)) if score_blue > 0 else 0.0

        # Pathfinding% (higher is better): combines no-progress (stuck/jitter), spin-in-place, and collisions
        def _pathfinding_pct(steps: int, stuck: int, spin: int, colls: int) -> float:
            if steps <= 0:
                return 100.0
            stuck_rate = stuck / steps  # 0..1
            spin_rate = spin / steps    # 0..1


            # Collisions are counted per-robot-step and can exceed 1; normalize and clamp.
            # Harsher: treat ~0.4 collision-counts per robot-step as "max bad".
            coll_norm = min(1.0, colls / max(1.0, steps * 0.4))

            # Weighted penalty (harsher collisions): collisions and spin are both heavily penalized,
            # with collisions slightly worse to create clearer separation in AUTO.
            penalty = 0.15 * stuck_rate + 0.425 * spin_rate + 0.425 * coll_norm
            penalty = max(0.0, min(1.0, penalty))

            good = max(0.0, min(1.0, 1.0 - penalty))
            return max(0.0, min(100.0, 100.0 * (good ** 3)))

        # Pathfinding% for each alliance (computed from AUTO/TRANSITION diagnostics counters)
        steps_red = int(self.state.auto_diag_steps_red)
        steps_blue = int(self.state.auto_diag_steps_blue)
        stuck_red = int(self.state.auto_diag_stuck_steps_red)
        stuck_blue = int(self.state.auto_diag_stuck_steps_blue)
        spin_red = int(self.state.auto_diag_spin_steps_red)
        spin_blue = int(self.state.auto_diag_spin_steps_blue)
        colls_red = int(self.state.auto_diag_collisions_red)
        colls_blue = int(self.state.auto_diag_collisions_blue)

        # Keep variable names used below (historically "fric_*") for display formatting
        fric_red = _pathfinding_pct(steps_red, stuck_red, spin_red, colls_red)
        fric_blue = _pathfinding_pct(steps_blue, stuck_blue, spin_blue, colls_blue)

        # Cell draw helper: label + red value + blue value
        def draw_diag_cell(label: str, red_val: Any, blue_val: Any, x_center: float):
            lbl_surf = font_lbl.render(label, True, self.COLORS["WHITE"])
            lbl_rect = lbl_surf.get_rect(center=(x_center, y_label))
            self.screen.blit(lbl_surf, lbl_rect)

            r_surf = font_val.render(str(red_val), True, self.COLORS["RED"])
            r_rect = r_surf.get_rect(center=(x_center, y_red_row + 8))
            self.screen.blit(r_surf, r_rect)

            b_surf = font_val.render(str(blue_val), True, self.COLORS["BLUE"])
            b_rect = b_surf.get_rect(center=(x_center, y_blue_row + 8))
            self.screen.blit(b_surf, b_rect)

        # Leave (count of robots that earned leave)
        leave_red_count  = sum(1 for r in self.state.robots if r.alliance == Alliance.RED  and r.leave_earned)
        leave_blue_count = sum(1 for r in self.state.robots if r.alliance == Alliance.BLUE and r.leave_earned)

        leave_red_txt  = f"{leave_red_count}/2"
        leave_blue_txt = f"{leave_blue_count}/2"

        # Left of obelisk (visual left-to-right): TRIES, GOALS, PATHFIND, FOULS
        # NOTE: left side is drawn from the obelisk outward, so lists are reversed to match on-screen order.
        left_labels   = ["FOULS #", "PATHFIND %", "GOALS %", "TRIES #"]
        left_red_vals = [fouls_red, _fmt_pct(fric_red), _fmt_pct(goals_red), shots_red]
        left_blue_vals= [fouls_blue, _fmt_pct(fric_blue), _fmt_pct(goals_blue), shots_blue]


        # Right of obelisk: Leave, Pick, Quality, Pattern
        right_labels = ["LEAVE", "PICK #", "CLASSIFIED %", "PATTERN %"]
        right_red_vals = [leave_red_txt, picks_red, _fmt_pct(class_red), _fmt_pct(patt_red)]
        right_blue_vals = [leave_blue_txt, picks_blue, _fmt_pct(class_blue), _fmt_pct(patt_blue)]

        col_spacing = 86

        tri_left_x = self._to_screen(66, 155)[0]
        tri_right_x = self._to_screen(78, 155)[0]
        start_left = tri_left_x - 30
        start_right = tri_right_x + 30

        for i, lbl in enumerate(left_labels):
            x = start_left - (i * col_spacing)
            draw_diag_cell(lbl, left_red_vals[i], left_blue_vals[i], x)

        for i, lbl in enumerate(right_labels):
            x = start_right + (i * col_spacing)
            draw_diag_cell(lbl, right_red_vals[i], right_blue_vals[i], x)


        # --- GATE LEVERS ---
        lever_len = 24.0
        by = f.BLUE_GATE_POS[1]
        ry = f.RED_GATE_POS[1]
        p1 = self._to_screen(0, by)
        p2 = self._to_screen(lever_len, by)
        pygame.draw.line(self.screen, self.COLORS["BLUE"], p1, p2, 4)
        
        p3 = self._to_screen(f.FIELD_SIZE - lever_len, ry)
        p4 = self._to_screen(f.FIELD_SIZE, ry)
        pygame.draw.line(self.screen, self.COLORS["RED"], p3, p4, 4)


# --- ARTIFACTS ---
        
        # --- PATTERN MATCH VISUALIZATION STRIPS ---
        def draw_pattern_strip(ramp, x_offset, side_sign):
            # side_sign: 1 for Blue (draw to right), -1 for Red (draw to left)
            
            # 1. Get the full expected pattern string for the capacity (9 slots)
            full_target = (self.state.motif * 3)[:9]
            
            # 2. Iterate through all 9 slots
            for i in range(9):
                # Calculate Y position (matches your ramp logic: 75 + i*5 field coords)
                y_field = 75 + i * 5
                
                # Determine Expected Color
                expected_char = full_target[i]
                is_purple = (expected_char == "P")
                target_col = self.COLORS["PURPLE"] if is_purple else self.COLORS["GREEN"]
                
                # Calculate Screen Position for the "Ghost" Indicator
                # We place it 8 units away from the ramp edge
                x_guide_field = x_offset + (8 * side_sign)
                guide_pos = self._to_screen(x_guide_field, y_field)
                
                # Check if this slot is actually filled
                is_filled = i < len(ramp.artifacts)
                
                if is_filled:
                    # --- FILLED SLOT: SHOW MATCH STATUS ---
                    actual_art = ramp.artifacts[i]
                    actual_char = actual_art.color.value
                    is_match = (actual_char == expected_char)
                    
                    # Ball Position (center of the ramp)
                    ball_pos = self._to_screen(x_offset, y_field)
                    
                    if is_match:
                        # MATCH: Draw a satisfying Green connection
                        pygame.draw.line(self.screen, self.COLORS["GREEN"], ball_pos, guide_pos, 3)
                        # Small dot on the guide
                        pygame.draw.circle(self.screen, self.COLORS["GREEN"], guide_pos, 3)
                    else:
                        # MISMATCH: Draw a Red 'X' or warning line
                        pygame.draw.line(self.screen, self.COLORS["RED"], ball_pos, guide_pos, 3)
                        pygame.draw.circle(self.screen, self.COLORS["RED"], guide_pos, 3)
                        
                else:
                    # --- EMPTY SLOT: SHOW GHOST TARGET ---
                    # Draw a faded/hollow ring to tell the player "Put this color here"
                    # We use a thinner line to indicate it's a "ghost"
                    pygame.draw.circle(self.screen, target_col, guide_pos, 4, 1)

        # Draw Strips for both ramps
        # Blue Ramp (x=4 center): Draw guides to the Right (+1)
        draw_pattern_strip(self.state.blue_ramp, 4.0, 1)
        
        # Red Ramp (x=140 center): Draw guides to the Left (-1)
        draw_pattern_strip(self.state.red_ramp, 140.0, -1)
  

        rad_px = int((self.cfg.physics.ARTIFACT_DIAMETER / 2.0) * self.RENDER_SCALE)
        for art in self.state.artifacts:
            if 0 <= art.x <= f.FIELD_SIZE and 0 <= art.y <= f.FIELD_SIZE:
                c = self.COLORS["PURPLE"] if art.color == ArtifactColor.PURPLE else self.COLORS["GREEN"]
                pos = self._to_screen(art.x, art.y)
                pygame.draw.circle(self.screen, c, pos, rad_px)
                pygame.draw.circle(self.screen, self.COLORS["WHITE"], pos, rad_px, 1)

        # Ramp Artifacts
        def draw_ramp_arts(ramp, x_base):
            expected = ramp.get_expected_pattern(self.state.motif)
            for i, art in enumerate(ramp.artifacts):
                c = self.COLORS["PURPLE"] if art.color == ArtifactColor.PURPLE else self.COLORS["GREEN"]
                y_pos = 75 + i * 5
                pos = self._to_screen(x_base, y_pos)
                edge = self.COLORS["GOLD"] if i < len(expected) and art.color.value == expected[i] else self.COLORS["WHITE"]
                pygame.draw.circle(self.screen, c, pos, rad_px)
                pygame.draw.circle(self.screen, edge, pos, rad_px, 2)
        
        draw_ramp_arts(self.state.blue_ramp, 4.0)
        draw_ramp_arts(self.state.red_ramp, 140.0)

# --- ROBOTS (FINAL CORRECTED VERSION) ---
        robot_px = int(f.ROBOT_SIDE * self.RENDER_SCALE)
        half_px = robot_px // 2
        # Use artifact radius if defined earlier, else default to 4
        rad_px = int(2.0 * self.RENDER_SCALE) 
        
        for i, r in enumerate(self.state.robots):
            # Create surface for Robot Body
            surf = pygame.Surface((robot_px, robot_px), pygame.SRCALPHA)
            color = self.COLORS["RED"] if r.alliance == Alliance.RED else self.COLORS["BLUE"]
            edge = self.COLORS["BLACK"]
            
            # 1. Robot Body (Rounded)
            corner_rad = int(robot_px * 0.2) 
            pygame.draw.rect(surf, color, (0, 0, robot_px, robot_px), border_radius=corner_rad)
            pygame.draw.rect(surf, edge, (0, 0, robot_px, robot_px), 4, border_radius=corner_rad)

            # 2. Logic Split: HERO vs NPC
            if i == self.controlled_robot_idx:
                # --- HERO (Cartoon Details, NO pointer line, NO text) ---
                # Treads
                tread_h = int(robot_px * 0.15)
                pygame.draw.rect(surf, (40, 40, 40), (2, 2, robot_px-4, tread_h), border_radius=2)
                pygame.draw.rect(surf, (40, 40, 40), (2, robot_px-2-tread_h, robot_px-4, tread_h), border_radius=2)
                
                # Eyes
                eye_sz = int(robot_px * 0.12)
                eye_x = int(robot_px * 0.65)
                eye_y_top = int(robot_px * 0.3)
                eye_y_bot = int(robot_px * 0.7) - eye_sz
                pygame.draw.rect(surf, self.COLORS["WHITE"], (eye_x, eye_y_top, eye_sz, eye_sz))
                pygame.draw.rect(surf, self.COLORS["WHITE"], (eye_x, eye_y_bot, eye_sz, eye_sz))
                
                # Antenna
                ant_x = int(robot_px * 0.4)
                pygame.draw.line(surf, (200, 200, 200), (ant_x, half_px), (ant_x, half_px - 8), 2)
                # Hardcoded Yellow to prevent KeyError
                pygame.draw.circle(surf, (255, 255, 0), (ant_x, half_px - 8), 3)
            
            else:
                # --- NPC (Standard, Black Pointer Line) ---
                center = (half_px, half_px)
                end = (robot_px - 4, half_px) 
                pygame.draw.line(surf, self.COLORS["YELLOW_ALPHA"], center, end, 3)

            # 3. Rotate & Blit Body
            rotated_surf = pygame.transform.rotate(surf, math.degrees(r.angle))
            rect = rotated_surf.get_rect()
            screen_pos = self._to_screen(r.x, r.y)
            rect.center = screen_pos
            self.screen.blit(rotated_surf, rect)

            # 4. Draw Held Artifacts (Restored your original Global Coords logic)
            if hasattr(r, "artifacts_held"):
                for j, art in enumerate(r.artifacts_held[:3]):
                    # Determine color safely
                    c = self.COLORS["PURPLE"] if art.color == ArtifactColor.PURPLE else self.COLORS["GREEN"]
                    
                    # Calculate position relative to robot center
                    lx = (j - 1) * 4.0
                    ly = -4.0
                    
                    # Rotate local offsets by robot angle to get global offsets
                    cx = r.x + (lx * math.cos(r.angle) - ly * math.sin(r.angle))
                    cy = r.y + (lx * math.sin(r.angle) + ly * math.cos(r.angle))
                    
                    # Convert to screen
                    art_screen_pos = self._to_screen(cx, cy)
                    pygame.draw.circle(self.screen, c, art_screen_pos, rad_px)
                    pygame.draw.circle(self.screen, self.COLORS["WHITE"], art_screen_pos, rad_px, 1)

            # 5. ID Label (Restored Original Naming Logic)
            if i != self.controlled_robot_idx:
                # Use the original list logic you had:
                # Index 0=HERO (skipped), 1=TEAM, 2=OPP1, 3=OPP2
                label_list = ["HERO", "", "OPP1", "OPP2"]
                label = f"R{i}" if i >= len(label_list) else label_list[i]
                
                txt = self.small_font.render(label, True, self.COLORS["WHITE"])
                self.screen.blit(txt, (screen_pos[0]-10, screen_pos[1]-10))

        # --- HUD & DISPLAY ---
                
            # TOP CENTER: Timer & State (Trapezoid Background)
            cx = self.window_width // 2
            hud_height = 45
            trap_w_top = 240
            trap_w_bot = 180
                
            # Draw tech-style trapezoid
            poly_pts = [
                (cx - trap_w_top // 2, 0),
                (cx + trap_w_top // 2, 0),
                (cx + trap_w_bot // 2, hud_height),
                (cx - trap_w_bot // 2, hud_height)
                ]
            pygame.draw.polygon(self.screen, (40, 40, 40), poly_pts)
            pygame.draw.polygon(self.screen, self.COLORS["WHITE"], poly_pts, 2)
                
            # Draw Time/Period Text
            time_left = max(0, (self.cfg.physics.AUTO_TIME + self.cfg.physics.TRANSITION_TIME + self.cfg.physics.TELEOP_TIME) - self.state.time_elapsed)
            min_sec = f"{int(time_left // 60)}:{int(time_left % 60):02d}"
            label = f"{self.state.period.name} | {min_sec}"
                
            # Helper to draw centered text on top UI
            t_surf = self.font.render(label, True, self.COLORS["WHITE"])
            self.screen.blit(t_surf, (cx - t_surf.get_width() // 2, 12))

            # FPS (centered under timer)
            fps_txt = f"FPS: {int(self.clock.get_fps())}"
            fps_font = self._get_ui_font("monospace", 12, bold=True)   # or self.font / self.small_font
            fps_surf = fps_font.render(fps_txt, True, self.COLORS["WHITE"])
            self.screen.blit(fps_surf, (cx - fps_surf.get_width() // 2, 28))

            # 2. SCORE PANELS with DELTA
            score_w, score_h = 120, 60
            gap = 12  # spacing from trapezoid

            def draw_score_panel(x, y, team_name, team_color, score, delta):
                # Panel Background
                w, h = score_w, score_h
                rect = pygame.Rect(x, y, w, h)
                pygame.draw.rect(self.screen, (20, 20, 20), rect, border_radius=8)
                pygame.draw.rect(self.screen, team_color, rect, 2, border_radius=8)

                # Score (Large)
                font_big = self._get_ui_font("monospace", 32, bold=True)
                txt = font_big.render(str(score), True, team_color)
                self.screen.blit(txt, (x + w//2 - txt.get_width()//2, y + 5))

                # Delta (Small, with +/-)
                if delta != 0:
                    sym = "+" if delta > 0 else ""
                    col = self.COLORS["GREEN"] if delta > 0 else self.COLORS["RED"]
                    d_str = f"{sym}{delta}"
                    font_sm = self._get_ui_font("monospace", 16, bold=True)
                    d_txt = font_sm.render(d_str, True, col)
                    self.screen.blit(d_txt, (x + w//2 - d_txt.get_width()//2, y + 40))

            # Place score boxes next to trapezoid
            trap_left  = cx - (trap_w_bot // 2)   # bottom width is widest
            trap_right = cx + (trap_w_bot // 2)

            red_x  = trap_left - gap - score_w
            blue_x = trap_right + gap

            # safety clamp if window is narrow
            red_x  = max(0, red_x)
            blue_x = min(self.window_width - score_w, blue_x)

            draw_score_panel(red_x, 10, "RED",  self.COLORS["RED"],  self.state.red_score,  self._disp_red_delta)
            draw_score_panel(blue_x, 10, "BLUE", self.COLORS["BLUE"], self.state.blue_score, self._disp_blue_delta)

            def draw_score_panel(x, y, team_name, team_color, score, delta):
                # Panel Background
                w, h = 120, 60
                rect = pygame.Rect(x, y, w, h)
                pygame.draw.rect(self.screen, (20, 20, 20), rect, border_radius=8)
                pygame.draw.rect(self.screen, team_color, rect, 2, border_radius=8)
                
                # Score (Large)
                font_big = self._get_ui_font("monospace", 32, bold=True)
                txt = font_big.render(str(score), True, team_color)
                self.screen.blit(txt, (x + w//2 - txt.get_width()//2, y + 5))
                
                # Delta (Small, with +/-)
                if delta != 0:
                    sym = "+" if delta > 0 else ""
                    col = self.COLORS["GREEN"] if delta > 0 else self.COLORS["RED"]
                    d_str = f"{sym}{delta}"
                    font_sm = self._get_ui_font("monospace", 16, bold=True)
                    d_txt = font_sm.render(d_str, True, col)
                    self.screen.blit(d_txt, (x + w//2 - d_txt.get_width()//2, y + 40))

            # 4. SLIDERS (Draw Last)
            if self.slider_red:
                self.slider_red.draw(self.screen, self.small_font)
            if self.slider_blue:
                self.slider_blue.draw(self.screen, self.small_font)
            
        # HERO HUD & VISUALIZATION (Updated Layout)
        if self.hero_debug_info:
            h_info = self.hero_debug_info
            
            # Box Dimensions & Position (Over Red Slider)
            bh = 130

            slider_x = self.slider_red.rect.x
            slider_w = self.slider_red.rect.w
            slider_y = self.slider_red.rect.y

            bw = slider_w
            bx = slider_x

            gap_above_slider = 32
            by = slider_y - gap_above_slider - bh

            # --- 1. Draw Box Background (Rounded) ---
            s = pygame.Surface((bw, bh), pygame.SRCALPHA)
            # Dark background
            pygame.draw.rect(s, (20, 20, 20, 200), (0, 0, bw, bh), border_radius=10)
            self.screen.blit(s, (bx, by))
            # Grey Outline
            pygame.draw.rect(self.screen, (100, 100, 100), (bx, by, bw, bh), 2, border_radius=10)

            # --- 2. Draw Cartoon Robot Icon ---
            # Position relative to box (Top Right)
            rx = bx + bw // 2
            ry = by - 18 
            
            # Wheels (Dark Grey)
            pygame.draw.rect(self.screen, (50, 50, 50), (rx - 14, ry - 8, 4, 16)) # Left
            pygame.draw.rect(self.screen, (50, 50, 50), (rx + 10, ry - 8, 4, 16)) # Right
            # Body (Red)
            pygame.draw.rect(self.screen, self.COLORS["RED"], (rx - 10, ry - 10, 20, 20), border_radius=4)
            pygame.draw.rect(self.screen, self.COLORS["WHITE"], (rx - 10, ry - 10, 20, 20), 1, border_radius=4)
            # Eyes (White)
            pygame.draw.rect(self.screen, self.COLORS["WHITE"], (rx - 6, ry - 5, 5, 4))
            pygame.draw.rect(self.screen, self.COLORS["WHITE"], (rx + 1, ry - 5, 5, 4))
            # Antenna
            pygame.draw.line(self.screen, (200, 200, 200), (rx, ry - 10), (rx, ry - 18), 2)
            pygame.draw.circle(self.screen, self.COLORS["GOLD"], (rx, ry - 18), 3)

            # --- 3. Draw Metrics (Left Aligned) ---
            def draw_row(label, val_txt, y_off, val_col=self.COLORS["WHITE"]):
                # Label
                lbl = self.small_font.render(label, True, self.COLORS["GRAY"])
                self.screen.blit(lbl, (bx + 12, by + y_off))
                # Value
                if val_txt:
                    val = self.small_font.render(val_txt, True, val_col)
                    self.screen.blit(val, (bx + 12 + lbl.get_width() + 5, by + y_off))

            # Row 1: Mode
            draw_row("MODE:", h_info.get('mode', '--'), 12)
            
            # Row 2: Hold (Text + Visual Balls)
            lbl_hold = self.small_font.render("HOLD:", True, self.COLORS["GRAY"])
            self.screen.blit(lbl_hold, (bx + 12, by + 32))
            
            held = h_info.get('held_colors', [])
            for i, col in enumerate(held):
                c = self.COLORS["PURPLE"] if col == ArtifactColor.PURPLE else self.COLORS["GREEN"]
                # Draw circles (x offset based on label width)
                cx = bx + 12 + lbl_hold.get_width() + 10 + (i * 14)
                cy = by + 39
                pygame.draw.circle(self.screen, c, (cx, cy), 5)
                pygame.draw.circle(self.screen, self.COLORS["WHITE"], (cx, cy), 5, 1)

            # Row 3: Gap/Speed
            draw_row("SPD:", f"{h_info.get('speed', 0):.1f}", 55)
            
            # Row 4: Target
            tx, ty = h_info.get('target', (0,0))
            draw_row("TGT:", f"({tx:.0f}, {ty:.0f})", 75)
            
            # Row 5: Error
            err = h_info.get('heading_err', 0)
            draw_row("ERR:", f"{math.degrees(err):.1f}°", 95)
            
            # Row 6: Launch
            is_legal = h_info.get('launch_legal', False)
            lz_txt = "ZONE" if is_legal else "OUT"
            lz_col = self.COLORS["GREEN"] if is_legal else self.COLORS["RED"]
            draw_row("LAUNCH:", lz_txt, 115, lz_col)

            # --- 4. Field Visualization (Cones) ---
            # (Keep your existing cone code here, or I can reprint it if needed)
            hero = self.state.robots[self.controlled_robot_idx]
            cone_len = 40.0; cone_angle = 0.5 
            p_tip = (hero.x, hero.y) 
            p_left = (hero.x + cone_len * math.cos(hero.angle + cone_angle),
                      hero.y + cone_len * math.sin(hero.angle + cone_angle))
            p_right = (hero.x + cone_len * math.cos(hero.angle - cone_angle),
                       hero.y + cone_len * math.sin(hero.angle - cone_angle))
            s_tip = self._to_screen(*p_tip)
            s_left = self._to_screen(*p_left)
            s_right = self._to_screen(*p_right)
            cone_surf = pygame.Surface((self.window_width, self.window_height), pygame.SRCALPHA)
            pygame.draw.polygon(cone_surf, (255, 255, 0, 40), [s_tip, s_left, s_right])
            self.screen.blit(cone_surf, (0,0))
            
            # Dynamic Target Line
            s_target = self._to_screen(tx, ty)
            pygame.draw.line(self.screen, self.COLORS["GOLD"], s_tip, s_target, 1)
            pygame.draw.circle(self.screen, self.COLORS["GOLD"], s_target, 3)


        pygame.display.flip()
        self.clock.tick(self.metadata["render_fps"])

    def close(self):
        if self.screen is not None:
            pygame.quit()
            self.screen = None

# ============================================================
# SCRIPTED AI POLICY 
# ============================================================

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
            0.0                      # gate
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
    action = np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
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
        if action[3] > 0.5:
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
# ============================================================
# ENVIRONMENT FACTORY
# ============================================================

def make_decode_env(
    *,
    render_mode: str | None = None,
    cfg: Config | None = None,
    reward_weights: RewardWeights | None = None,
    npc_policy_fn=simple_scripted_policy,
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
    npc_policy_fn=simple_scripted_policy,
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
# TRAINING (Fully Restored)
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
        npc_policy_fn=simple_scripted_policy,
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
        #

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
                    pygame.time.delay(3000)
    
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