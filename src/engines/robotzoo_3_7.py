"""
DECODE Game Environment - FIRST Tech Challenge FTC 2025-2026

"""

from __future__ import annotations

import math
import random
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from src.reward_fn import compute_reward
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
# Import utilities
# ============================================================
from src import geometry
from src import diagnostics
from src import scoring
from src import interactions
from src import fouls
from src import robot_interaction
from src import staging
from src import physics_step
from src import match_flow
from src import theme

@dataclass
class EpisodeState:
    """Episode-scoped counters + HUD state grouped to reduce env attribute noise.

    IMPORTANT: DecodeEnv forwards attribute reads/writes for these fields to a
    single EpisodeState instance, so existing code can continue to use the
    original attribute names unchanged.
    """

    _last_red_score: int = 0
    _last_blue_score: int = 0
    _prev_dist_to_artifact: float = float("inf")
    _prev_artifacts_held: int = 0
    _last_red_auto_contact_fouls: int = 0
    _last_blue_auto_contact_fouls: int = 0
    _auto_contact_active_pairs: set = field(default_factory=set)

    # RL reward & diagnostics counters (per-episode)
    hero_steps: int = 0
    hero_stuck_steps: int = 0
    hero_spin_steps: int = 0
    hero_collisions: int = 0
    hero_contact_fouls: int = 0
    hero_minor_fouls: int = 0
    hero_major_fouls: int = 0
    hero_pick_success: int = 0
    hero_shot_attempts: int = 0
    hero_shot_scored: int = 0
    hero_launch_points: int = 0
    hero_illegal_throws: int = 0
    hero_load_sum: int = 0        # sum of balls held at each shot attempt (used for avg_load metric)
    # Push telemetry
    hero_push_attempts: int = 0
    hero_push_legal_success: int = 0
    hero_push_wrong_gate_fouls: int = 0
    hero_ramp_cleared_balls: int = 0
    # Foul-cause breakdown
    hero_major_foul_g419: int = 0
    hero_major_foul_g418: int = 0
    hero_major_foul_g417: int = 0
    hero_major_foul_g416: int = 0   # illegal throw that scored (mask prevents; should stay 0)
    # Shot color selection telemetry: counts classified shots by color correctness
    hero_shot_color_match: int = 0  # fired ball color matched expected motif slot
    hero_shot_color_miss: int = 0   # fired ball color did not match expected motif slot

    # Previous counters for reward deltas (set by DecodeEnv._init_prev_hero_counters())
    _prev_hero_stuck_steps: float = 0.0
    _prev_hero_spin_steps: float = 0.0
    _prev_hero_collisions: float = 0.0
    _prev_hero_contact_fouls: float = 0.0
    _prev_hero_pick_success: float = 0.0
    _prev_hero_shot_attempts: float = 0.0
    _prev_hero_shot_scored: float = 0.0
    _prev_hero_launch_points: float = 0.0
    _prev_hero_illegal_throws: float = 0.0
    _prev_auto_contact_fouls: float = 0.0
    _prev_leave_earned: bool = False

    # Movement shaping + AUTO diagnostics state
    _hero_prev_x: float = 0.0
    _hero_prev_y: float = 0.0
    _diag_pos_hist: Any = None  # per-robot deque of recent positions

    # HUD / debug
    _disp_red_delta: int = 0
    _disp_blue_delta: int = 0
    _disp_red_delta_timer: float = 0.0
    _disp_blue_delta_timer: float = 0.0
    hero_debug_info: Dict[str, Any] = field(default_factory=dict)

    def reset_for_new_episode(self, *, prev_artifacts_held: int) -> None:
        """Reset per-episode counters. Does NOT touch HUD timers/debug dict."""
        self._last_red_score = 0
        self._last_blue_score = 0
        self._prev_dist_to_artifact = float("inf")
        self._prev_artifacts_held = int(prev_artifacts_held)
        self._last_red_auto_contact_fouls = 0
        self._last_blue_auto_contact_fouls = 0
        self._auto_contact_active_pairs = set()

        self.hero_steps = 0
        self.hero_stuck_steps = 0
        self.hero_spin_steps = 0
        self.hero_collisions = 0
        self.hero_contact_fouls = 0
        self.hero_minor_fouls = 0
        self.hero_major_fouls = 0
        self.hero_pick_success = 0
        self.hero_shot_attempts = 0
        self.hero_shot_scored = 0
        self.hero_launch_points = 0
        self.hero_illegal_throws = 0
        self.hero_load_sum = 0
        self.hero_push_attempts = 0
        self.hero_push_legal_success = 0
        self.hero_push_wrong_gate_fouls = 0
        self.hero_ramp_cleared_balls = 0
        self.hero_major_foul_g419 = 0
        self.hero_major_foul_g418 = 0
        self.hero_major_foul_g417 = 0
        self.hero_major_foul_g416 = 0
        self.hero_shot_color_match = 0
        self.hero_shot_color_miss = 0
        self._prev_leave_earned = False


EPISODE_FIELDS = set(EpisodeState.__dataclass_fields__.keys())

class DecodeEnv(gym.Env):
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 20}

    def __getattr__(self, name: str):
        ep = self.__dict__.get("_episode")
        if ep is not None and name in EPISODE_FIELDS:
            return getattr(ep, name)
        raise AttributeError(f"{type(self).__name__} has no attribute {name!r}")

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "_episode":
            object.__setattr__(self, name, value)
            return
        ep = self.__dict__.get("_episode")
        if ep is not None and name in EPISODE_FIELDS:
            setattr(ep, name, value)
        else:
            object.__setattr__(self, name, value)

# ============================================================
# SHARED VISUAL THEME (Source of Truth)
# ============================================================
# These definitions ensure consistent coloring across the 
# environment logic, the renderer, and diagnostic logs.

    COLORS = theme.COLORS


    def __init__(
        self,
        cfg: Config = None,
        render_mode: str = None,
        reward_weights: RewardWeights | None = None,
        rl_auto_only: bool = False,
    ):
        super().__init__()
        self.cfg = cfg if cfg is not None else Config()
        self.reward_w = reward_weights or DEFAULT_REWARD_WEIGHTS
        self.cfg.validate()
        self.render_mode = render_mode
        # When True, RL episode ends at end of TRANSITION (before TELEOP). TELEOP code remains for demos/human play.
        self.rl_auto_only = bool(rl_auto_only)

        self.controlled_robot_idx = 0 

        self.observation_space = spaces.Box(
            low=np.array([-200.0]*29, dtype=np.float32),
            high=np.array([200.0]*29, dtype=np.float32),
            dtype=np.float32,
        )

        self.action_space = spaces.Box(
            low=np.array([-1, -1, -1, -1, -1, -1], dtype=np.float32),
            high=np.array([ 1,  1,  1,  1,  1,  1], dtype=np.float32),
            dtype=np.float32,
        )
        # Action layout:
        #   [0] move      [-1,1]  forward/back thrust
        #   [1] turn      [-1,1]  rotational thrust
        #   [2] pickup    [-1,1]  > 0.0 = pick up nearest artifact
        #   [3] launch    [-1,1]  > 0.2 = fire (masked by ActionMaskWrapper)
        #   [4] push_gate [-1,1]  > 0.5 = push own gate (masked by ActionMaskWrapper)
        #   [5] ball_sel  [-1,1]  selects which held ball to fire:
        #                         [-1,-0.33) = slot 0, [-0.33,+0.33] = slot 1, (+0.33,+1] = slot 2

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

        # Episode-scoped counters + HUD state are grouped into one dataclass.
        # Existing code continues to use the original attribute names; DecodeEnv
        # forwards reads/writes for those names to this object.
        self._episode = EpisodeState()

# --------------------------------------------------------
# RL REWARD & DIAGNOSTIC STATE
# --------------------------------------------------------
# These counters track agent performance across the episode.
# They are used by compute_reward() and for training analytics,
# independent of whether the game is being rendered visually.
                
        self._init_prev_hero_counters()
        self.hero_debug_info = {}

        # PyGame rendering State
        # Renderer (pygame) moved to src/pygame_renderer.py; lazy-imported in render().
        self._renderer = None

    # ------------------------------
    # HELPERS
    # ------------------------------
    
    def _group_positions(self, cx: float, cy: float, spacing: float) -> List[Tuple[float, float]]:
        return staging.group_positions(cx, cy, spacing)

    # ------------------------------
    # STAGING & LOGIC
    # ------------------------------

    def _build_artifact_staging(self) -> List[Artifact]:
        return staging.build_artifact_staging(self.cfg.field, self._py_rng)

    # ------------------------------
    # GEOMETRY HELPERS (wrappers that package config values)
    # ------------------------------
    # 
    # These wrappers exist because they combine robot state with field config.
    # Pure geometry functions are called directly via the geometry module.
    
    def _robot_overlaps_launch_line(self, robot: Robot) -> bool:
        """Check if robot overlaps any launch line."""
        f = self.cfg.field
        r = geometry.robot_rect(robot.x, robot.y, f.ROBOT_SIDE)
        return geometry.robot_overlaps_launch_line(
            r, f.LAUNCH_LINE_SEGMENTS, f.LAUNCH_LINE_TAPE_WIDTH / 2.0
        )

    def _launch_is_legal(self, robot: Robot) -> bool:
        """Check if launching is legal from robot's current position."""
        f = self.cfg.field
        r = geometry.robot_rect(robot.x, robot.y, f.ROBOT_SIDE)
        return geometry.launch_is_legal(
            r,
            [f.TOP_LAUNCH_TRI, f.BOTTOM_LAUNCH_TRI],
            f.LAUNCH_LINE_SEGMENTS,
            f.LAUNCH_LINE_TAPE_WIDTH / 2.0
        )

    def _launch_is_legal_at(self, x: float, y: float, robot_side: Optional[float] = None) -> bool:
        """Check if launching would be legal at a hypothetical position (used by AI)."""
        f = self.cfg.field
        side = f.ROBOT_SIDE if robot_side is None else float(robot_side)
        return geometry.launch_is_legal_at(
            x, y, side,
            [f.TOP_LAUNCH_TRI, f.BOTTOM_LAUNCH_TRI],
            f.LAUNCH_LINE_SEGMENTS
        )

    def _assess_leave_end_of_auto(self) -> None:
        """Assess LEAVE points at end of AUTO period."""
        for robot in self.state.robots:
            if robot.leave_earned:
                continue
            if robot.started_on_launch_line and (not self._robot_overlaps_launch_line(robot)):
                robot.leave_earned = True

    def _move_artifact_to_tunnel(self, artifact: Artifact, scoring_alliance: Alliance) -> None:
        """Move an artifact to the tunnel + loading zone on the scoring alliance's side."""
        interactions.move_artifact_to_tunnel(self.state, self.cfg, self.np_random, artifact, scoring_alliance)

    def _init_prev_hero_counters(self) -> None:
            """Initialize per-episode 'previous' hero counters used for reward deltas."""
            # Ensure counters exist in EpisodeState before syncing
            self._prev_hero_stuck_steps = 0.0
            self._prev_hero_spin_steps = 0.0
            self._prev_hero_collisions = 0.0
            self._prev_hero_contact_fouls = 0.0
            self._prev_hero_pick_success = 0.0
            self._prev_hero_shot_attempts = 0.0
            self._prev_hero_shot_scored = 0.0
            self._prev_hero_launch_points = 0.0
            self._prev_hero_illegal_throws = 0.0
            self._prev_auto_contact_fouls = 0.0
            self._last_red_score = 0
            self._last_blue_score = 0
            self._prev_leave_earned = False

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        # IMPORTANT: avoid seeding global RNGs (fragile under vectorized envs).
        self._py_rng = random.Random(seed)
        self._npc_policy_state.clear()

        self.state = GameState(config=self.cfg)
        self.state.motif = self._py_rng.choice(["GPP", "PGP", "PPG"])
        artifacts = self._build_artifact_staging()
        object.__setattr__(self.state, "artifacts", artifacts)

        f = self.cfg.field
        spawns = staging.choose_spawns(f, self._py_rng)
        hx, hy, ha = spawns["hero"]
        tx, ty, ta = spawns["team"]
        e0x, e0y, e0a = spawns["enemy0"]
        e1x, e1y, e1a = spawns["enemy1"]

        hero = Robot(Alliance.RED, 0, hx, hy, angle=ha)
        team = Robot(Alliance.RED, 1, tx, ty, angle=ta)
        enemy0 = Robot(Alliance.BLUE, 0, e0x, e0y, angle=e0a)
        enemy1 = Robot(Alliance.BLUE, 1, e1x, e1y, angle=e1a)

        staging.assign_hero_preloads(artifacts, hero, self._py_rng, motif=self.state.motif)

        object.__setattr__(self.state, "robots", [hero, team, enemy0, enemy1])

        # Initialize per-robot position history for AUTO/TRANSITION pathfinding diagnostics
        self._diag_pos_hist = diagnostics.init_diag_pos_hist(self.state.robots, maxlen=20)
        for r in self.state.robots:
            r.started_on_launch_line = self._robot_overlaps_launch_line(r)
            r.leave_earned = False
        
        self._episode.reset_for_new_episode(prev_artifacts_held=len(hero.artifacts_held))

        self._init_prev_hero_counters()

        # Reset reward_fn internal state — these live on the env object (not EpisodeState)
        # and are not touched by _init_prev_hero_counters, so they must be explicit here.
        self._carrycycle_active = False
        self._carrycycle_enter_launch_paid = False
        self._carrycycle_enter_ready_paid = False
        self._prev_target_key = "none"
        self._prev_dist_to_target = float("inf")
        self._prev_pattern_matches = 0.0
        # Seed _prev_artifacts_held from actual preload so held_gain doesn't fire spuriously on step 1.
        self._prev_artifacts_held = len(self.state.robots[self.controlled_robot_idx].artifacts_held)

        # Movement shaping: initialize previous hero position at episode start
        hero = self.state.robots[self.controlled_robot_idx]
        self._hero_prev_x = float(hero.x)
        self._hero_prev_y = float(hero.y)

        return self._get_obs(), self._get_info()

    def step(self, action: np.ndarray):
        if self.state is None:
            raise RuntimeError("Call reset()")
        period_start = self.state.period
        diag_active = (not self.state.auto_diag_locked) and (period_start in (GamePeriod.AUTONOMOUS, GamePeriod.TRANSITION))
        prev_xy = [(r.x, r.y) for r in self.state.robots]
        prev_red = self.state.red_score
        prev_blue = self.state.blue_score
        cfg = self.cfg
        dt = cfg.physics.DT
        robots = self.state.robots
        n = len(robots)
        per_actions = np.zeros((n, 6), dtype=np.float32)

        for i, r in enumerate(robots):
            if i == self.controlled_robot_idx:
                a = np.asarray(action, dtype=np.float32).reshape(-1)
            else:
                if self.npc_policy_fn is not None and self.state.period != GamePeriod.ENDED:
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
                    a = np.zeros(6, dtype=np.float32)

            if a.shape[0] not in (5, 6):
                raise ValueError(f"Action for robot {i} must be length 5 or 6 (got {a.shape})")
            per_actions[i, :a.shape[0]] = a

        # TRANSITION and post-match settling are non-active periods for robot control.
        if self.state.period in (GamePeriod.TRANSITION, GamePeriod.ENDED):
            per_actions.fill(0.0)

        pickup_cmds = [False] * n
        launch_cmds = [False] * n
        push_gate_cmds = [False] * n
        ball_select_cmds = [0] * n
        # Launch uses a lower trigger (>0.2) to avoid deterministic dead-zones
        # where policy means stay below 0.5 and never fire.
        for i, r in enumerate(robots):
            move_input, turn_input = float(per_actions[i][0]), float(per_actions[i][1])
            pickup_cmds[i] = float(per_actions[i][2]) > 0.0
            launch_cmds[i] = float(per_actions[i][3]) > 0.2
            push_gate_cmds[i] = float(per_actions[i][4]) > 0.5

            # Ball selection: map action[5] in [-1,1] → slot index [0, len(held)-1].
            # Fixed thresholds keep semantics stable regardless of inventory size.
            # Variable-n_held mapping shifts bin boundaries and confuses policy learning.
            # <-0.33 → slot 0, [-0.33, +0.33] → slot 1, >+0.33 → slot 2
            # then clamp to [0, n_held-1] if fewer balls are held.
            raw_sel = float(per_actions[i][5])
            n_held = len(r.artifacts_held)
            if raw_sel < -0.33:
                slot = 0
            elif raw_sel <= 0.33:
                slot = 1
            else:
                slot = 2
            ball_select_cmds[i] = min(slot, max(0, n_held - 1))

            # RL hero: override action[5] with deterministic motif-optimal slot selection.
            # Preloaded balls are already in motif order; this guarantees the correct ball
            # is always fired regardless of what action[5] the policy outputs.
            # Identical logic to scripted SMART/EXPERT — no learning needed here.
            if i == self.controlled_robot_idx and r.artifacts_held and self.state.motif:
                _ramp = self.state.red_ramp if r.alliance == Alliance.RED else self.state.blue_ramp
                _expected_full = self.state.motif * 3
                _ramp_count = _ramp.count()
                if _ramp_count < len(_expected_full):
                    _needed = _expected_full[_ramp_count]
                    for _k, _held_art in enumerate(r.artifacts_held):
                        if (_needed == "P") == (_held_art.color == ArtifactColor.PURPLE):
                            ball_select_cmds[i] = _k
                            break

            r.desired_v = move_input * cfg.physics.MOVE_SPEED
            r.desired_w = turn_input * cfg.physics.TURN_SPEED

        # ---- Physics integration + collision resolution (delegated to physics_step module) ----
        new_auto_contact = set() if self.state.period == GamePeriod.AUTONOMOUS else None
        new_ri_pairs = set() if self.state.period == GamePeriod.TELEOPERATED else None

        def _on_collision_pair(i: int, j: int, r1: Robot, r2: Robot) -> None:
            """Callback invoked by physics_step for each collision pair (before resolution)."""
            # Auto/Transition diagnostics: robot-robot collision involvement
            if diag_active:
                hero_col_inc = diagnostics.record_robot_collision_pair(
                    self.state, r1, r2, i, j, self.controlled_robot_idx
                )
                if hero_col_inc:
                    self.hero_collisions += hero_col_inc
            # AUTO contact fouls (only when opposing alliances collide during AUTO)
            if new_auto_contact is not None and r1.alliance != r2.alliance:
                hero_auto_minor_inc = fouls.handle_auto_contact_foul_pair(
                    state=self.state,
                    cfg=cfg,
                    r1=r1,
                    r2=r2,
                    i=i,
                    j=j,
                    new_auto_contact=new_auto_contact,
                    active_pairs=self._auto_contact_active_pairs,
                    controlled_robot_idx=self.controlled_robot_idx,
                )
                if hero_auto_minor_inc:
                    self.hero_contact_fouls += hero_auto_minor_inc
                    self.hero_minor_fouls += hero_auto_minor_inc

            # TELEOP robot interaction rules (G420–G427 simplified): protected zones + pinning.
            if new_ri_pairs is not None and r1.alliance != r2.alliance:
                robot_interaction.handle_collision_pair(
                    state=self.state,
                    cfg=cfg,
                    r1=r1,
                    r2=r2,
                    i=i,
                    j=j,
                    dt=dt,
                    new_pairs=new_ri_pairs,
                )

        physics_result = physics_step.integrate_and_collide(
            robots=robots,
            cfg=cfg,
            dt=dt,
            on_collision_pair=_on_collision_pair,
        )

        # Wall clamp diagnostics
        if diag_active:
            for idx in physics_result["wall_clamped_indices"]:
                diagnostics.record_wall_clamp(self.state, robots[idx])

        if new_auto_contact is not None:
            self._auto_contact_active_pairs = new_auto_contact
        else:
            self._auto_contact_active_pairs = set()

        if new_ri_pairs is not None:
            robot_interaction.finalize_step(self.state, new_ri_pairs)
        else:
            robot_interaction.finalize_step(self.state, set())

        # Auto/Transition diagnostics: step count + "stuck/jitter" heuristic
        if diag_active:
            hero_steps_inc, hero_stuck_inc, hero_spin_inc, diag_hist = diagnostics.update_steps_stuck_spin(
                state=self.state,
                cfg=cfg,
                robots=robots,
                prev_xy=prev_xy,
                diag_pos_hist=self._diag_pos_hist,
                controlled_robot_idx=self.controlled_robot_idx,
            )
            self._diag_pos_hist = diag_hist
            if hero_steps_inc:
                self.hero_steps += hero_steps_inc
            if hero_stuck_inc:
                self.hero_stuck_steps += hero_stuck_inc
            if hero_spin_inc:
                self.hero_spin_steps += hero_spin_inc
        else:
            # Reward-shaping hero counters continue in TELEOP/ENDED.
            # (AUTO/TRANSITION diagnostics are locked separately via state.auto_diag_locked.)
            if 0 <= self.controlled_robot_idx < len(robots):
                hero = robots[self.controlled_robot_idx]
                self.hero_steps += 1

                hx_prev, hy_prev = prev_xy[self.controlled_robot_idx]
                moved = math.hypot(hero.x - hx_prev, hero.y - hy_prev)

                # Very lightweight stuck/spin heuristics for TELEOP:
                if abs(hero.desired_v) > (0.25 * cfg.physics.MOVE_SPEED) and moved < 0.5:
                    self.hero_stuck_steps += 1
                if abs(hero.desired_w) > (0.50 * cfg.physics.TURN_SPEED) and abs(hero.desired_v) < (0.20 * cfg.physics.MOVE_SPEED) and moved < 0.5:
                    self.hero_spin_steps += 1

        if self.state.period not in (GamePeriod.TRANSITION, GamePeriod.ENDED):
            for i, r in enumerate(robots):
                # Fast guard: skip dict allocation + interaction logic when robot is idle.
                if pickup_cmds[i] or launch_cmds[i] or push_gate_cmds[i]:
                    self._apply_interactions(i, r, pickup_cmds[i], launch_cmds[i], push_gate_cmds[i], ball_select_cmds[i])

        for gate in (self.state.red_gate, self.state.blue_gate):
            if gate.cooldown_remaining > 0:
                gate.cooldown_remaining -= dt
            if not gate.is_closed and gate.cooldown_remaining <= 0:
                gate.is_closed = True

        # ---- Match period advancement (delegated to match_flow module) ----
        match_flow.advance_time_and_period(
            state=self.state,
            cfg=cfg,
            dt=dt,
            assess_leave_end_of_auto_fn=self._assess_leave_end_of_auto,
            assess_auto_pattern_end_of_auto_fn=self._assess_auto_pattern_end_of_auto,
            assess_teleop_pattern_end_of_match_fn=self._assess_teleop_pattern_end_of_match,
        )

        self._check_base_zones()
        if self.state.period == GamePeriod.ENDED:
            # During post-match settling we keep updating scores; lock final scores once settling completes.
            if self.state.post_match_settling_complete and not self.state.final_scores_locked:
                self._final_scoring()
            elif not self.state.final_scores_locked:
                self._update_scores()
        elif not self.state.final_scores_locked:
            self._update_scores()

        # Freeze AUTO+TRANSITION diagnostics right as TELEOP begins
        match_flow.freeze_auto_diagnostics_if_teleop_started(self.state, period_start)

        # HUD DELTA LOGIC
        diff_red = self.state.red_score - prev_red
        if diff_red != 0:
            self._disp_red_delta = diff_red
            self._disp_red_delta_timer = 1.5
        elif self._disp_red_delta_timer > 0:
            self._disp_red_delta_timer -= dt
            if self._disp_red_delta_timer <= 0:
                self._disp_red_delta = 0

        diff_blue = self.state.blue_score - prev_blue
        if diff_blue != 0:
            self._disp_blue_delta = diff_blue
            self._disp_blue_delta_timer = 1.5
        elif self._disp_blue_delta_timer > 0:
            self._disp_blue_delta_timer -= dt
            if self._disp_blue_delta_timer <= 0:
                self._disp_blue_delta = 0

        # End episode at end of TRANSITION when training RL for auto only (TELEOP will be human-controlled).
        terminated = (
            (self.state.period == GamePeriod.ENDED and self.state.post_match_settling_complete)
            or (self.rl_auto_only and self.state.period == GamePeriod.TELEOPERATED)
        )
        # On non-terminal steps return a minimal dict (3 cheap state reads).
        # Full info is built only when the episode ends so callbacks/eval get the complete
        # payload.  Gated on terminated OR truncated so wrapper-imposed time limits
        # (truncated=True) also receive the full terminal info.
        truncated = False
        if terminated or truncated:
            step_info = self._get_info()
        else:
            step_info = {
                "red_score": self.state.red_score,
                "blue_score": self.state.blue_score,
                "time": self.state.time_elapsed,
            }
        return self._get_obs(), self._calculate_reward(), terminated, truncated, step_info

    def _apply_interactions(self, robot_idx, r, pickup_cmd, launch_cmd, push_gate_cmd, ball_select_idx: int = 0):
        # Interaction logic extracted to src/interactions.py (and src/fouls.py for diagnostics)
        inc = interactions.apply_interactions(
            state=self.state,
            cfg=self.cfg,
            robot_idx=robot_idx,
            controlled_robot_idx=self.controlled_robot_idx,
            pickup=bool(pickup_cmd),
            launch=bool(launch_cmd),
            push=bool(push_gate_cmd),
            launch_is_legal_fn=self._launch_is_legal,
            np_random=self.np_random,
            ball_select_idx=int(ball_select_idx),
        )

        # "Hero" counters are tracked for the controlled robot only (inc values are 0 for others).
        self.hero_pick_success += int(inc.get("hero_pick_success", 0))
        self.hero_shot_attempts += int(inc.get("hero_shot_attempts", 0))
        self.hero_shot_scored += int(inc.get("hero_shot_scored", 0))
        self.hero_launch_points += int(inc.get("hero_launch_points", 0))
        self.hero_illegal_throws += int(inc.get("hero_illegal_throws", 0))
        self.hero_minor_fouls += int(inc.get("hero_minor_fouls", 0))
        self.hero_major_fouls += int(inc.get("hero_major_fouls", 0))
        self.hero_load_sum += int(inc.get("hero_load_sum", 0))
        self.hero_push_attempts += int(inc.get("hero_push_attempts", 0))
        self.hero_push_legal_success += int(inc.get("hero_push_legal_success", 0))
        self.hero_push_wrong_gate_fouls += int(inc.get("hero_push_wrong_gate_fouls", 0))
        self.hero_ramp_cleared_balls += int(inc.get("hero_ramp_cleared_balls", 0))
        self.hero_major_foul_g419 += int(inc.get("hero_major_foul_g419", 0))
        self.hero_major_foul_g418 += int(inc.get("hero_major_foul_g418", 0))
        self.hero_major_foul_g417 += int(inc.get("hero_major_foul_g417", 0))
        self.hero_major_foul_g416 += int(inc.get("hero_major_foul_g416", 0))
        self.hero_shot_color_match += int(inc.get("hero_shot_color_match", 0))
        self.hero_shot_color_miss += int(inc.get("hero_shot_color_miss", 0))


    def _assess_auto_pattern_end_of_auto(self):
        scoring.assess_auto_pattern_end_of_auto(self.state)

    def _assess_teleop_pattern_end_of_match(self):
        scoring.assess_teleop_pattern_end_of_match(self.state)

    def _update_scores(self):
        scoring.update_scores(self.state, self.cfg)

    def _final_scoring(self):
        scoring.final_scoring(self.state, self.cfg)

    def _check_base_zones(self):
        scoring.check_base_zones(self.state, self.cfg)

    def _get_obs(self) -> np.ndarray:
        from src.rl_interface import get_obs as _get_obs
        return _get_obs(self)

    def _get_info(self) -> dict:
        from src.rl_interface import get_info as _get_info
        return _get_info(self)

    def _calculate_reward(self) -> float:
        # Single reward implementation: src.reward_fn.compute_reward using src.reward_shaping.RewardWeights
        return compute_reward(self, self.reward_w)

# ------------------------------
# PYGAME RENDERER
# ------------------------------

    def render(self):
        """Render via src.pygame_renderer.PygameRenderer (human or rgb_array)."""
        if self.render_mode not in ("human", "rgb_array"):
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
    rl_auto_only: bool = False,
    npc_policy_fn=None,
    hero_level: AILevel = AILevel.SMART,
    opp_level: AILevel = AILevel.SMART,
    controlled_robot_idx: int = 0,
) -> "DecodeEnv":
    """Backwards-compatible wrapper around src.env_factory.make_decode_env()."""
    from src.env_factory import make_decode_env as _make_decode_env
    return _make_decode_env(
        render_mode=render_mode,
        cfg=cfg,
        reward_weights=reward_weights,
        rl_auto_only=rl_auto_only,
        npc_policy_fn=npc_policy_fn,
        hero_level=hero_level,
        opp_level=opp_level,
        controlled_robot_idx=controlled_robot_idx,
    )

def make_decode_vec_env(
    *,
    n_envs: int = 8,
    seed: int | None = None,
    cfg: Config | None = None,
    reward_weights: RewardWeights | None = None,
    rl_auto_only: bool = False,
    npc_policy_fn=None,
    hero_level: AILevel = AILevel.SMART,
    opp_level: AILevel = AILevel.SMART,
    controlled_robot_idx: int = 0,
    vecnormalize: bool = True,
    norm_obs: bool = True,
    norm_reward: bool = True,
    clip_obs: float = 10.0,
):
    """Factory for SB3 VecEnv + optional VecNormalize."""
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
                rl_auto_only=rl_auto_only,
                npc_policy_fn=npc_policy_fn,
                hero_level=hero_level,
                opp_level=opp_level,
                controlled_robot_idx=controlled_robot_idx,
            )
            return env
        return _init

    vec = DummyVecEnv([_make_thunk(i) for i in range(n_envs)])

    if seed is not None:
        vec.seed(int(seed))

    if vecnormalize:
        vec = VecNormalize(vec, norm_obs=norm_obs, norm_reward=norm_reward, clip_obs=float(clip_obs))

    return vec

# ============================================================
# TRAINING (moved to src/train_decode.py)
# ============================================================

def train_decode(total_timesteps: int = 100_000):
    from src.train_decode import train_decode as _train_decode
    return _train_decode(total_timesteps=total_timesteps)
