from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple, Set


@dataclass(frozen=True)
class FieldConfig:
    """Field geometry following official DECODE specifications."""
    FIELD_SIZE: float = 144.0
    TILE_SIZE: float = 24.0

    # Robot footprint (FTC size constraint): 18" cube
    ROBOT_SIDE: float = 18.0
    # NOTE: we still use a circular approximation for robot-robot collisions,
    # but we keep it consistent with ROBOT_SIDE.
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

    # LOADING ZONES (each on its own alliance's side of the field)
    RED_LOADING_RECT: Tuple[float, float, float, float] = (120.0, 0.0, 24.0, 24.0)
    BLUE_LOADING_RECT: Tuple[float, float, float, float] = (0.0, 0.0, 24.0, 24.0)

    # DEPOT
    BLUE_DEPOT_RECT: Tuple[float, float, float, float] = (0.0, 120.0, 24.0, 24.0)
    RED_DEPOT_RECT: Tuple[float, float, float, float] = (120.0, 120.0, 24.0, 24.0)

    # DEPOT tape
    BLUE_DEPOT_SEG: Tuple[Tuple[float, float], Tuple[float, float]] = ((0.0, 120.0), (24.0, 144.0))
    RED_DEPOT_SEG: Tuple[Tuple[float, float], Tuple[float, float]] = ((120.0, 144.0), (144.0, 120.0))

    # Depot triangles (bounded by field walls + diagonal depot tape)
    # BLUE depot: triangle with vertices at the top-left corner above BLUE_DEPOT_SEG
    BLUE_DEPOT_TRI: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]] = ((0.0, 144.0), (0.0, 120.0), (24.0, 144.0))
    # RED depot: triangle with vertices at the top-right corner above RED_DEPOT_SEG
    RED_DEPOT_TRI: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]] = ((144.0, 144.0), (120.0, 144.0), (144.0, 120.0))

    # GATE ZONE
    BLUE_GATE_POS: Tuple[float, float] = (8.0, 72.0)
    RED_GATE_POS: Tuple[float, float] = (136.0, 72.0)

    # Gate Zone geometry (Arena spec): 2.75" wide × 10" long
    GATE_ZONE_WIDTH: float = 2.75
    GATE_ZONE_LENGTH: float = 10.0
    # Rectangles use the codebase convention (x, y, w, h) with (x, y) as bottom-left.
    # Blue gate is on the left wall; zone extends into the field from the inner edge.
    BLUE_GATE_ZONE_RECT: Tuple[float, float, float, float] = (8.0, 72.0 - 5.0, 2.75, 10.0)
    # Red gate is on the right wall; zone extends into the field to the left from the inner edge.
    RED_GATE_ZONE_RECT: Tuple[float, float, float, float] = (136.0 - 2.75, 72.0 - 5.0, 2.75, 10.0)

    # Secret Tunnel Zone: strip between bottom of ramp (y=72) and top of loading
    # zone (y=24), same width as the ramp (8"), on each alliance's own side.
    SECRET_TUNNEL_WIDTH: float = 8.0
    SECRET_TUNNEL_LENGTH: float = 48.0
    # Red secret tunnel is on the right side (RED's side), below RED ramp
    RED_SECRET_TUNNEL_RECT: Tuple[float, float, float, float] = (136.0, 24.0, 8.0, 48.0)
    # Blue secret tunnel is on the left side (BLUE's side), below BLUE ramp
    BLUE_SECRET_TUNNEL_RECT: Tuple[float, float, float, float] = (0.0, 24.0, 8.0, 48.0)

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

    # Post-match score settling (Arena guidance: allow scored artifacts to come to rest)
    POST_MATCH_SETTLING_TIME: float = 3.0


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
    MAJOR_FOUL_POINTS: int = 15

    BASE_PARTIAL: int = 5
    BASE_FULL: int = 10
    BASE_BOTH_BONUS: int = 10

    GATE_PUSH_RANGE: float = 12.0
    GATE_COOLDOWN: float = 3.0

    # Bonus points used when a rule specifies awarding the opponent a "Pattern RP".
    # In this simplified environment, we model it as a flat +2 points per event.
    RP_BONUS_POINTS: int = 2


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

    # Endgame base protection (G427-style): if a protected robot is contacted in its
    # base zone late in the match, the protected robot may be awarded full base credit
    # even if pushed out later.
    base_full_awarded: bool = False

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

    # Match fouls (committed by alliance; converted to points for opponent reminding in scoring.py)
    red_minor_fouls: int = 0
    blue_minor_fouls: int = 0
    red_major_fouls: int = 0
    blue_major_fouls: int = 0

    # "Pattern RP" style bonus events awarded to the opponent by certain major violations
    # (modeled as a flat +2 points per event; see ScoringConfig.RP_BONUS_POINTS)
    red_rp_bonus_events: int = 0
    blue_rp_bonus_events: int = 0

    red_score: int = 0
    blue_score: int = 0

    red_score_breakdown: Dict[str, int] = None
    blue_score_breakdown: Dict[str, int] = None

    # Post-match settling window (scores continue updating until settling completes)
    post_match_settling_started: bool = False
    post_match_settling_timer: float = 0.0
    post_match_settling_complete: bool = False

    # Robot interaction rule tracking (G420-G427-style)
    ri_active_pairs: Set[Tuple[int, int]] = None
    ri_protected_contact_active: Set[Tuple[str, int, int]] = None
    ri_pin_timers: Dict[Tuple[int, int], float] = None
    ri_pin_foul_counts: Dict[Tuple[int, int], int] = None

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

    # Blocked opponent pre-staged pickup attempts (hard-masked, G402.B)
    blocked_prestaged_pickup_hero: int = 0
    blocked_prestaged_pickup_team: int = 0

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
                "depot": 0, "pattern": 0, "base": 0, "foul": 0,
                "rp_bonus": 0
            })
        if self.blue_score_breakdown is None:
            object.__setattr__(self, "blue_score_breakdown", {
                "leave": 0, "classified": 0, "overflow": 0,
                "depot": 0, "pattern": 0, "base": 0, "foul": 0,
                "rp_bonus": 0
            })

        # Robot interaction tracking containers
        if self.ri_active_pairs is None:
            object.__setattr__(self, "ri_active_pairs", set())
        if self.ri_protected_contact_active is None:
            object.__setattr__(self, "ri_protected_contact_active", set())
        if self.ri_pin_timers is None:
            object.__setattr__(self, "ri_pin_timers", {})
        if self.ri_pin_foul_counts is None:
            object.__setattr__(self, "ri_pin_foul_counts", {})
