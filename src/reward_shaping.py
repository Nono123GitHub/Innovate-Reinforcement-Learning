"""RL reward shaping weights. Single source of truth for reward knobs.

VERSION 11: Split foul penalties + camping profit fix.

Key changes from V10:
- contact_foul (single weight) → minor_foul + major_foul (separate weights)
  Rationale: game costs 5 pts (minor) vs 15 pts (major); equal penalties undertune major fouls.
  Values: minor_foul=3.0 (unchanged effective rate), major_foul=9.0 (3× ratio, matches game cost).
- carry_step: 0.05 → 0.20
  Rationale: net per-step reward while stationary+aimed was +0.12 (profitable camping).
  At 0.20 the net is negative for all carry counts (1–3 balls).
"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class RewardWeights:
    # ===========================================
    # SCORE SHAPING
    # ===========================================
    score_delta: float = 0.0 # Sparse - disabled (redundant with shot_scored + delayed pattern points)
    leave_earned: float = 2.0 # Sparse - one-time reward for leaving start zone

    # ===========================================
    # NAVIGATION SHAPING
    # ===========================================
    approach_target: float = 0.08 # Dense - distance closed toward target (artifact if empty, goal if carrying)
    orientation_target: float = 0.05 # Dense - facing target direction (breadcrumb, not dominant)
    ready_zone: float = 0.02 # Dense - staying in legal launch zone with artifacts (bridge to scoring)
    aim_quality_step: float = 0.1 # Dense - cos(angle_error) when carrying + in legal zone (teaches aiming)
    backward_penalty: float = 0.1 # Dense - discourage reverse driving
    backward_velocity_thresh: float = 0.5 # Threshold - velocity below which backward_penalty applies

    # ===========================================
    # PICKUP & CARRY SHAPING
    # ===========================================
    held_gain: float = 12.0 # Sparse - major milestone when artifact count increases (key action)
    enter_launch_legal: float = 4.0 # Sparse - first entry into legal launch zone (33% of held_gain)
    enter_shot_ready: float = 6.0 # Sparse - achieving proper aim in launch zone (milestone)
    carry_step: float = 0.20 # Dense - time penalty while carrying (net-negative camping at all carry counts)

    # ===========================================
    # PATTERN MATCHING SHAPING
    # ===========================================
    correct_color_pickup: float = 4.0 # Sparse - bonus when artifact color matches next motif position (correct=+16, wrong=+12)
    pattern_match_scored: float = 8.0 # Sparse - reward when ramp pattern matches increase after scoring (↑ from 5.0; proportional to 2-pt game value)
    # Shot color selection (ball_sel action[5] quality signal)
    shot_color_match: float = 8.0  # Sparse - fired ball color matches expected motif slot (immediate, classified shots only)
    shot_color_miss: float = 6.0   # Sparse - fired ball color misses expected motif slot (penalty; net gap=14 vs random selection)

    # ===========================================
    # SHOOTING SHAPING
    # ===========================================
    shot_attempt: float = 0.0  # Sparse - DISABLED (mask ensures every shot can score)
    shot_scored: float = 20.0 # Sparse - DOMINANT REWARD scaled by load (goal achievement)

    # ===========================================
    # PENALTIES
    # ===========================================
    stuck_step: float = 0.5 # Dense - penalty for immobility (drives movement/exploration)
    spin_step: float = 0.5 # Dense - penalty for spinning in place (drives purposeful motion)
    minor_foul: float = 3.0 # Sparse - minor foul (5 game pts); replaces contact_foul
    major_foul: float = 9.0 # Sparse - major foul (15 game pts); 3× minor, matches game cost ratio
    auto_contact_foul: float = 8.0 # Sparse - AUTO G402.A foul (contacting opponent fully in own half)
    auto_opponent_proximity_step: float = 0.03 # Dense - penalty when moving toward nearby opponent robot
    auto_opponent_proximity_radius: float = 30.0 # Threshold - distance within which proximity penalty activates (~1.7× ROBOT_SIDE)
    illegal_throw: float = 0.0 # MASKED by ActionMaskWrapper — launch blocked outside legal zone
    dry_fire: float = 0.0 # MASKED by ActionMaskWrapper — launch blocked when empty


DEFAULT_REWARD_WEIGHTS = RewardWeights()
