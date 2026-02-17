"""RL reward shaping weights. Single source of truth for reward knobs.

VERSION 10: Pattern matching rewards — teach color-aware pickup sequencing.

Key changes from V9:
- correct_color_pickup: NEW +4.0 bonus when picked-up artifact matches next motif color
- pattern_match_scored: NEW +5.0 reward when ramp pattern matches increase after scoring
- Navigation targeting biased toward correct-color artifact (1.5× radius cap)
- No penalty for wrong-color pickup — still earns full held_gain (+12)

The agent must learn: check motif → seek correct color → pickup → score in order.
Pickup order = shoot order (FIFO), so correct pickup sequencing IS pattern matching.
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
    enter_launch_legal: float = 4.0 # Sparse - first entry into legal launch zone (4× V6: 33% of held_gain)
    enter_shot_ready: float = 6.0 # Sparse - achieving proper aim in launch zone (milestone)
    carry_step: float = 0.02 # Dense - time penalty while carrying (creates urgency to shoot)

    # ===========================================
    # PATTERN MATCHING SHAPING
    # ===========================================
    correct_color_pickup: float = 4.0 # Sparse - bonus when artifact color matches next motif position (correct=+16, wrong=+12)
    pattern_match_scored: float = 5.0 # Sparse - reward when ramp pattern matches increase after scoring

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
    contact_foul: float = 3.0 # Sparse - collision with robot or wall
    auto_contact_foul: float = 8.0 # Sparse - AUTO G402.A foul (contacting opponent fully in own half)
    auto_opponent_proximity_step: float = 0.03 # Dense - penalty when moving toward nearby opponent robot
    auto_opponent_proximity_radius: float = 30.0 # Threshold - distance within which proximity penalty activates (~1.7× ROBOT_SIDE)
    illegal_throw: float = 0.0 # MASKED by ActionMaskWrapper — launch blocked outside legal zone
    dry_fire: float = 0.0 # MASKED by ActionMaskWrapper — launch blocked when empty


DEFAULT_REWARD_WEIGHTS = RewardWeights()
