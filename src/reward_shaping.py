"""RL reward shaping weights. Single source of truth for reward knobs.

VERSION 5: Properly scaled reward hierarchy.

Key changes from V4:
- approach_target: 0.3 → 0.08 (was dominating, now breadcrumb)
- held_gain: 1.0 → 7.5 (pickup is key milestone)
- shot_scored: 1.5 → 20.0 (goal achievement must dominate)
- score_delta: 0.05 → 0.0 (redundant + delayed credit assignment)
- dry_fire: 50.0 → 10.0 (harsh but recoverable)

Hierarchy: Scoring (60) > Pickup (22.5) > Navigation (6) > Milestones (1-2)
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
    backward_penalty: float = 0.1 # Dense - discourage reverse driving
    backward_velocity_thresh: float = 0.5 # Threshold - velocity below which backward_penalty applies

    # ===========================================
    # PICKUP & CARRY SHAPING
    # ===========================================
    held_gain: float = 7.5 # Sparse - major milestone when artifact count increases (key action)
    enter_launch_legal: float = 1.0 # Sparse - first entry into legal launch zone (milestone)
    enter_shot_ready: float = 1.0 # Sparse - achieving proper aim in launch zone (milestone)
    carry_step: float = 0.02 # Dense - time penalty while carrying (creates urgency to shoot)

    # ===========================================
    # SHOOTING SHAPING
    # ===========================================
    shot_attempt: float = 0.0  # Sparse - DISABLED to prevent launch-spam exploitation
    shot_scored: float = 20.0 # Sparse - DOMINANT REWARD scaled by load (goal achievement)

    # ===========================================
    # PENALTIES
    # ===========================================
    stuck_step: float = 0.2 # Dense - penalty for immobility (encourages movement)
    spin_step: float = 0.2 # Dense - penalty for spinning in place (encourages purposeful motion)
    contact_foul: float = 1.0 # Sparse - collision with robot or wall
    illegal_throw: float = 1.0 # Sparse - shooting outside legal launch zone
    dry_fire: float = 10.0 # Sparse - shooting with no ammo (strong deterrent, 2× max reward)


DEFAULT_REWARD_WEIGHTS = RewardWeights()
