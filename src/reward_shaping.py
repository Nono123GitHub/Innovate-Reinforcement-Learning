"""RL reward shaping weights. Single source of truth for reward knobs.

VERSION 8: Extend action mask + aim reward.

Key changes from V7:
- illegal_throw: 10.0 → 0.0 (mechanically prevented by action mask)
- dry_fire:      10.0 → 0.0 (mechanically prevented by action mask)
- enter_shot_ready: 1.0 → 4.0 (incentivize aiming before shooting)

ACTION MASK (src/action_mask_wrapper.py):
  Launch is blocked UNLESS robot has artifacts AND is in legal zone.
  This mechanically prevents both dry fires and illegal throws.

DIAGNOSIS: V7 at 500k steps showed 3% shot accuracy — agent reaches legal
zone and fires but doesn't aim at goal. enter_shot_ready was 1.0 (too weak).
Raising to 4.0 creates a milestone staircase:
  pickup (+12) → enter zone (+4) → aim at goal (+4) → score (+20-60)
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
    held_gain: float = 12.0 # Sparse - major milestone when artifact count increases (key action)
    enter_launch_legal: float = 4.0 # Sparse - first entry into legal launch zone (4× V6: 33% of held_gain)
    enter_shot_ready: float = 4.0 # Sparse - achieving proper aim in launch zone (milestone)
    carry_step: float = 0.02 # Dense - time penalty while carrying (creates urgency to shoot)

    # ===========================================
    # SHOOTING SHAPING
    # ===========================================
    shot_attempt: float = 0.0  # Sparse - DISABLED to prevent launch-spam exploitation
    shot_scored: float = 20.0 # Sparse - DOMINANT REWARD scaled by load (goal achievement)

    # ===========================================
    # PENALTIES
    # ===========================================
    stuck_step: float = 0.5 # Dense - penalty for immobility (drives movement/exploration)
    spin_step: float = 0.5 # Dense - penalty for spinning in place (drives purposeful motion)
    contact_foul: float = 3.0 # Sparse - collision with robot or wall
    illegal_throw: float = 0.0 # MASKED by ActionMaskWrapper — launch blocked outside legal zone
    dry_fire: float = 0.0 # MASKED by ActionMaskWrapper — launch blocked when empty


DEFAULT_REWARD_WEIGHTS = RewardWeights()
