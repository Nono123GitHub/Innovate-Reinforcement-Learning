"""RL reward shaping weights. Single source of truth for reward knobs.

VERSION 6: Fix launch spam exploit.

Key changes from V5:
- illegal_throw: 1.0 → 10.0 (match dry_fire - agent was exploiting low penalty)
- held_gain: 7.5 → 12.0 (increase pickup incentive)
- contact_foul: 1.0 → 3.0 (agent has 4.4× more fouls than baseline)
- stuck_step: 0.2 → 0.5 (agent stuck in flatline loops)
- spin_step: 0.2 → 0.5 (discourage action spam)

CRITICAL FIX: Agent learned to spam launch from illegal positions because
illegal_throw=-1.0 was much cheaper than dry_fire=-10.0. Now both are -10.0.

Hierarchy: Scoring (60) > Pickup (36) > Navigation (6) > Milestones (1-2)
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
    stuck_step: float = 0.5 # Dense - penalty for immobility (encourages movement)
    spin_step: float = 0.5 # Dense - penalty for spinning in place (encourages purposeful motion)
    contact_foul: float = 3.0 # Sparse - collision with robot or wall
    illegal_throw: float = 10.0 # Sparse - CRITICAL: must match dry_fire to prevent exploit
    dry_fire: float = 10.0 # Sparse - shooting with no ammo (strong deterrent, 2× max reward)


DEFAULT_REWARD_WEIGHTS = RewardWeights()
