from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True)
class RewardWeights:
    # Score shaping
    score_delta: float = 0.02

    # Navigation shaping (moving toward nearest artifact)
    approach_artifact: float = 0.12

    # Immediate reward when robot inventory increases
    held_gain: float = 6.0

    # Hero diagnostics shaping (per-step deltas)
    stuck_step: float = 0.02
    spin_step: float = 0.01
    contact_foul: float = 1.0
    illegal_throw: float = 1.0

    # Hero task shaping
    pick_success: float = 4.0
    shot_attempt: float = 0.1
    shot_scored: float = 2.0


DEFAULT_REWARD_WEIGHTS = RewardWeights()
