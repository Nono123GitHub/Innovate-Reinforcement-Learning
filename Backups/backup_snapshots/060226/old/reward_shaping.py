from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True)
class RewardWeights:
    # Score shaping
    score_delta: float = 0.02

    # Navigation shaping (moving toward nearest artifact)
    approach_artifact: float = 0.12

    # Immediate reward when robot inventory increases
    held_gain: float = 2.0

    # Hero diagnostics shaping (per-step deltas)
# Hero diagnostics shaping (per-step deltas)
    stuck_step: float = 0.05
    spin_step: float = 0.10
    contact_foul: float = 15.0
    illegal_throw: float = 50.0

    # Hero task shaping
    pick_success: float = 2.0
    shot_attempt: float = 0.1
    shot_scored: float = 25.0


DEFAULT_REWARD_WEIGHTS = RewardWeights()
