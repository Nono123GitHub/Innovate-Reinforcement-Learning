from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RewardWeights:
    # Score shaping (alliance score delta, excluding shots to avoid double counting)
    score_delta: float = 0.02

    # Navigation shaping (progress toward nearest artifact when inventory not full)
    approach_artifact: float = 0.20  # was 0.12

    # Immediate reward when robot inventory increases (artifact picked up)
    held_gain: float = 2.0

    # Hero diagnostics shaping (per-step deltas; positive magnitudes, subtracted in reward_fn)
    stuck_step: float = 0.08
    spin_step: float = 0.25
    contact_foul: float = 15.0
    illegal_throw: float = 50.0

    # Hero task shaping
    pick_success: float = 2.0
    shot_attempt: float = 0.5
    shot_scored: float = 25.0

    # Conversion shaping (prevents "hoard & spin" policies)
    carry_step: float = 0.003        # penalty per step while holding >=1 artifact
    enter_launch_legal: float = 1.0  # bonus ONCE per episode when first becoming legal-to-launch while holding
    enter_shot_ready: float = 2.0    # bonus ONCE per episode when first becoming ready-to-score while holding


DEFAULT_REWARD_WEIGHTS = RewardWeights()
