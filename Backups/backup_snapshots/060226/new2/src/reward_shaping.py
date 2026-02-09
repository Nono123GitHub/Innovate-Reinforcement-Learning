from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True)
class RewardWeights:
    # Score shaping
    score_delta: float = 0.02

    # Navigation shaping
    # - When NOT holding: progress toward nearest artifact
    # - When holding: progress toward your alliance goal
    approach_artifact: float = 0.20

    # Immediate reward when robot inventory increases
    held_gain: float = 1.0

    # Hero diagnostics shaping (per-step deltas)
    stuck_step: float = 0.15
    spin_step: float = 0.25
    contact_foul: float = 15.0
    illegal_throw: float = 50.0

    # Hero task shaping
    pick_success: float = 3.0
    shot_attempt: float = 0.75
    shot_scored: float = 25.0

    # --- Conversion / anti-stall shaping (minimal, high impact) ---
    # Small per-step carry penalty while holding any artifact (discourages hoarding / spinning while holding)
    carry_step: float = 0.02

    # One-time bonus per carry-cycle when holding and entering a legal launch state (teaches "go to legal zone")
    enter_launch_legal: float = 2.0

    # One-time bonus per carry-cycle when holding and reaching a fully "shot-ready" state (legal + in range + aligned)
    enter_shot_ready: float = 3.0


DEFAULT_REWARD_WEIGHTS = RewardWeights()
