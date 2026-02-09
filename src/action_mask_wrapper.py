"""
Action Masking Wrapper - Prevents invalid actions.

Physically prevents agent from launching when it has no artifacts.
This is stronger than penalties - agent literally can't make the mistake.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np


class ActionMaskWrapper(gym.ActionWrapper):
    """
    Mask invalid actions to prevent spam exploitation.

    Key insight: Instead of penalizing bad actions AFTER they happen,
    prevent them from happening in the first place.

    Rules:
    - If artifacts_held == 0: Force action[3] (launch) to -1.0 (no launch)
    - This prevents dry fire spam entirely
    """

    def __init__(self, env):
        super().__init__(env)
        self.masked_launches = 0  # Debug counter

    def action(self, action: np.ndarray) -> np.ndarray:
        """
        Mask invalid actions before environment receives them.

        Args:
            action: [vx, vy, omega, launch, push_gate]
                   launch is action[3], triggers if > 0.5

        Returns:
            Masked action with invalid actions prevented
        """
        # Get observation to check artifact count
        # Note: In vectorized envs, we need the latest obs
        # This assumes the obs is available via the unwrapped env
        try:
            obs = self.env.unwrapped._get_obs() if hasattr(self.env, 'unwrapped') else None

            if obs is not None:
                artifacts_held = int(obs[3])  # obs[3] = len(robot.artifacts_held)

                # Mask launch action if no artifacts
                if artifacts_held == 0 and action[3] > 0.5:
                    action[3] = -1.0  # Force NO LAUNCH
                    self.masked_launches += 1
        except Exception:
            # If we can't get obs, don't mask (safer fallback)
            pass

        return action

    def reset(self, **kwargs):
        """Reset and print masking stats if debug enabled."""
        if self.masked_launches > 0:
            # Only print occasionally to avoid spam
            if self.masked_launches > 100:
                print(f"[ActionMask] Prevented {self.masked_launches} invalid launches")
        self.masked_launches = 0
        return self.env.reset(**kwargs)
