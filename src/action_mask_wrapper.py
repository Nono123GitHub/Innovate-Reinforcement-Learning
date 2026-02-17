"""
Action Masking Wrapper - Prevents invalid actions.

Physically prevents agent from launching unless it has artifacts AND
is in a legal launch zone.  This is stronger than penalties — the agent
literally cannot make the mistake.

Masked actions (launch blocked when):
  1. artifacts_held == 0  (dry fire)
  2. not in legal zone    (illegal throw)

Note: This checks pre-physics state.  A belt-and-suspenders check in
apply_interactions() catches the edge case where the robot moves out
of the legal zone during the physics step.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np


class ActionMaskWrapper(gym.ActionWrapper):
    """
    Mask invalid launch actions before the environment sees them.

    Launch (action[3] > 0.5) is only allowed when BOTH conditions hold:
      - artifacts_held > 0   (obs[3])
      - in legal launch zone (obs[21])

    This mechanically prevents dry fires AND illegal throws.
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
        if action[3] <= 0.5:
            return action

        try:
            obs = self.env.unwrapped._get_obs() if hasattr(self.env, 'unwrapped') else None

            if obs is not None:
                artifacts_held = int(obs[3])   # obs[3]  = len(robot.artifacts_held)
                is_legal_zone = obs[21] > 0.5  # obs[21] = is_in_legal_zone

                # Allow launch ONLY when holding artifacts AND in legal zone
                if not (artifacts_held > 0 and is_legal_zone):
                    action[3] = -1.0
                    self.masked_launches += 1
        except Exception:
            pass

        return action

    def reset(self, **kwargs):
        self.masked_launches = 0
        return self.env.reset(**kwargs)
