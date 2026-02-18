"""
Action Masking Wrapper - Prevents invalid AND wasteful actions.

Physically prevents agent from launching unless ALL conditions hold:
  1. artifacts_held > 0       (has ammo)
  2. in legal launch zone     (legal position)
  3. within LAUNCH_RANGE      (close enough to goal)
  4. aimed within tolerance   (facing the goal)

Conditions 1-2 prevent dry fires and illegal throws.
Conditions 3-4 prevent the pickup-fire farming exploit where the agent
cycles pickup(+12) -> miss(0 penalty) -> pickup(+12) endlessly without
ever actually scoring.

Push (action[4]) is only allowed when robot is in its own gate zone (obs[28]).
This hard-blocks G417 opponent-gate fouls before the env sees them.

Note: This checks pre-physics state.  A belt-and-suspenders check in
apply_interactions() catches the edge case where the robot moves out
of the legal zone during the physics step.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np


class ActionMaskWrapper(gym.ActionWrapper):
    """
    Mask invalid launch and push actions before the environment sees them.

    Launch (action[3] > 0.5) is only allowed when ALL conditions hold:
      - artifacts_held > 0      (obs[3])
      - in legal launch zone    (obs[21])
      - dist_to_goal <= range   (obs[22] vs LAUNCH_RANGE)
      - |angle_error| <= tol    (obs[23] vs LAUNCH_ANGLE_TOLERANCE)

    Push (action[4] > 0.5) is only allowed when:
      - is_in_own_gate_zone     (obs[28])
    """

    def __init__(self, env):
        super().__init__(env)
        self.masked_launches = 0  # Debug counter
        self.masked_pushes = 0    # Debug counter

        # Cache physics thresholds from the base env config
        base = env.unwrapped if hasattr(env, 'unwrapped') else env
        phy = base.cfg.physics
        self._launch_range = float(phy.LAUNCH_RANGE)
        self._launch_angle_tol = float(phy.LAUNCH_ANGLE_TOLERANCE)

    def action(self, action: np.ndarray) -> np.ndarray:
        """
        Mask invalid actions before environment receives them.

        Args:
            action: [move, turn, pickup, launch, push_gate, ball_sel]
                   launch is action[3], triggers if > 0.5
                   push_gate is action[4], triggers if > 0.5
                   ball_sel is action[5], passed through unmodified (env clamps to valid slot)

        Returns:
            Masked action with invalid actions prevented
        """
        wants_launch = action[3] > 0.5
        wants_push = action[4] > 0.5

        if not wants_launch and not wants_push:
            return action

        try:
            obs = self.env.unwrapped._get_obs() if hasattr(self.env, 'unwrapped') else None

            if obs is not None:
                # --- Launch mask ---
                if wants_launch:
                    artifacts_held = int(obs[3])        # obs[3]  = len(robot.artifacts_held)
                    is_legal_zone = obs[21] > 0.5       # obs[21] = is_in_legal_zone
                    dist_to_goal = float(obs[22])       # obs[22] = euclidean dist to goal
                    angle_error = float(obs[23])        # obs[23] = signed heading error (rad)

                    can_score = (
                        artifacts_held > 0
                        and is_legal_zone
                        and dist_to_goal <= self._launch_range
                        and abs(angle_error) <= self._launch_angle_tol
                    )

                    if not can_score:
                        action[3] = -1.0
                        self.masked_launches += 1

                # --- Push mask (G417 prevention) ---
                # Only allow push when robot is in its own gate zone (obs[28]).
                # This hard-blocks the opponent-gate foul before the env sees it.
                if wants_push:
                    is_in_own_gate_zone = obs[28] > 0.5  # obs[28] = is_in_own_gate_zone
                    if not is_in_own_gate_zone:
                        action[4] = -1.0
                        self.masked_pushes += 1
        except Exception:
            pass

        return action

    def reset(self, **kwargs):
        self.masked_launches = 0
        self.masked_pushes = 0
        return self.env.reset(**kwargs)
