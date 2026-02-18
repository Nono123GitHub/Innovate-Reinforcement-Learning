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

Push (action[4]) is only allowed when robot is in its own gate zone.
This hard-blocks G417 opponent-gate fouls before the env sees them.

Note: This checks pre-physics state.  A belt-and-suspenders check in
apply_interactions() catches the edge case where the robot moves out
of the legal zone during the physics step.

Performance: reads robot state directly instead of calling _get_obs(),
avoiding a redundant full observation build on every masked step.
"""
from __future__ import annotations

import math

import gymnasium as gym
import numpy as np

from src.decode_types import Alliance


class ActionMaskWrapper(gym.ActionWrapper):
    """
    Mask invalid launch and push actions before the environment sees them.

    Launch (action[3] > 0.2) is only allowed when ALL conditions hold:
      - artifacts_held > 0      (direct: len(robot.artifacts_held))
      - in legal launch zone    (direct: env._launch_is_legal(robot))
      - dist_to_goal <= range   (direct: hypot to goal pos)
      - |angle_error| <= tol    (direct: atan2 to goal, normalized)

    Push (action[4] > 0.5) is only allowed when:
      - robot inside own gate zone rect (direct: cfg.field rect check)

    ball_sel (action[5]) is always passed through unmodified.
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
                   launch is action[3], triggers if > 0.2
                   push_gate is action[4], triggers if > 0.5
                   ball_sel is action[5], passed through unmodified (env clamps to valid slot)

        Returns:
            Masked action with invalid actions prevented
        """
        wants_launch = action[3] > 0.2
        wants_push = action[4] > 0.5

        if not wants_launch and not wants_push:
            return action

        try:
            base = self.env.unwrapped
            robot = base.state.robots[base.controlled_robot_idx]
            is_red = robot.alliance == Alliance.RED

            # --- Launch mask ---
            if wants_launch:
                artifacts_held = len(robot.artifacts_held)
                is_legal_zone = base._launch_is_legal(robot)

                if is_legal_zone and artifacts_held > 0:
                    # Only compute geometry if the cheaper checks pass
                    gx, gy = base.cfg.field.RED_GOAL_POS if is_red else base.cfg.field.BLUE_GOAL_POS
                    dx = gx - robot.x
                    dy = gy - robot.y
                    dist_to_goal = math.hypot(dx, dy)
                    # Normalize angle error to [-π, π]
                    angle_error = math.atan2(dy, dx) - robot.angle
                    angle_error = (angle_error + math.pi) % (2.0 * math.pi) - math.pi

                    can_score = (
                        dist_to_goal <= self._launch_range
                        and abs(angle_error) <= self._launch_angle_tol
                    )
                else:
                    can_score = False

                if not can_score:
                    action[3] = -1.0
                    self.masked_launches += 1

            # --- Push mask (G417 prevention) ---
            # Only allow push when robot is in its own gate zone.
            if wants_push:
                gate_rect = base.cfg.field.RED_GATE_ZONE_RECT if is_red else base.cfg.field.BLUE_GATE_ZONE_RECT
                rx, ry, rw, rh = gate_rect
                is_in_own_gate_zone = (rx <= robot.x <= rx + rw) and (ry <= robot.y <= ry + rh)
                if not is_in_own_gate_zone:
                    action[4] = -1.0
                    self.masked_pushes += 1

        except (AttributeError, IndexError):
            pass

        return action

    def reset(self, **kwargs):
        self.masked_launches = 0
        self.masked_pushes = 0
        return self.env.reset(**kwargs)
