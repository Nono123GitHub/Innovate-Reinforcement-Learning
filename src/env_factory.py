"""Environment factory helpers for DECODE / RobotZoo.

Keeps environment construction and SB3 vectorization in one place,
so demo/train/eval all build the env the same way.
"""

from __future__ import annotations

from typing import Optional

from src.decode_types import Config, AILevel
from src.reward_shaping import RewardWeights


def make_decode_env(
    *,
    render_mode: str | None = None,
    cfg: Config | None = None,
    reward_weights: RewardWeights | None = None,
    rl_auto_only: bool = False,
    npc_policy_fn=None,
    hero_level: AILevel = AILevel.SMART,
    opp_level: AILevel = AILevel.SMART,
    controlled_robot_idx: int = 0,
) -> "DecodeEnv":
    """
    Single source of truth for constructing DecodeEnv with consistent defaults.

    rl_auto_only: If True, episode terminates when match enters TELEOP (RL trains only on AUTO + TRANSITION).
    """
    if npc_policy_fn is None:
        from src.scripted_ai import simple_scripted_policy as npc_policy_fn

    from src.engines.robotzoo_3_7 import DecodeEnv
    env = DecodeEnv(
        cfg=cfg,
        render_mode=render_mode,
        reward_weights=reward_weights,
        rl_auto_only=rl_auto_only,
    )
    env.controlled_robot_idx = int(controlled_robot_idx)
    env.npc_policy_fn = npc_policy_fn

    try:
        env.ai_levels[0] = hero_level
        env.ai_levels[1] = hero_level
        env.ai_levels[2] = opp_level
        env.ai_levels[3] = opp_level
    except Exception:
        pass

    return env

def make_decode_vec_env(
    *,
    n_envs: int = 8,
    seed: int | None = None,
    cfg: Config | None = None,
    reward_weights: RewardWeights | None = None,
    rl_auto_only: bool = False,
    npc_policy_fn=None,
    hero_level: AILevel = AILevel.SMART,
    opp_level: AILevel = AILevel.SMART,
    controlled_robot_idx: int = 0,
    vecnormalize: bool = True,
    norm_obs: bool = True,
    norm_reward: bool = True,
    clip_obs: float = 10.0,
):
    """Factory for SB3 VecEnv + optional VecNormalize."""
    try:
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    except ImportError:
        raise RuntimeError("stable-baselines3>=2.0.0 required for make_decode_vec_env()")

    n_envs = int(n_envs)

    def _make_thunk(rank: int):
        def _init():
            env = make_decode_env(
                render_mode=None,
                cfg=cfg,
                reward_weights=reward_weights,
                rl_auto_only=rl_auto_only,
                npc_policy_fn=npc_policy_fn,
                hero_level=hero_level,
                opp_level=opp_level,
                controlled_robot_idx=controlled_robot_idx,
            )
            return env
        return _init

    vec = DummyVecEnv([_make_thunk(i) for i in range(n_envs)])

    if seed is not None:
        vec.seed(int(seed))

    if vecnormalize:
        vec = VecNormalize(vec, norm_obs=norm_obs, norm_reward=norm_reward, clip_obs=float(clip_obs))

    return vec
