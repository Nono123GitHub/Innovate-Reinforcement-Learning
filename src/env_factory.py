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
    action_masking: bool = False,
    fast_opponents: bool = False,
):
    """Factory for SB3 VecEnv + optional VecNormalize.

    action_masking: If True, block launch unless shot-ready (ammo + legal zone + range + aim).
    fast_opponents: If True, override opp_level with AILevel.RANDOM for all NPC opponents.
                    Recommended for training — eliminates the expensive candidate-search
                    geometry loop in scripted_ai (~4.5× throughput gain). Use opp_level
                    for eval/demo where opponent quality matters.
    """
    try:
        from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
    except ImportError:
        raise RuntimeError("stable-baselines3>=2.0.0 required for make_decode_vec_env()")

    n_envs = int(n_envs)

    _train_opp_level = AILevel.RANDOM if fast_opponents else opp_level

    def _make_thunk(rank: int):
        def _init():
            env = make_decode_env(
                render_mode=None,
                cfg=cfg,
                reward_weights=reward_weights,
                rl_auto_only=rl_auto_only,
                npc_policy_fn=npc_policy_fn,
                hero_level=hero_level,
                opp_level=_train_opp_level,
                controlled_robot_idx=controlled_robot_idx,
            )

            # Apply action masking if enabled
            if action_masking:
                from src.action_mask_wrapper import ActionMaskWrapper
                env = ActionMaskWrapper(env)

            return env
        return _init

    thunks = [_make_thunk(i) for i in range(n_envs)]
    # SubprocVecEnv runs each env in its own process (true parallelism, bypasses GIL).
    # Fall back to DummyVecEnv for n_envs=1 (no subprocess overhead).
    vec = SubprocVecEnv(thunks) if n_envs > 1 else DummyVecEnv(thunks)

    if seed is not None:
        vec.seed(int(seed))

    if vecnormalize:
        vec = VecNormalize(vec, norm_obs=norm_obs, norm_reward=norm_reward, clip_obs=float(clip_obs))

    return vec
