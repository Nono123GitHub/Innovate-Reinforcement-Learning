from __future__ import annotations

import os
from typing import Optional

try:
    from src.callbacks import DojoMetricsCallback
except ModuleNotFoundError:
    # fallback when src is imported as a package
    from .callbacks import DojoMetricsCallback


# ============================================================
# TRAINING (used by main.py and engines/robotzoo_3_7.py wrapper)
# ============================================================

def _resolve_dojo_paths() -> tuple[str, str, str]:
    """Return (dojo_root, model_path_no_ext, vecnorm_path)."""
    script_path = os.path.abspath(__file__)
    script_dir = os.path.dirname(script_path)
    dojo_root = os.path.abspath(os.path.join(script_dir, ".."))
    target_dir = os.path.join(dojo_root, "outputs", "models")
    os.makedirs(target_dir, exist_ok=True)
    model_path = os.path.join(target_dir, "decode_ppo")          # -> decode_ppo.zip
    stats_path = os.path.join(target_dir, "vec_normalize.pkl")   # -> vec_normalize.pkl
    return dojo_root, model_path, stats_path


def train_decode(
    *,
    total_timesteps: int = 100_000,
    seed: Optional[int] = None,
    resume: bool = False,
) -> None:
    """Train PPO (Stable-Baselines3) and save the model + VecNormalize stats.

    Default behavior (resume=False) matches the previous implementation:
      - starts a fresh PPO model
      - uses VecNormalize(norm_obs=True, norm_reward=True)

    When resume=True:
      - if outputs/models/decode_ppo.zip exists, loads it
      - if outputs/models/vec_normalize.pkl exists, loads it via VecNormalize.load(...)

    Outputs (unchanged):
      Dojo/outputs/models/decode_ppo.zip
      Dojo/outputs/models/vec_normalize.pkl
    """
    # Lazy imports so importing this module doesn't drag in Gym/env code.
    from src.decode_types import AILevel
    from src.engines.robotzoo_3_7 import make_decode_vec_env

    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import VecNormalize, VecCheckNan
    except ImportError as e:
        raise RuntimeError("stable-baselines3>=2.0.0 required") from e

    dojo_root, model_path_no_ext, stats_path = _resolve_dojo_paths()
    model_zip_path = model_path_no_ext + ".zip"

    # Build base VecEnv (no VecNormalize yet) so we can VecNormalize.load on resume.
    base_venv = make_decode_vec_env(
        n_envs=1,
        seed=seed,
        cfg=None,
        reward_weights=None,
        npc_policy_fn=None,
        hero_level=AILevel.SMART,
        opp_level=AILevel.SMART,
        controlled_robot_idx=0,
        vecnormalize=False,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
    )

    # VecNormalize: load if resuming and stats exist, else create new.
    if resume and os.path.exists(stats_path):
        vec_env = VecNormalize.load(stats_path, base_venv)
        loaded_stats = True
    else:
        vec_env = VecNormalize(
            base_venv,
            training=True,
            norm_obs=True,
            norm_reward=True,
            clip_obs=10.0,
        )
        loaded_stats = False

    vec_env.training = True
    vec_env.norm_reward = True

    # Safety wrapper (helps catch NaNs early during training)
    env = VecCheckNan(vec_env, raise_exception=True)

    callback = DojoMetricsCallback(prefix="dojo")

    # Model: load if resuming and model exists, else new.
    if resume and os.path.exists(model_zip_path):
        model = PPO.load(model_zip_path, env=env, device="auto")
        reset_num_timesteps = False
        loaded_model = True
    else:
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            learning_rate=3e-4,
            ent_coef=0.01,
            batch_size=64,
        )
        reset_num_timesteps = True
        loaded_model = False

    print("\n" + "=" * 60)
    print("TRAIN (PPO)")
    print("=" * 60)
    print(f"Dojo root: {dojo_root}")
    print(f"Model path: {model_zip_path}  ({'resume' if loaded_model else 'fresh'})")
    print(f"VecNorm:   {stats_path}       ({'loaded' if loaded_stats else 'new'})")
    print(f"Seed:      {seed}")
    print(f"Timesteps: {int(total_timesteps)}")
    print("=" * 60)

    try:
        model.learn(
            total_timesteps=int(total_timesteps),
            callback=callback,
            log_interval=1,
            reset_num_timesteps=reset_num_timesteps,
        )
    except KeyboardInterrupt:
        print("\nTraining interrupted by user. Saving partial progress...")

    # Save model + VecNormalize stats (save VecNormalize, not VecCheckNan)
    model.save(model_path_no_ext)
    try:
        vec_env.save(stats_path)
    except Exception as e:
        print("WARNING: could not save VecNormalize stats:", repr(e))

    print("Saved model:", model_zip_path)
    print("Saved vecnormalize stats:", stats_path)

    env.close()
