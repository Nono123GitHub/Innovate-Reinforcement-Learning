"""
train_ppo.py - Unified PPO training for DECODE environment.

This is the SINGLE source of truth for training configuration.
DO NOT use train_decode.py - it has been deprecated due to bugs.

Key configuration (aligned with RewardWeights V5):
- NPC policy ALWAYS enabled (simple_scripted_policy)
- VecNormalize: norm_reward=True (normalizes V5 rewards 20-100 → stable [-1,1])
- Increased batch_size (1024) as running on GPU
- Explicit AI level configuration
- Uses DEFAULT_REWARD_WEIGHTS from reward_shaping.py (single source of truth)
- Entropy coefficient: 0.01 (low to prevent random launch spam)
"""
import os
import argparse
from typing import Optional
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecCheckNan, VecNormalize

from src.callbacks import DojoMetricsCallback
try:
    # Preferred (single import surface)
    from src.robotzoo_env import make_decode_vec_env, simple_scripted_policy, AILevel
except ModuleNotFoundError:
    # Fallback (direct modules)
    from src.engines.robotzoo_3_7 import make_decode_vec_env
    from src.scripted_ai import simple_scripted_policy
    from src.decode_types import AILevel

# Single source of truth for reward weights
from src.reward_shaping import RewardWeights, DEFAULT_REWARD_WEIGHTS


def _set_npc_levels(
    vec_env,
    teammate_level: AILevel,
    opp_level: AILevel,
    *,
    set_opponents: bool = True,
) -> None:
    """Unwrap VecNormalize/DummyVecEnv layers and set ai_levels on each base env."""
    e = vec_env
    while hasattr(e, "venv"):   # unwrap VecNormalize-like
        e = e.venv
    if hasattr(e, "envs"):
        for sub in e.envs:
            base = getattr(sub, "unwrapped", sub)
            if hasattr(base, "ai_levels"):
                base.ai_levels[1] = teammate_level
                if set_opponents:
                    base.ai_levels[2] = opp_level
                    base.ai_levels[3] = opp_level


# ============================================================
# Paths
# ============================================================
DOJO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

OUT_MODELS = os.path.join(DOJO_ROOT, "outputs", "models")
OUT_LOGS   = os.path.join(DOJO_ROOT, "outputs", "logs", "tensorboard")

os.makedirs(OUT_MODELS, exist_ok=True)
os.makedirs(OUT_LOGS, exist_ok=True)

MODEL_SAVE_PATH   = os.path.join(OUT_MODELS, "decode_ppo")            # -> decode_ppo.zip
VECNORM_SAVE_PATH = os.path.join(OUT_MODELS, "vec_normalize.pkl")     # -> vec_normalize.pkl


# ============================================================
# Training Configuration (STANDARDIZED)
# ============================================================

TRAINING_CONFIG = {
    # --- Environment Config ---
    "n_envs": 1,               # Overridden by command line / main.py
    "norm_obs": True,
    "norm_reward": True,       # V5 rewards (20-100 range) normalized to [-1, 1]
    "clip_obs": 10.0,
    "rl_auto_only": True,      # Train only on AUTO + TRANSITION periods

    # --- PPO / GPU Config ---
    "learning_rate": 1e-4,
    "ent_coef": 0.005,          
    "batch_size": 1024,        # Optimized for GPU throughput
    "n_steps": 2048,           # Steps per update (required for GPU efficiency)
    "n_epochs": 10,            # PPO epochs
    "gamma": 0.99,             # Discount factor
    "gae_lambda": 0.95,        # GAE smoothing
    "clip_range": 0.2,         # PPO Clip
}

def build_reward_weights() -> RewardWeights:
    """Return reward weights from the single source of truth."""
    return DEFAULT_REWARD_WEIGHTS


def train_ppo(
    *,
    timesteps: int,
    seed: Optional[int] = None,
    resume: bool = False,
    teammate_level: AILevel = AILevel.SMART,
    opp_level: AILevel = AILevel.EXPERT,
    reward_w: Optional[RewardWeights] = None,
    n_envs: int = 1,
) -> None:
    """Train PPO and save model + VecNormalize stats to outputs/models/.

    Args:
        timesteps: Total training timesteps
        seed: Random seed (None for random)
        resume: If True, load existing model/stats and continue training
        teammate_level: AI level for teammate robot
        opp_level: AI level for opponent robots
        reward_w: Custom reward weights (uses DEFAULT_REWARD_WEIGHTS if None)
        n_envs: Number of parallel environments
    """
    reward_w = reward_w or build_reward_weights()

    # Enforce fair training difficulty: opponents are always EXPERT.
    if opp_level != AILevel.EXPERT:
        print(f"[TRAIN] Overriding opp_level={opp_level.name} -> EXPERT (fair training policy)")
        opp_level = AILevel.EXPERT

    print("=" * 60)
    print("DECODE PPO Training")
    print("=" * 60)
    print(f"Timesteps:     {timesteps:,}")
    print(f"Resume:        {resume}")
    print(f"Seed:          {seed}")
    print(f"N Envs:        {n_envs}")
    print(f"Teammate:      {teammate_level.name}")
    print(f"Opponent:      {opp_level.name}")
    print(f"Batch Size:    {TRAINING_CONFIG['batch_size']}")
    print(f"Norm Reward:   {TRAINING_CONFIG['norm_reward']}")
    print(f"NPC Policy:    simple_scripted_policy (ENABLED)")
    print(f"Action Mask:   ENABLED (block launch unless shot-ready: ammo + legal zone + range + aim)")
    print(f"Fast Opps:     DISABLED (opponents fixed to EXPERT)")
    print("=" * 60)

    # --- Base VecEnv (no VecNormalize yet) ---
    # CRITICAL: npc_policy_fn MUST be set to simple_scripted_policy
    # Without this, NPCs don't move during training!
    # ACTION MASKING ENABLED: Blocks launch unless shot-ready (ammo + legal zone + range + aim)
    fast_opponents = False  # FAIRNESS: keep opponents at configured EXPERT level
    base_venv = make_decode_vec_env(
        n_envs=n_envs,
        seed=seed,
        cfg=None,
        reward_weights=reward_w,
        rl_auto_only=TRAINING_CONFIG["rl_auto_only"],
        npc_policy_fn=simple_scripted_policy,  # CRITICAL: NPCs must move!

        hero_level=AILevel.SMART,      # controlled robot, AILevel here is not used for control
        opp_level=opp_level,
        controlled_robot_idx=0,

        vecnormalize=False,           # we handle VecNormalize explicitly below
        norm_obs=TRAINING_CONFIG["norm_obs"],
        norm_reward=TRAINING_CONFIG["norm_reward"],
        clip_obs=TRAINING_CONFIG["clip_obs"],
        action_masking=True,          # ENABLED: Block launch unless shot-ready (ammo + zone + range + aim)
        fast_opponents=fast_opponents,
    )

    # --- VecNormalize (load if resuming) ---
    if resume and os.path.exists(VECNORM_SAVE_PATH):
        print(f"[TRAIN] Loading VecNormalize stats: {VECNORM_SAVE_PATH}")
        vec_env = VecNormalize.load(VECNORM_SAVE_PATH, base_venv)
    else:
        vec_env = VecNormalize(
            base_venv,
            training=True,
            norm_obs=TRAINING_CONFIG["norm_obs"],
            norm_reward=TRAINING_CONFIG["norm_reward"],
            clip_obs=TRAINING_CONFIG["clip_obs"],
        )

    # Training settings (CONSISTENT)
    vec_env.training = True
    vec_env.norm_reward = TRAINING_CONFIG["norm_reward"]

    # Force teammate/opponents explicitly
    _set_npc_levels(
        vec_env,
        teammate_level=teammate_level,
        opp_level=opp_level,
        set_opponents=not fast_opponents,
    )

    # Wrap with NaN checker for training safety
    env = VecCheckNan(vec_env, raise_exception=True)

    # PYTORCH 2.0+ SPEED OPTIMIZATION: enable TF32 on Ampere+ GPUs (free ~15-30% speedup)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")

    # --- Model (resume or fresh) ---
    model_path = MODEL_SAVE_PATH + ".zip"
    if resume and os.path.exists(model_path):
        print(f"[TRAIN] Resuming from: {model_path}")
        model = PPO.load(model_path, env=env, device="auto")
        model.verbose = 0
        model.tensorboard_log = OUT_LOGS
        reset_num_timesteps = False
    else:
        if resume:
            print("[TRAIN] Resume requested but no checkpoint found. Starting fresh.")
        print("[TRAIN] Creating new PPO model")
        model = PPO(
            "MlpPolicy",
            env,
            verbose=0,
            learning_rate=TRAINING_CONFIG["learning_rate"],
            ent_coef=TRAINING_CONFIG["ent_coef"],
            batch_size=TRAINING_CONFIG["batch_size"],
            n_steps=TRAINING_CONFIG["n_steps"],
            n_epochs=TRAINING_CONFIG["n_epochs"],
            gamma=TRAINING_CONFIG["gamma"],
            gae_lambda=TRAINING_CONFIG["gae_lambda"],
            clip_range=TRAINING_CONFIG["clip_range"],
            tensorboard_log=OUT_LOGS,
            device="auto",
        )

        reset_num_timesteps = True

    # --- Training ---
    callback = DojoMetricsCallback(prefix="dojo")
    
    print(f"\n[TRAIN] Starting training for {timesteps:,} timesteps...")
    try:
        model.learn(
            total_timesteps=int(timesteps),
            callback=callback,
            log_interval=10,
            reset_num_timesteps=reset_num_timesteps,
        )
    except KeyboardInterrupt:
        print("\n[TRAIN] Interrupted by user. Saving partial progress...")

    # --- Save model + VecNormalize stats ---
    # IMPORTANT: Save the VecNormalize env, not the VecCheckNan wrapper
    model.save(MODEL_SAVE_PATH)
    try:
        vec_env.save(VECNORM_SAVE_PATH)
    except Exception as e:
        print(f"WARNING: could not save VecNormalize stats: {repr(e)}")

    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"Model saved:     {MODEL_SAVE_PATH}.zip")
    print(f"VecNorm saved:   {VECNORM_SAVE_PATH}")
    print("=" * 60)

    env.close()


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Train PPO agent for DECODE environment.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python train_ppo.py --timesteps 200000
  python train_ppo.py --timesteps 500000 --resume
  python train_ppo.py --timesteps 100000 --opp EXPERT
        """
    )
    ap.add_argument("--timesteps", type=int, default=200_000,
                    help="Total training timesteps (default: 200000)")
    ap.add_argument("--seed", type=int, default=None,
                    help="Random seed (default: None for random)")
    ap.add_argument("--resume", action="store_true",
                    help="Resume from existing model/stats if present")
    ap.add_argument("--teammate", type=str, default="SMART",
                    choices=["BASIC", "SMART", "EXPERT"],
                    help="Teammate AI level (default: SMART)")
    ap.add_argument("--opp", type=str, default="EXPERT",
                    choices=["BASIC", "SMART", "EXPERT"],
                    help="Opponent AI level (default: EXPERT; non-EXPERT is overridden to EXPERT)")
    ap.add_argument("--n-envs", type=int, default=1,
                    help="Number of parallel environments (default: 1)")
    
    args = ap.parse_args()

    teammate_level = getattr(AILevel, args.teammate)
    opp_level = getattr(AILevel, args.opp)

    train_ppo(
        timesteps=int(args.timesteps),
        seed=args.seed,
        resume=bool(args.resume),
        teammate_level=teammate_level,
        opp_level=opp_level,
        n_envs=args.n_envs,
    )


if __name__ == "__main__":
    main()
