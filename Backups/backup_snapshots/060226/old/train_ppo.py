import os, sys

def _set_npc_levels(vec_env, teammate_level, opp_level):
    """
    Works through VecNormalize/DummyVecEnv layers and sets ai_levels on each base env.
    """
    e = vec_env
    while hasattr(e, "venv"):   # unwrap VecNormalize-like
        e = e.venv
    if hasattr(e, "envs"):
        for sub in e.envs:
            base = getattr(sub, "unwrapped", sub)
            if hasattr(base, "ai_levels"):
                base.ai_levels[1] = teammate_level
                base.ai_levels[2] = opp_level
                base.ai_levels[3] = opp_level

DOJO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecCheckNan
from src.callbacks import DojoMetricsCallback
from src.robotzoo_env import make_decode_vec_env, simple_scripted_policy, AILevel

OUT_MODELS = os.path.join(DOJO_ROOT, "outputs", "models")
OUT_LOGS   = os.path.join(DOJO_ROOT, "outputs", "logs", "tensorboard")

os.makedirs(OUT_MODELS, exist_ok=True)
os.makedirs(OUT_LOGS, exist_ok=True)

MODEL_SAVE_PATH     = os.path.join(OUT_MODELS, "decode_ppo")            # -> decode_ppo.zip
VECNORM_SAVE_PATH   = os.path.join(OUT_MODELS, "vec_normalize.pkl")     # -> vec_normalize.pkl


def _force_npc_levels(vec_env, teammate_level: AILevel, opp_level: AILevel):
    """
    Hard-set NPC difficulty inside the underlying (unwrapped) env(s),
    regardless of how make_decode_vec_env was configured.
    This avoids "teammate accidentally smart during training".
    """
    # VecNormalize wraps a VecEnv in .venv
    base = getattr(vec_env, "venv", vec_env)

    # DummyVecEnv stores envs on .envs
    envs = getattr(base, "envs", None)
    if not envs:
        return

    for e in envs:
        # make_decode_vec_env may return Monitor-wrapped envs; unwrap if needed
        raw = getattr(e, "env", e)
        if hasattr(raw, "ai_levels"):
            raw.ai_levels[1] = teammate_level
            raw.ai_levels[2] = opp_level
            raw.ai_levels[3] = opp_level


def main():
    total_timesteps = 100_000  # start small, then increase

    from src.reward_fn import RewardWeights

    reward_w = RewardWeights(
        score_delta_scale=0.10,

        artifact_progress_scale=0.03,
        pickup_bonus=2.0,
        time_cost_per_step=-0.001,
        shot_attempt_bonus=0.10,
        shot_scored_bonus=8.0,
        illegal_throw_penalty=2.0,
        contact_foul_penalty=0.0,
        collision_penalty=0.05,
        stuck_step_penalty=0.02,
        spin_step_penalty=0.01,
    )

    # Create VecNormalize env (keep a handle to it for saving!)
    vec_env = make_decode_vec_env(
        n_envs=1,
        seed=0,
        cfg=None,
        reward_weights=reward_w,
        npc_policy_fn=simple_scripted_policy,

        hero_level=AILevel.SMART,   # harmless for RL control
        opp_level=AILevel.BASIC,
        controlled_robot_idx=0,

        vecnormalize=True,
        norm_obs=True,
        norm_reward=False,   # IMPORTANT while tuning shaping
        clip_obs=10.0,
    )
    _set_npc_levels(env, teammate_level=AILevel.BASIC, opp_level=AILevel.BASIC)

    # Force teammate/opponents explicitly (so training isn't "carried")
    _force_npc_levels(vec_env, teammate_level=AILevel.BASIC, opp_level=AILevel.BASIC)

    # Wrap with NaN checker for training safety
    env = VecCheckNan(vec_env, raise_exception=True)

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        ent_coef=0.02,
        tensorboard_log=OUT_LOGS,
    )

    callback = DojoMetricsCallback(prefix="dojo")
    model.learn(total_timesteps=total_timesteps, callback=callback, log_interval=1)

    # Save model + VecNormalize stats (SAVE THE ORIGINAL vec_env, not the VecCheckNan wrapper)
    model.save(MODEL_SAVE_PATH)
    try:
        vec_env.save(VECNORM_SAVE_PATH)
    except Exception as e:
        print("WARNING: could not save VecNormalize stats:", repr(e))

    print("Saved model:", MODEL_SAVE_PATH + ".zip")
    print("Saved vecnormalize stats:", VECNORM_SAVE_PATH)

    env.close()


if __name__ == "__main__":
    main()
