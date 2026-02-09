import os, sys
from stable_baselines3 import PPO

DOJO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

from src.robotzoo_env import DecodeEnv, simple_scripted_policy, AILevel

def main():
    model_path = os.path.join(DOJO_ROOT, "outputs", "models", "decode_ppo.zip")
    model = PPO.load(model_path)
    print("Loaded:", model_path)

    env = DecodeEnv(render_mode="human")
    env.npc_policy_fn = simple_scripted_policy

    # Start levels (change in code, or with sliders if your render supports it)
    env.ai_levels[1] = AILevel.SMART     # teammate
    env.ai_levels[2] = AILevel.BASIC     # opp1
    env.ai_levels[3] = AILevel.BASIC     # opp2

    obs, info = env.reset(seed=0)
    ep = 0
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        env.render()

        if terminated or truncated:
            ep += 1
            print(f"[EP {ep}] Red {info.get('red_score')} - Blue {info.get('blue_score')} | "
                  f"Fouls R/B {info.get('auto_diag_fouls_red')}/{info.get('auto_diag_fouls_blue')}")
            obs, info = env.reset(seed=0)

if __name__ == "__main__":
    main()
