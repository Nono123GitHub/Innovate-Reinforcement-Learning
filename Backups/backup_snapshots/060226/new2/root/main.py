from __future__ import annotations

import sys
import time
import random
from typing import Optional

import numpy as np

from src.decode_types import AILevel
from src.scripted_ai import simple_scripted_policy
from src.engines.robotzoo_3_7 import make_decode_env, train_decode


def _seed_everything(seed_val: Optional[int]) -> None:
    if seed_val is None:
        return
    random.seed(seed_val)
    np.random.seed(seed_val)
    try:
        import torch
        torch.manual_seed(seed_val)
    except ImportError:
        pass


def main() -> None:
    print("\n" + "=" * 60)
    print(" DECODE FTC 2025-2026 - ENVIRONMENT LAUNCHER")
    print("=" * 60)
    print("Select Mode:")
    print("  [1] DEMO  - Watch the scripted AI play a match")
    print("  [2] TRAIN - Train an agent using PPO (Stable Baselines3)")
    print("  [3] EXIT")
    print("-" * 60)

    choice = input("Enter choice (1-3): ").strip()

    # --- Seed Configuration (Optional) ---
    seed_val: Optional[int] = None
    if choice in ["1", "2"]:
        s_input = input("Enter Random Seed (or press Enter for random): ").strip()
        if s_input.isdigit():
            seed_val = int(s_input)
            print(f"-> Using Seed: {seed_val}")
        else:
            print("-> Using Random Seed")

    if choice == "1":
        # --- DEMO MODE ---
        print("\nStarting Demo Mode...")

        env = make_decode_env(
            render_mode="human",
            cfg=None,
            reward_weights=None,
            npc_policy_fn=simple_scripted_policy,
            hero_level=AILevel.SMART,
            opp_level=AILevel.SMART,
            controlled_robot_idx=0,
        )

        obs, info = env.reset(seed=seed_val)

        print("\n" + "=" * 70)
        print("DECODE GAME DEMO v3.2 - SLIDER UI")
        print("=" * 70)
        print("MOTIF:", info.get("motif"))
        print("-" * 70)
        print("CONTROLS:")
        print("  Use the sliders at the bottom of the window to change AI levels.")
        print("=" * 70)

        try:
            for _ in range(20000):
                hero = env.state.robots[env.controlled_robot_idx]

                action = simple_scripted_policy(
                    hero,
                    env.state,
                    env.cfg,
                    launch_legal_fn=env._launch_is_legal,
                    launch_legal_at_fn=env._launch_is_legal_at,
                    level=env.ai_levels[env.controlled_robot_idx],
                    debug_out=env.hero_debug_info,
                )

                obs, reward, terminated, truncated, info = env.step(action)
                env.render()

                if terminated or truncated:
                    print("\n" + "=" * 70)
                    print("GAME ENDED!")
                    print(f"Final: Red {info.get('red_score')} - Blue {info.get('blue_score')}")
                    print(f"\nRED breakdown: {info.get('red_breakdown')}")
                    print(f"BLUE breakdown: {info.get('blue_breakdown')}")
                    print(f"\nPatterns (MOTIF: {info.get('motif')}):")
                    motif = info.get("motif")
                    if motif:
                        print(f"  Expected: {motif * 3}")
                    print(f"  RED:      {info.get('red_pattern')}")
                    print(f"  BLUE:     {info.get('blue_pattern')}")
                    print("=" * 70)

                    print("\nRestarting in 3 seconds...")
                    time.sleep(3.0)

                    obs, info = env.reset(seed=seed_val)
                    print(f"\nNew MOTIF: {info.get('motif')}\n")

        except KeyboardInterrupt:
            print("\nDemo interrupted.")
        finally:
            env.close()

    elif choice == "2":
        # --- TRAIN MODE ---
        print("\nStarting Training Mode...")

        _seed_everything(seed_val)

        resume_in = input("Resume from existing PPO + VecNormalize stats? (y/N): ").strip().lower()
        resume = resume_in in ("y", "yes")

        try:
            steps = int(input("Enter training timesteps (default 100000): ").strip() or "100000")
        except ValueError:
            print("Invalid number. Using default 100,000.")
            steps = 100_000

        # NOTE: train_decode wrapper now accepts **kwargs and forwards to src.train_decode
        train_decode(total_timesteps=steps, seed=seed_val, resume=resume)

    elif choice == "3":
        print("Exiting.")
        sys.exit()

    else:
        print("Invalid choice. Please run again and select 1, 2, or 3.")


if __name__ == "__main__":
    main()
