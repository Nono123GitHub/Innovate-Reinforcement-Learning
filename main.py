from __future__ import annotations

import sys
import time
import random

import numpy as np

from src.decode_types import AILevel
from src.scripted_ai import simple_scripted_policy
from src.engines.robotzoo_3_7 import make_decode_env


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
    seed_val = None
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

        # Pass the seed here
        obs, info = env.reset(seed=seed_val)

        print("\n" + "=" * 70)
        print("DECODE GAME DEMO v3.2 - SLIDER UI")
        print("=" * 70)
        print("MOTIF:", info["motif"])
        print("-" * 70)
        print("CONTROLS:")
        print("  Use the sliders at the bottom of the window to change AI levels.")
        print("=" * 70)

        try:
            for step in range(20000):
                hero = env.state.robots[env.controlled_robot_idx]

                # Execute Policy with Debug Output AND AI Level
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
                    print(f"Final: Red {info['red_score']} - Blue {info['blue_score']}")
                    print(f"\nRED breakdown: {info['red_breakdown']}")
                    print(f"BLUE breakdown: {info['blue_breakdown']}")
                    print(f"\nPatterns (MOTIF: {info['motif']}):")
                    print(f"  Expected: {info['motif'] * 3}")
                    print(f"  RED:      {info['red_pattern']}")
                    print(f"  BLUE:     {info['blue_pattern']}")
                    print("=" * 70)

                    print("\nRestarting in 3 seconds...")
                    time.sleep(3.0)

                    # Reset for new game
                    obs, info = env.reset(seed=seed_val)
                    print(f"\nNew MOTIF: {info['motif']} → Pattern: {info['motif'] * 3}\n")
                    # Continue loop instead of break

        except KeyboardInterrupt:
            print("\nDemo interrupted.")
        finally:
            env.close()

    elif choice == "2":
        # --- TRAIN MODE ---
        print("\nStarting Training Mode...")
        print("=" * 60)
        print("Using unified train_ppo (fixed NPC policy + consistent settings)")
        print("=" * 60)

        # Set global seeds if provided
        if seed_val is not None:
            random.seed(seed_val)
            np.random.seed(seed_val)
            try:
                import torch
                torch.manual_seed(seed_val)
            except ImportError:
                pass

        # Timesteps
        try:
            steps_input = input("Enter training timesteps (default 200000): ").strip()
            steps = int(steps_input) if steps_input else 200000
        except ValueError:
            print("Invalid number. Using default 200,000.")
            steps = 200000
        
        # NEW: Ask for parallel environments (Default to 7 for your 8 cores)
        env_input = input("Enter Parallel Envs (default 7): ").strip()
        n_envs = int(env_input) if env_input.isdigit() else 7

        resume = input("Resume from last checkpoint? (y/n, default n): ").lower() == 'y'

        # Opponent level
        print("\nOpponent AI Level:")
        print("  [1] BASIC  - Easy opponents")
        print("  [2] SMART  - Medium opponents (default)")
        print("  [3] EXPERT - Hard opponents")
        opp_choice = input("Enter choice (1-3, default 2): ").strip()
        
        if opp_choice == "1":
            opp_level = AILevel.BASIC
        elif opp_choice == "3":
            opp_level = AILevel.EXPERT
        else:
            opp_level = AILevel.SMART

        # Import and run training
        try:
            from tools.train_ppo import train_ppo, build_reward_weights
            
            reward_weights = build_reward_weights()
            print(f"\n-> Timesteps: {steps:,}")
            print(f"-> Resume: {resume}")
            print(f"-> Opponent: {opp_level.name}")
            print(f"-> Seed: {seed_val}")
            print("")
            
            train_ppo(
                timesteps=steps,
                seed=seed_val,
                resume=resume,
                teammate_level=AILevel.SMART,
                opp_level=opp_level,
                reward_w=reward_weights,
                n_envs=n_envs,
            )
            
        except ImportError as e:
            print(f"\nERROR: Could not import train_ppo: {e}")
            print("Make sure tools/train_ppo.py exists and stable-baselines3 is installed.")
            print("\nAlternatively, run directly:")
            print("  python tools/train_ppo.py --timesteps 200000")
            if resume:
                print("  python tools/train_ppo.py --timesteps 200000 --resume")

    elif choice == "3":
        print("Exiting.")
        sys.exit()

    else:
        print("Invalid choice. Please run again and select 1, 2, or 3.")


if __name__ == "__main__":
    main()
