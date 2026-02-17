print("[demo] file executed (top-level) ✅", flush=True)

import os, sys, time, argparse


print("[demo] importing env...", flush=True)
from src.robotzoo_env import make_decode_env, simple_scripted_policy, AILevel
print("[demo] imports OK ✅", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--max_steps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    print("[demo] starting main()", flush=True)

    env = make_decode_env(
    render_mode=None if args.headless else "human",
    cfg=None,
    reward_weights=None,
    npc_policy_fn=simple_scripted_policy,
    hero_level=AILevel.SMART,
    opp_level=AILevel.SMART,
    controlled_robot_idx=0,
)


    env.ai_levels[0] = AILevel.SMART   # hero scripted in this demo
    env.ai_levels[1] = AILevel.SMART   # teammate
    env.ai_levels[2] = AILevel.BASIC   # opponent
    env.ai_levels[3] = AILevel.BASIC   # opponent

    obs, info = env.reset(seed=args.seed)
    print("[demo] reset OK | motif:", info.get("motif"), "| period:", info.get("period"), flush=True)

    done = False
    steps = 0
    last_print = time.time()

    while not done and steps < args.max_steps:
        hero = env.state.robots[env.controlled_robot_idx]
        action = simple_scripted_policy(
            hero, env.state, env.cfg,
            launch_legal_fn=env._launch_is_legal,
            launch_legal_at_fn=env._launch_is_legal_at,
            level=env.ai_levels[0],
        )

        obs, r, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        steps += 1

        if not args.headless:
            env.render()

        if time.time() - last_print > 1.0:
            last_print = time.time()
            print(
                f"[demo] step={steps} t={info.get('time',0):.1f} "
                f"red={info.get('red_score',0)} blue={info.get('blue_score',0)} "
                f"hero_pick={info.get('hero_pick_success',0)} hero_shots={info.get('hero_shot_attempts',0)}",
                flush=True
            )

    print("[demo] finished | steps:", steps, "| final red/blue:", info.get("red_score"), info.get("blue_score"), flush=True)
    env.close()

if __name__ == "__main__":
    main()
