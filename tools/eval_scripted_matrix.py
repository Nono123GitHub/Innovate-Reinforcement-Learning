import os
import sys
import numpy as np


from src.robotzoo_env import DecodeEnv, simple_scripted_policy, AILevel

LEVELS = [AILevel.BASIC, AILevel.SMART, AILevel.EXPERT]


def run_one(level_opp, level_tm, hero_level, seed):
    env = DecodeEnv(render_mode=None)
    env.npc_policy_fn = simple_scripted_policy

    # NPC levels (robot 0 is controlled by this script)
    env.ai_levels[1] = level_tm
    env.ai_levels[2] = level_opp
    env.ai_levels[3] = level_opp

    obs, info = env.reset(seed=seed)
    done = False
    steps = 0
    final_info = info if isinstance(info, dict) else {}

    while not done:
        robot = env.state.robots[env.controlled_robot_idx]
        action = simple_scripted_policy(
            robot, env.state, env.cfg,
            launch_legal_fn=env._launch_is_legal,
            launch_legal_at_fn=env._launch_is_legal_at,
            level=hero_level,
        )
        obs, r, terminated, truncated, info = env.step(action)
        done = bool(terminated or truncated)
        steps += 1
        final_info = info if isinstance(info, dict) else {}

    hero = env.state.robots[env.controlled_robot_idx]
    our_is_red = (getattr(hero.alliance, "name", str(hero.alliance)) == "RED")

    red = float(final_info.get("red_score", 0.0))
    blue = float(final_info.get("blue_score", 0.0))
    our = red if our_is_red else blue
    their = blue if our_is_red else red

    color = "red" if our_is_red else "blue"

    return {
        "steps": steps,
        "time": float(final_info.get("time", 0.0)),
        "our": our,
        "their": their,
        "diff": our - their,

        # HERO-only
        "hero_steps": float(final_info.get("hero_steps", 0.0)),
        "hero_stuck_steps": float(final_info.get("hero_stuck_steps", 0.0)),
        "hero_spin_steps": float(final_info.get("hero_spin_steps", 0.0)),
        "hero_stuck_ratio": float(final_info.get("hero_stuck_ratio", 0.0)),
        "hero_spin_ratio": float(final_info.get("hero_spin_ratio", 0.0)),
        "hero_pick_success": float(final_info.get("hero_pick_success", 0.0)),
        "hero_shot_attempts": float(final_info.get("hero_shot_attempts", 0.0)),
        "hero_shot_scored": float(final_info.get("hero_shot_scored", 0.0)),
        "hero_shot_acc": float(final_info.get("hero_shot_acc", 0.0)),
        "hero_contact_fouls": float(final_info.get("hero_contact_fouls", 0.0)),
        "hero_illegal_throws": float(final_info.get("hero_illegal_throws", 0.0)),
        "hero_collisions": float(final_info.get("hero_collisions", 0.0)),

        # Alliance-wide (AUTO/TRANSITION) for OUR color
        "auto_diag_score_our": float(final_info.get(f"auto_diag_score_{color}", 0.0)),
        "auto_diag_fouls_our": float(final_info.get(f"auto_diag_fouls_{color}", 0.0)),
        "auto_diag_pick_success_our": float(final_info.get(f"auto_diag_pick_success_{color}", 0.0)),
        "auto_diag_shot_attempts_our": float(final_info.get(f"auto_diag_shot_attempts_{color}", 0.0)),
        "auto_diag_shot_acc_our": float(final_info.get(f"auto_diag_shot_acc_{color}", 0.0)),
        "auto_diag_stuck_ratio_our": float(final_info.get(f"auto_diag_stuck_ratio_{color}", 0.0)),
        "auto_diag_spin_ratio_our": float(final_info.get(f"auto_diag_spin_ratio_{color}", 0.0)),
    }


def mean(rows, key):
    return float(np.mean([x.get(key, 0.0) for x in rows]))


def main():
    seeds = list(range(10))
    teammate = AILevel.SMART
    hero = AILevel.SMART

    for opp in LEVELS:
        rows = [run_one(opp, teammate, hero, s) for s in seeds]

        print(f"\nOpponents: {opp.name:7} | Teammate: {teammate.name:7} | Hero: {hero.name}")
        print(f"  Score: {mean(rows, 'our'):<6.1f} vs {mean(rows, 'their'):<6.1f} (Diff: {mean(rows, 'diff'):.1f})")

        print(
            "  Movement:"
            f" steps={mean(rows,'hero_steps'):.0f}"
            f" stuck={mean(rows,'hero_stuck_steps'):.0f}"
            f" spin={mean(rows,'hero_spin_steps'):.0f}"
            f" stuck_ratio={mean(rows,'hero_stuck_ratio'):.2%}"
            f" spin_ratio={mean(rows,'hero_spin_ratio'):.2%}"
        )

        print(
            "  Performance:"
            f" picks={mean(rows,'hero_pick_success'):.1f}"
            f" shots={mean(rows,'hero_shot_attempts'):.1f}"
            f" scored={mean(rows,'hero_shot_scored'):.1f}"
            f" acc={mean(rows,'hero_shot_acc'):.2%}"
        )

        print(
            "  Fouls/Collisions:"
            f" contact={mean(rows,'hero_contact_fouls'):.1f}"
            f" illegal={mean(rows,'hero_illegal_throws'):.1f}"
            f" collisions={mean(rows,'hero_collisions'):.1f}"
        )

        print(
            "  Alliance AUTO:"
            f" score={mean(rows,'auto_diag_score_our'):.1f}"
            f" fouls={mean(rows,'auto_diag_fouls_our'):.1f}"
            f" picks={mean(rows,'auto_diag_pick_success_our'):.1f}"
            f" shots={mean(rows,'auto_diag_shot_attempts_our'):.1f}"
            f" acc={mean(rows,'auto_diag_shot_acc_our'):.2%}"
            f" stuck={mean(rows,'auto_diag_stuck_ratio_our'):.2%}"
            f" spin={mean(rows,'auto_diag_spin_ratio_our'):.2%}"
        )


if __name__ == "__main__":
    main()
