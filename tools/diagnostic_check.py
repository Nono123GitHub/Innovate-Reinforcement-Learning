"""
Sanity checks for current training/eval semantics.

This script validates the *current* launch behavior:
- Launch trigger threshold is action[3] > 0.2
- Empty-ammo launch commands do not count as shot attempts
- Illegal-zone launch commands are mechanically suppressed
- No false expectation of dry-fire/illegal-throw penalties (those are masked)
"""
from pathlib import Path
import math
import sys

import numpy as np

# Ensure Dojo root is importable when running as: python tools/diagnostic_check.py
DOJO_ROOT = Path(__file__).resolve().parent.parent
if str(DOJO_ROOT) not in sys.path:
    sys.path.insert(0, str(DOJO_ROOT))

from src.engines.robotzoo_3_7 import make_decode_env
from src.action_mask_wrapper import ActionMaskWrapper
from src.reward_shaping import DEFAULT_REWARD_WEIGHTS
from src.decode_types import AILevel, Artifact, ArtifactColor


def _own_goal_xy(base_env, robot):
    is_red = getattr(robot.alliance, "name", str(robot.alliance)) == "RED"
    return base_env.cfg.field.RED_GOAL_POS if is_red else base_env.cfg.field.BLUE_GOAL_POS


def _place_legal_shot_pose(base_env, robot):
    gx, gy = _own_goal_xy(base_env, robot)
    candidates = [
        (gx - 8.0, gy),
        (gx - 12.0, gy),
        (gx - 8.0, gy - 8.0),
        (gx - 8.0, gy + 8.0),
        (gx - 16.0, gy),
    ]
    for x, y in candidates:
        robot.x = float(x)
        robot.y = float(y)
        robot.angle = math.atan2(gy - robot.y, gx - robot.x)
        if base_env._launch_is_legal(robot):
            return True
    return False


def _reset_hero_counters(base_env):
    base_env.hero_shot_attempts = 0
    base_env.hero_illegal_throws = 0
    base_env.hero_shot_scored = 0


print("=" * 70)
print("DIAGNOSTIC CHECK: Launch / mask semantics")
print("=" * 70)

env = make_decode_env(
    render_mode=None,
    cfg=None,
    reward_weights=DEFAULT_REWARD_WEIGHTS,
    npc_policy_fn=None,
    hero_level=AILevel.SMART,
    opp_level=AILevel.SMART,
    controlled_robot_idx=0,
)
env = ActionMaskWrapper(env)
base = env.unwrapped

obs, info = env.reset(seed=42)
robot = base.state.robots[base.controlled_robot_idx]

print("\n1. OBSERVATION CHECK")
print("-" * 70)
print(f"Observation shape: {obs.shape} (expected (29,))")
print(f"Observation range: [{obs.min():.2f}, {obs.max():.2f}]")
if tuple(obs.shape) == (29,):
    print("PASS: observation shape is current")
else:
    print("WARNING: observation shape mismatch")

print("\n2. LAUNCH THRESHOLD CHECK (> 0.2)")
print("-" * 70)
env.reset(seed=42)
robot = base.state.robots[base.controlled_robot_idx]
ok_pose = _place_legal_shot_pose(base, robot)
robot.artifacts_held.clear()
robot.artifacts_held.append(Artifact(x=robot.x, y=robot.y, color=ArtifactColor.PURPLE))
_reset_hero_counters(base)

if not ok_pose:
    print("WARNING: could not find legal launch pose for threshold test")
else:
    action_lo = np.array([0, 0, 0, 0.19, 0, 0], dtype=np.float32)
    env.step(action_lo)
    attempts_after_lo = int(base.hero_shot_attempts)

    # Reload ammo because high-threshold test should have ammo available.
    if len(robot.artifacts_held) == 0:
        robot.artifacts_held.append(Artifact(x=robot.x, y=robot.y, color=ArtifactColor.PURPLE))

    action_hi = np.array([0, 0, 0, 0.21, 0, 0], dtype=np.float32)
    env.step(action_hi)
    attempts_after_hi = int(base.hero_shot_attempts)

    print(f"Attempts after a3=0.19: {attempts_after_lo}")
    print(f"Attempts after a3=0.21: {attempts_after_hi}")
    if attempts_after_lo == 0 and attempts_after_hi >= 1:
        print("PASS: launch threshold behavior is correct")
    else:
        print("WARNING: launch threshold behavior is unexpected")

print("\n3. EMPTY-LAUNCH SUPPRESSION CHECK")
print("-" * 70)
env.reset(seed=43)
robot = base.state.robots[base.controlled_robot_idx]
_place_legal_shot_pose(base, robot)
robot.artifacts_held.clear()
_reset_hero_counters(base)

env.step(np.array([0, 0, 0, 1.0, 0, 0], dtype=np.float32))
print(f"hero_shot_attempts: {int(base.hero_shot_attempts)} (expected 0)")
print(f"hero_illegal_throws: {int(base.hero_illegal_throws)} (expected 0)")
if int(base.hero_shot_attempts) == 0 and int(base.hero_illegal_throws) == 0:
    print("PASS: empty launch is suppressed")
else:
    print("WARNING: empty launch suppression failed")

print("\n4. ILLEGAL-ZONE LAUNCH SUPPRESSION CHECK")
print("-" * 70)
env.reset(seed=44)
robot = base.state.robots[base.controlled_robot_idx]
robot.x, robot.y = 10.0, 10.0
gx, gy = _own_goal_xy(base, robot)
robot.angle = math.atan2(gy - robot.y, gx - robot.x)
robot.artifacts_held.clear()
robot.artifacts_held.append(Artifact(x=robot.x, y=robot.y, color=ArtifactColor.PURPLE))
_reset_hero_counters(base)

legal_now = bool(base._launch_is_legal(robot))
env.step(np.array([0, 0, 0, 1.0, 0, 0], dtype=np.float32))
print(f"launch_is_legal: {legal_now} (expected False)")
print(f"hero_shot_attempts: {int(base.hero_shot_attempts)} (expected 0)")
print(f"hero_illegal_throws: {int(base.hero_illegal_throws)} (expected 0)")
if (not legal_now) and int(base.hero_shot_attempts) == 0 and int(base.hero_illegal_throws) == 0:
    print("PASS: illegal-zone launch is suppressed")
else:
    print("WARNING: illegal-zone launch suppression failed")

print("\n5. VECNORMALIZE SANITY CHECK")
print("-" * 70)
try:
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    def make_env():
        return make_decode_env(
            render_mode=None,
            reward_weights=DEFAULT_REWARD_WEIGHTS,
            npc_policy_fn=None,
            hero_level=AILevel.SMART,
            opp_level=AILevel.SMART,
            controlled_robot_idx=0,
        )

    vec_env = DummyVecEnv([make_env])
    vec_env = VecNormalize(vec_env, norm_reward=True, norm_obs=True)
    vec_env.reset()

    rewards = []
    action = np.array([[0, 0, 0, -1.0, -1.0, 0.0]], dtype=np.float32)
    for _ in range(10):
        _, r, _, _ = vec_env.step(action)
        rewards.append(float(r[0]))

    finite = all(np.isfinite(rewards))
    print(f"normalized_rewards: {[round(v, 3) for v in rewards]}")
    print("PASS: VecNormalize outputs finite rewards" if finite else "WARNING: non-finite VecNormalize rewards")
    vec_env.close()
except Exception as e:
    print(f"SKIP: VecNormalize check ({e})")

print("\n6. BALL-SEL OVERRIDE CHECK")
print("-" * 70)
env2 = make_decode_env(
    render_mode=None,
    cfg=None,
    reward_weights=DEFAULT_REWARD_WEIGHTS,
    npc_policy_fn=None,
    hero_level=AILevel.SMART,
    opp_level=AILevel.SMART,
    controlled_robot_idx=0,
)
env2 = ActionMaskWrapper(env2)
base2 = env2.unwrapped

obs, info = env2.reset(seed=99)
robot2 = base2.state.robots[base2.controlled_robot_idx]
motif = base2.state.motif
preloaded = [a.color for a in robot2.artifacts_held]
print(f"motif: {motif}")
print(f"preloaded colors: {[c.name for c in preloaded]} (expected motif slots {list(motif[:len(preloaded)])})")

# Verify preload matches motif
preload_ok = all(
    (c == ArtifactColor.PURPLE) == (motif[i] == "P")
    for i, c in enumerate(preloaded)
    if i < len(motif)
)
print(f"preload matches motif: {preload_ok}")

# Move hero to legal launch position and fire 3 balls with WRONG action[5]=0.99
ok_pose2 = _place_legal_shot_pose(base2, robot2)
if not ok_pose2:
    print("WARNING: could not find legal launch pose for ball-sel override test")
else:
    _reset_hero_counters(base2)
    base2.hero_shot_color_match = 0
    base2.hero_shot_color_miss = 0

    total_match = 0
    total_miss = 0
    for shot_num in range(3):
        if len(robot2.artifacts_held) == 0:
            break
        # Force WRONG action[5]=0.99 (slot 2); override should correct it
        action_wrong_sel = np.array([0, 0, 0, 1.0, 0, 0.99], dtype=np.float32)
        obs2, r2, term2, trunc2, info2 = env2.step(action_wrong_sel)
        total_match = int(base2.hero_shot_color_match)
        total_miss = int(base2.hero_shot_color_miss)
        scored = int(base2.hero_shot_scored)
        print(f"  shot {shot_num+1}: scored={scored}, color_match={total_match}, color_miss={total_miss}, held_remaining={len(robot2.artifacts_held)}")

    print(f"Final: hero_shot_color_match={total_match}, hero_shot_color_miss={total_miss}")
    if total_match == 3 and total_miss == 0:
        print("PASS: ball-sel override fires all 3 shots in correct motif color order")
    elif total_miss == 0 and total_match > 0:
        print(f"PARTIAL PASS: {total_match}/3 shots matched (check if all 3 fired)")
    else:
        print(f"WARNING: {total_miss} color misses — override may not be working correctly")

env2.close()

print("\n" + "=" * 70)
print("DIAGNOSTIC CHECK COMPLETE")
print("=" * 70)
env.close()
