"""
Systematic diagnostic check for fundamental bugs.

Run this BEFORE training to verify:
1. VecNormalize isn't washing out reward signal
2. Illegal throw detection works correctly
3. Dry fire detection triggers properly
4. Action space processes launches correctly
5. Observations contain correct data
6. Rewards are being applied
"""
from pathlib import Path
import sys

import numpy as np

# Ensure Dojo root is importable when running as: python tools/diagnostic_check.py
DOJO_ROOT = Path(__file__).resolve().parent.parent
if str(DOJO_ROOT) not in sys.path:
    sys.path.insert(0, str(DOJO_ROOT))

from src.engines.robotzoo_3_7 import make_decode_env
from src.reward_shaping import DEFAULT_REWARD_WEIGHTS
from src.decode_types import AILevel

print("=" * 70)
print("DIAGNOSTIC CHECK: Looking for fundamental bugs")
print("=" * 70)

# Create environment
env = make_decode_env(
    render_mode=None,
    cfg=None,
    reward_weights=DEFAULT_REWARD_WEIGHTS,
    npc_policy_fn=None,  # No NPCs for testing
    hero_level=AILevel.SMART,
    opp_level=AILevel.SMART,
    controlled_robot_idx=0,
)

obs, info = env.reset(seed=42)

print("\n1. OBSERVATION SPACE CHECK")
print("-" * 70)
print(f"Observation shape: {obs.shape}")
print(f"Observation range: [{obs.min():.2f}, {obs.max():.2f}]")
print(f"Artifacts held (obs[3]): {obs[3]}")
print(f"Robot position: ({obs[0]:.1f}, {obs[1]:.1f})")
print(f"Nearest artifact: ({obs[4]:.1f}, {obs[5]:.1f})")
print(f"Goal position: ({obs[6]:.1f}, {obs[7]:.1f})")

print("\n2. ACTION SPACE CHECK")
print("-" * 70)

# Test different launch actions
test_actions = [
    ("No launch", np.array([0, 0, 0, -1.0, 0])),
    ("Launch (just below)", np.array([0, 0, 0, 0.49, 0])),
    ("Launch (just above)", np.array([0, 0, 0, 0.51, 0])),
    ("Launch (max)", np.array([0, 0, 0, 1.0, 0])),
]

for name, action in test_actions:
    obs, reward, term, trunc, info = env.step(action)
    shot_attempts = info.get('hero_shot_attempts', 0)
    print(f"{name:20s} action[3]={action[3]:+.2f} -> shots={shot_attempts}")

env.reset(seed=42)

print("\n3. DRY FIRE DETECTION CHECK")
print("-" * 70)

# Test: Launch with no artifacts
env.reset(seed=42)
robot = env.state.robots[0]

# ENSURE robot has NO artifacts
robot.artifacts_held.clear()
print(f"Initial artifacts held: {len(robot.artifacts_held)}")

# Take one step to initialize reward tracking
obs, reward, term, trunc, info = env.step(np.array([0, 0, 0, -1.0, 0]))  # No launch
print(f"Warm-up step reward: {reward:+.2f}")

# Launch 5 times with no artifacts
print("\nLaunching 5 times with NO artifacts...")
total_reward = 0
for i in range(5):
    held_before = len(robot.artifacts_held)
    obs, reward, term, trunc, info = env.step(np.array([0, 0, 0, 1.0, 0]))
    held_after = len(robot.artifacts_held)
    total_reward += reward
    attempts = info.get('hero_shot_attempts', 0)
    illegal = info.get('hero_illegal_throws', 0)
    print(f"  Step {i+1}: reward={reward:+7.2f}, total={total_reward:+7.2f}, "
          f"attempts={attempts}, illegal={illegal}, held={held_before}->{held_after}")

expected_penalty = -10.0 * 5  # 5 dry fires at -10 each
print(f"\nExpected total penalty: {expected_penalty:.1f}")
print(f"Actual total reward:    {total_reward:.1f}")
if abs(total_reward - expected_penalty) > 1.0:
    print("WARNING: Dry fire penalty NOT being applied correctly!")
else:
    print("PASS: Dry fire detection working")

print("\n4. ILLEGAL THROW DETECTION CHECK")
print("-" * 70)

# Reset and give agent artifacts
env.reset(seed=42)
robot = env.state.robots[0]

# Manually add artifacts to robot (simulate pickup)
from src.decode_types import Artifact, ArtifactColor
artifact = Artifact(x=72, y=72, color=ArtifactColor.PURPLE)
robot.artifacts_held.append(artifact)
print(f"Artifacts held: {len(robot.artifacts_held)}")

# Move robot to ILLEGAL position (far from goal)
robot.x = 10.0  # Far from launch zones
robot.y = 10.0
print(f"Robot position: ({robot.x:.1f}, {robot.y:.1f})")

# Check if position is illegal
is_legal = env._launch_is_legal(robot)
print(f"Launch is legal: {is_legal}")

# Launch from illegal position
print("\nLaunching from ILLEGAL position with artifacts...")
obs, reward, term, trunc, info = env.step(np.array([0, 0, 0, 1.0, 0]))
illegal = info.get('hero_illegal_throws', 0)
attempts = info.get('hero_shot_attempts', 0)

print(f"  Reward: {reward:+7.2f}")
print(f"  Illegal throws: {illegal}")
print(f"  Shot attempts: {attempts}")

if illegal > 0:
    print("PASS: Illegal throw detection working")
else:
    print("WARNING: Illegal throw NOT detected!")

print("\n5. REWARD NORMALIZATION CHECK")
print("-" * 70)

from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

# Create vectorized environment with VecNormalize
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

obs = vec_env.reset()

# Collect rewards with and without normalization
print("Testing reward normalization effects...")

# Test 1: Large positive reward (scoring)
rewards_raw = []
rewards_normalized = []

for _ in range(10):
    # Random action
    action = np.array([[0, 0, 0, 1.0, 0]])
    obs, reward, done, info = vec_env.step(action)

    # Get raw reward from info
    raw_reward = info[0].get('reward', 0)  # Store raw reward in info if available
    normalized_reward = reward[0]

    rewards_raw.append(raw_reward if raw_reward != 0 else 0)
    rewards_normalized.append(normalized_reward)

print(f"\nRaw rewards: {rewards_raw}")
print(f"Normalized:  {[f'{r:.3f}' for r in rewards_normalized]}")

if max(rewards_normalized) < 0.1:
    print("WARNING: VecNormalize may be washing out reward signal!")
    print("   All normalized rewards are very small")
else:
    print("PASS: VecNormalize seems OK")

vec_env.close()

print("\n6. REWARD FUNCTION LOGIC CHECK")
print("-" * 70)

# Check dry fire detection logic
env.reset(seed=42)
robot = env.state.robots[0]

print("Testing dry fire detection logic...")

# Manually trigger counters
env.hero_shot_attempts = 5
env._prev_hero_shot_attempts = 0  # 5 new attempts

env._prev_artifacts_held = 0  # Had no artifacts
robot.artifacts_held = []  # Still have no artifacts

# Compute reward
reward = env._calculate_reward()
print(f"Reward with 5 dry fires (no artifacts): {reward:.2f}")
print(f"Expected: {-10.0 * 5:.2f}")

if abs(reward - (-50.0)) > 5.0:
    print("WARNING: Reward function logic may be broken!")
else:
    print("PASS: Reward function logic working")

print("\n" + "=" * 70)
print("DIAGNOSTIC CHECK COMPLETE")
print("=" * 70)

env.close()
