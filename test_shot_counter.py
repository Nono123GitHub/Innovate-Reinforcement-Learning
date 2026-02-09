"""
Test shot attempt counter specifically.

The agent is showing 1,500 shot attempts in 380 steps.
That's 3.9 attempts per step, which should be impossible!

Let's verify the counter is working correctly.
"""
import numpy as np
from src.engines.robotzoo_3_7 import make_decode_env
from src.reward_shaping import DEFAULT_REWARD_WEIGHTS
from src.decode_types import AILevel

print("=" * 70)
print("SHOT COUNTER DIAGNOSTIC")
print("=" * 70)

env = make_decode_env(
    render_mode=None,
    reward_weights=DEFAULT_REWARD_WEIGHTS,
    npc_policy_fn=None,
    hero_level=AILevel.SMART,
    opp_level=AILevel.SMART,
    controlled_robot_idx=0,
)

obs, info = env.reset(seed=42)
robot = env.state.robots[0]

# Clear artifacts
robot.artifacts_held.clear()

print(f"\nInitial state:")
print(f"  Artifacts held: {len(robot.artifacts_held)}")
print(f"  Shot attempts: {info.get('hero_shot_attempts', 0)}")

# Take 10 steps, alternating launch and no-launch
print(f"\nTaking 10 steps with alternating launch actions:")
print(f"{'Step':<6} {'Action':<15} {'Attempts':<10} {'Delta':<8} {'Reward':<10}")
print("-" * 70)

prev_attempts = 0
for i in range(10):
    if i % 2 == 0:
        action = np.array([0, 0, 0, 1.0, 0])  # Launch
        action_name = "LAUNCH"
    else:
        action = np.array([0, 0, 0, -1.0, 0])  # No launch
        action_name = "no launch"

    obs, reward, term, trunc, info = env.step(action)
    attempts = info.get('hero_shot_attempts', 0)
    delta = attempts - prev_attempts

    print(f"{i+1:<6} {action_name:<15} {attempts:<10.1f} {delta:<8.1f} {reward:+10.2f}")
    prev_attempts = attempts

print(f"\nTotal attempts after 10 steps: {attempts}")
print(f"Expected: 5 (only odd steps)")

# Now spam launch for 50 steps
print(f"\n\nSpamming launch for 50 steps:")
obs, info = env.reset(seed=42)
robot.artifacts_held.clear()

total_reward = 0
for i in range(50):
    obs, reward, term, trunc, info = env.step(np.array([0, 0, 0, 1.0, 0]))
    total_reward += reward

attempts = info.get('hero_shot_attempts', 0)
print(f"  Total attempts: {attempts}")
print(f"  Expected: ~50")
print(f"  Total reward: {total_reward:+.1f}")
print(f"  Expected: ~-500 (50 × -10)")

if abs(attempts - 50) > 5:
    print("\n⚠️  WARNING: Shot counter is NOT incrementing correctly!")
else:
    print("\n✅ Shot counter working correctly")

# Check if multiple launches per step are possible
print(f"\n\nChecking physics loop (can multiple launches happen per step?):")
obs, info = env.reset(seed=42)

# Get environment time step
dt = env.cfg.physics.DT if hasattr(env.cfg, 'physics') else 0.05
print(f"  Physics DT: {dt}s per step")
print(f"  If DT=0.05, 1 step = 1 physics tick")
print(f"  Multiple launches per step: SHOULD NOT BE POSSIBLE")

env.close()

print("\n" + "=" * 70)
print("SHOT COUNTER DIAGNOSTIC COMPLETE")
print("=" * 70)
