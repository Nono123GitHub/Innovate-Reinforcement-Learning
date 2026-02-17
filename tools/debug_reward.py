#!/usr/bin/env python3
"""
Debug script to verify dry fire penalty is actually being applied.
Run this to see exactly what rewards the agent gets.
"""
import sys
import os
from pathlib import Path

def _find_project_root(start: Path) -> Path:
    """
    Walk upward from 'start' until we find a directory that looks like the project root:
    - contains 'src' directory
    - contains 'tools' directory
    """
    cur = start.resolve()
    for _ in range(20):
        if (cur / "src").is_dir() and (cur / "tools").is_dir():
            return cur
        if cur.parent == cur:
            break
        cur = cur.parent
    raise RuntimeError(
        f"Could not find project root above: {start}\n"
        "Expected a folder containing both 'src/' and 'tools/'"
    )

# Resolve project root based on this script's location (not cwd)
THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = _find_project_root(THIS_FILE.parent)

# Ensure imports work regardless of current working directory
sys.path.insert(0, str(PROJECT_ROOT))

# Enable debug mode
os.environ["DECODE_REWARD_DEBUG"] = "1"

def test_reward_in_env():
    """Run a few steps and print reward breakdown."""
    print("=" * 60)
    print("DEBUGGING REWARD FUNCTION IN REAL ENVIRONMENT")
    print("=" * 60)
    
    from src.decode_types import AILevel
    from src.engines.robotzoo_3_7 import make_decode_env
    from src.reward_shaping import DEFAULT_REWARD_WEIGHTS
    from src.reward_fn import compute_reward
    
    print(f"\nReward weights:")
    print(f"  shot_attempt: {DEFAULT_REWARD_WEIGHTS.shot_attempt}")
    print(f"  dry_fire:     {DEFAULT_REWARD_WEIGHTS.dry_fire}")
    print(f"  illegal_throw: {DEFAULT_REWARD_WEIGHTS.illegal_throw}")
    
    # Create environment
    env = make_decode_env(
        render_mode=None,
        cfg=None,
        reward_weights=DEFAULT_REWARD_WEIGHTS,
        npc_policy_fn=None,  # No NPCs for simple test
        hero_level=AILevel.BASIC,
        opp_level=AILevel.BASIC,
        controlled_robot_idx=0,
    )
    
    obs, info = env.reset(seed=42)
    
    print(f"\n--- Starting test ---")
    print(f"Initial hero_shot_attempts: {getattr(env, 'hero_shot_attempts', 0)}")
    
    robot = env.state.robots[env.controlled_robot_idx]
    print(f"Initial artifacts_held: {len(robot.artifacts_held)}")
    
    # Test 1: Do nothing for a few steps
    print(f"\n[TEST 1] Doing nothing for 5 steps...")
    for i in range(5):
        action = [0, 0, 0, 0, 0]  # No movement, no actions
        obs, reward, done, trunc, info = env.step(action)
        print(f"  Step {i+1}: reward={reward:.2f}, shot_attempts={getattr(env, 'hero_shot_attempts', 0)}")
    
    # Test 2: Press launch with no ammo (should be dry fire!)
    print(f"\n[TEST 2] Pressing LAUNCH with NO ammo (should trigger dry fire penalty)...")
    robot = env.state.robots[env.controlled_robot_idx]
    print(f"  Artifacts held BEFORE launch: {len(robot.artifacts_held)}")
    
    for i in range(5):
        # action[3] = launch
        action = [0, 0, 0, 1, 0]  # Press launch only
        obs, reward, done, trunc, info = env.step(action)
        
        robot = env.state.robots[env.controlled_robot_idx]
        shot_attempts = getattr(env, 'hero_shot_attempts', 0)
        
        print(f"  Launch {i+1}: reward={reward:.2f}, shot_attempts={shot_attempts}, held={len(robot.artifacts_held)}")
        
        if reward < -10:
            print(f"    ✅ GOT PENALTY! Dry fire detection working!")
        elif reward >= 0:
            print(f"    ❌ NO PENALTY! Something is wrong!")
    
    # Test 3: Check what the reward function sees
    print(f"\n[TEST 3] Manual reward computation check...")
    
    # Simulate a dry fire scenario
    env._prev_hero_shot_attempts = 0
    env.hero_shot_attempts = 5  # Simulating 5 shot attempts
    env._prev_artifacts_held = 0  # No ammo before
    
    robot = env.state.robots[env.controlled_robot_idx]
    # Clear robot's inventory to simulate no ammo
    original_held = list(robot.artifacts_held)
    robot.artifacts_held.clear()
    
    reward = compute_reward(env, DEFAULT_REWARD_WEIGHTS)
    print(f"  Simulated 5 dry fires: reward={reward:.2f}")
    print(f"  Expected: {-5 * DEFAULT_REWARD_WEIGHTS.dry_fire:.2f}")
    
    if reward < -400:
        print(f"  ✅ Dry fire penalty is working correctly!")
    else:
        print(f"  ❌ Dry fire penalty NOT applied! Check reward_fn.py")
    
    # Restore
    robot.artifacts_held.extend(original_held)
    
    env.close()
    print("\n" + "=" * 60)


def check_hero_shot_attempts_tracking():
    """Check if hero_shot_attempts increments on every launch press."""
    print("\n" + "=" * 60)
    print("CHECKING: Does hero_shot_attempts increment on dry fire?")
    print("=" * 60)
    
    from src.decode_types import AILevel
    from src.engines.robotzoo_3_7 import make_decode_env
    from src.reward_shaping import DEFAULT_REWARD_WEIGHTS
    
    env = make_decode_env(
        render_mode=None,
        cfg=None,
        reward_weights=DEFAULT_REWARD_WEIGHTS,
        npc_policy_fn=None,
        hero_level=AILevel.BASIC,
        opp_level=AILevel.BASIC,
        controlled_robot_idx=0,
    )
    
    obs, info = env.reset(seed=42)
    
    robot = env.state.robots[env.controlled_robot_idx]
    print(f"Initial: held={len(robot.artifacts_held)}, shot_attempts={getattr(env, 'hero_shot_attempts', 0)}")
    
    # Press launch 10 times with no ammo
    for i in range(10):
        action = [0, 0, 0, 1, 0]  # Launch only
        obs, reward, done, trunc, info = env.step(action)
    
    robot = env.state.robots[env.controlled_robot_idx]
    final_attempts = getattr(env, 'hero_shot_attempts', 0)
    print(f"After 10 launch presses: held={len(robot.artifacts_held)}, shot_attempts={final_attempts}")
    
    if final_attempts >= 10:
        print("✅ hero_shot_attempts DOES increment on dry fire - penalty should apply")
    elif final_attempts == 0:
        print("❌ hero_shot_attempts does NOT increment on dry fire!")
        print("   This means dry fire detection won't work!")
        print("   The environment doesn't track empty launch presses!")
    else:
        print(f"⚠️ Unexpected: {final_attempts} attempts after 10 presses")
    
    env.close()


if __name__ == "__main__":
    check_hero_shot_attempts_tracking()
    print("\n")
    test_reward_in_env()
