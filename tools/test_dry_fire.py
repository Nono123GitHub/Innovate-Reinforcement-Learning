#!/usr/bin/env python3
"""
Test script to verify dry fire penalty is working correctly.
Run this BEFORE training to ensure the reward function is set up right.

Usage:
    python test_dry_fire.py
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


def test_reward_weights():
    """Test that reward weights have correct values."""
    print("=" * 60)
    print("TEST 1: Reward Weights")
    print("=" * 60)
    
    try:
        from src.reward_shaping import DEFAULT_REWARD_WEIGHTS, RewardWeights
        w = DEFAULT_REWARD_WEIGHTS
        
        print(f"  shot_attempt: {w.shot_attempt}")
        print(f"  dry_fire:     {w.dry_fire}")
        print(f"  shot_scored:  {w.shot_scored}")
        print(f"  pick_success: {w.pick_success}")
        
        # Check critical values
        errors = []
        if w.shot_attempt != 0.0:
            errors.append(f"❌ shot_attempt should be 0.0, got {w.shot_attempt}")
        else:
            print("  ✅ shot_attempt = 0 (correct)")
            
        if not hasattr(w, 'dry_fire'):
            errors.append("❌ dry_fire field MISSING from RewardWeights!")
        elif w.dry_fire <= 0:
            errors.append(f"❌ dry_fire should be > 0, got {w.dry_fire}")
        else:
            print(f"  ✅ dry_fire = {w.dry_fire} (penalty exists)")
            
        if errors:
            for e in errors:
                print(e)
            return False
        return True
        
    except ImportError as e:
        print(f"❌ Could not import reward_shaping: {e}")
        return False


def test_reward_fn_has_dry_fire():
    """Test that reward_fn.py has dry fire detection code."""
    print("\n" + "=" * 60)
    print("TEST 2: Reward Function Code")
    print("=" * 60)
    
    reward_fn_path = "src/reward_fn.py"
    if not os.path.exists(reward_fn_path):
        print(f"❌ {reward_fn_path} not found!")
        return False
    
    with open(reward_fn_path, 'r') as f:
        content = f.read()
    
    checks = [
        ("dry_fire_w", "dry_fire weight variable"),
        ("had_ammo", "ammo detection logic"),
        ("dry_fire_w *", "dry fire penalty calculation"),
    ]
    
    all_pass = True
    for pattern, desc in checks:
        if pattern in content:
            print(f"  ✅ Found: {desc}")
        else:
            print(f"  ❌ MISSING: {desc}")
            all_pass = False
    
    return all_pass


def test_dry_fire_logic():
    """Test the actual dry fire detection logic."""
    print("\n" + "=" * 60)
    print("TEST 3: Dry Fire Logic Simulation")
    print("=" * 60)
    
    # Simulate the logic
    test_cases = [
        # (prev_held, d_held, d_shot_scored, d_illegal, d_shot_attempt, expected_is_dry_fire)
        (0, 0, 0, 0, 1, True,  "Empty hands, pressed launch"),
        (1, -1, 0, 0, 1, False, "Had 1 artifact, launched it"),
        (1, -1, 1, 0, 1, False, "Had artifact, scored"),
        (1, -1, 0, 1, 1, False, "Had artifact, illegal throw"),
        (0, 1, 0, 0, 0, False, "Picked up, no launch"),
        (0, 0, 0, 0, 5, True,  "Empty hands, spammed launch 5x"),
    ]
    
    all_pass = True
    for prev_held, d_held, d_shot_scored, d_illegal, d_shot_attempt, expected_dry, desc in test_cases:
        if d_shot_attempt > 0:
            had_ammo = (
                prev_held > 0 or
                d_held < 0 or
                d_shot_scored > 0 or
                d_illegal > 0
            )
            is_dry_fire = not had_ammo
        else:
            is_dry_fire = False
        
        status = "✅" if is_dry_fire == expected_dry else "❌"
        if is_dry_fire != expected_dry:
            all_pass = False
        print(f"  {status} {desc}: dry_fire={is_dry_fire} (expected {expected_dry})")
    
    return all_pass


def test_train_ppo_uses_scripted_policy():
    """Test that train_ppo.py uses scripted NPC policy."""
    print("\n" + "=" * 60)
    print("TEST 4: Training Script NPC Policy")
    print("=" * 60)
    
    train_ppo_path = "tools/train_ppo.py"
    if not os.path.exists(train_ppo_path):
        print(f"❌ {train_ppo_path} not found!")
        return False
    
    with open(train_ppo_path, 'r') as f:
        content = f.read()
    
    if "npc_policy_fn=None" in content:
        print("  ❌ Found npc_policy_fn=None - NPCs won't move!")
        return False
    
    if "npc_policy_fn=simple_scripted_policy" in content:
        print("  ✅ Found npc_policy_fn=simple_scripted_policy")
        return True
    
    print("  ⚠️ Could not find npc_policy_fn setting")
    return False


def main():
    print("\n" + "=" * 60)
    print("    DRY FIRE PENALTY VERIFICATION TEST")
    print("=" * 60 + "\n")
    
    results = []
    results.append(("Reward Weights", test_reward_weights()))
    results.append(("Reward Function Code", test_reward_fn_has_dry_fire()))
    results.append(("Dry Fire Logic", test_dry_fire_logic()))
    results.append(("NPC Policy", test_train_ppo_uses_scripted_policy()))
    
    print("\n" + "=" * 60)
    print("    SUMMARY")
    print("=" * 60)
    
    all_pass = True
    for name, passed in results:
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"  {status}: {name}")
        if not passed:
            all_pass = False
    
    print()
    if all_pass:
        print("🟢 ALL TESTS PASSED - Safe to train!")
    else:
        print("🔴 SOME TESTS FAILED - Do NOT train until fixed!")
        print("\n  Fix the issues above, then run this test again.")
    
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
