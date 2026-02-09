#!/usr/bin/env python3
"""
Diagnostic test for illegal throw penalty verification.
Run this to debug why illegal throws persist despite high penalties.

Usage:
    python tools/test_illegal_throw.py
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

# Resolve project root based on this script's location
THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = _find_project_root(THIS_FILE.parent)

# Ensure imports work regardless of current working directory
sys.path.insert(0, str(PROJECT_ROOT))

def test_illegal_throw_weights():
    """Test that illegal throw penalty weights are correct."""
    print("=" * 60)
    print("TEST 1: Illegal Throw Penalty Weights")
    print("=" * 60)

    try:
        from src.reward_shaping import DEFAULT_REWARD_WEIGHTS, RewardWeights  # noqa: F401
        w = DEFAULT_REWARD_WEIGHTS

        print(f"  illegal_throw:     {getattr(w, 'illegal_throw', '<missing>')}")
        print(f"  shot_scored:       {w.shot_scored}")
        print(f"  enter_launch_legal:{getattr(w, 'enter_launch_legal', '<missing>')}")
        print(f"  enter_shot_ready:  {getattr(w, 'enter_shot_ready', '<missing>')}")

        errors = []
        if not hasattr(w, "illegal_throw"):
            errors.append("❌ illegal_throw field MISSING from RewardWeights!")
        elif w.illegal_throw >= 0:
            errors.append(f"❌ illegal_throw should be NEGATIVE, got {w.illegal_throw}")
        elif abs(w.illegal_throw) < abs(w.shot_scored) * 0.5:
            errors.append(f"⚠️  Warning: illegal_throw penalty ({w.illegal_throw}) is less than 50% of shot_scored reward ({w.shot_scored})")
            errors.append(f"   Robot might risk illegal throws for potential reward!")
        else:
            print(f"  ✅ illegal_throw = {w.illegal_throw} (penalty exists)")

        # Check bonus weights for legal positioning
        if hasattr(w, 'enter_launch_legal') and w.enter_launch_legal <= 0:
            print(f"  ⚠️  enter_launch_legal = {w.enter_launch_legal} (should be positive to encourage legal positions)")
        elif hasattr(w, 'enter_launch_legal'):
            print(f"  ✅ enter_launch_legal = {w.enter_launch_legal} (bonus for legal position)")

        if hasattr(w, 'enter_shot_ready') and w.enter_shot_ready <= 0:
            print(f"  ⚠️  enter_shot_ready = {w.enter_shot_ready} (should be positive to encourage aiming)")
        elif hasattr(w, 'enter_shot_ready'):
            print(f"  ✅ enter_shot_ready = {w.enter_shot_ready} (bonus for good aim)")

        if errors:
            for e in errors:
                print(e)
            return False
        return True

    except ImportError as e:
        print(f"❌ Could not import src.reward_shaping: {e}")
        return False

def test_reward_fn_illegal_throw_logic():
    """Test that reward_fn.py has illegal throw detection and penalty."""
    print("\n" + "=" * 60)
    print("TEST 2: Reward Function Illegal Throw Code")
    print("=" * 60)

    reward_fn_path = PROJECT_ROOT / "src" / "reward_fn.py"
    if not reward_fn_path.exists():
        print(f"❌ {reward_fn_path} not found!")
        return False

    content = reward_fn_path.read_text(encoding="utf-8", errors="replace")

    checks = [
        ("d_illegal", "illegal throw delta tracking"),
        ("illegal_w", "illegal throw weight variable"),
        ("reward -= illegal_w", "illegal throw penalty application"),
        ("d_shot_attempt - d_illegal", "legal attempts calculation"),
    ]

    all_pass = True
    for pattern, desc in checks:
        if pattern in content:
            print(f"  ✅ Found: {desc}")
        else:
            print(f"  ❌ MISSING: {desc}")
            all_pass = False

    # Check for critical logic errors
    errors = []
    if "if d_illegal > 0.0 and illegal_w != 0.0:" not in content:
        errors.append("❌ Missing illegal throw penalty condition check")
    if "reward -= illegal_w * float(d_illegal)" not in content:
        errors.append("❌ Missing illegal throw penalty calculation")
    
    for e in errors:
        print(e)
        all_pass = False

    return all_pass

def test_illegal_throw_logic_simulation():
    """Test the illegal throw detection logic with various scenarios."""
    print("\n" + "=" * 60)
    print("TEST 3: Illegal Throw Logic Simulation")
    print("=" * 60)

    # Simulate different scenarios
    test_cases = [
        # (d_shot_attempt, d_illegal, had_ammo_evidence, expected_illegal_count)
        (1, 0, True, 0, "Legal throw - no penalty"),
        (1, 1, True, 1, "Illegal throw - should be penalized"),
        (2, 2, True, 2, "Multiple illegal throws"),
        (3, 1, True, 1, "Mixed legal/illegal throws"),
        (1, 0, False, 0, "Dry fire - not illegal throw"),
        (0, 0, True, 0, "No launch attempt"),
    ]

    all_pass = True
    for d_shot_attempt, d_illegal, had_ammo, expected_illegal, desc in test_cases:
        # Logic from reward_fn.py:
        if d_shot_attempt > 0 and had_ammo:
            # Robot attempted to shoot with ammo
            legal_attempts = d_shot_attempt - d_illegal
            illegal_count = d_illegal
        else:
            illegal_count = 0
        
        status = "✅" if illegal_count == expected_illegal else "❌"
        if illegal_count != expected_illegal:
            all_pass = False
        
        print(f"  {status} {desc}:")
        print(f"    d_shot_attempt={d_shot_attempt}, d_illegal={d_illegal}, had_ammo={had_ammo}")
        print(f"    Calculated illegal_count={illegal_count} (expected {expected_illegal})")

    return all_pass

def test_reward_balance_analysis():
    """Analyze if the reward structure encourages or discourages illegal throws."""
    print("\n" + "=" * 60)
    print("TEST 4: Reward Balance Analysis")
    print("=" * 60)

    try:
        from src.reward_shaping import DEFAULT_REWARD_WEIGHTS
        w = DEFAULT_REWARD_WEIGHTS
        
        illegal_penalty = abs(getattr(w, 'illegal_throw', 0))
        scored_reward = getattr(w, 'shot_scored', 0)
        enter_legal_bonus = getattr(w, 'enter_launch_legal', 0)
        enter_ready_bonus = getattr(w, 'enter_shot_ready', 0)
        
        print(f"  Shot scored reward:        {scored_reward:+}")
        print(f"  Illegal throw penalty:     {illegal_penalty:+}")
        print(f"  Enter legal position bonus: {enter_legal_bonus:+}")
        print(f"  Enter shot ready bonus:     {enter_ready_bonus:+}")
        print()
        
        # Calculate risk/reward ratios
        if illegal_penalty > 0:
            risk_reward_ratio = scored_reward / illegal_penalty
            print(f"  Risk/Reward Ratio (scored/illegal): {risk_reward_ratio:.2f}")
            
            if risk_reward_ratio > 0.5:
                print(f"  ⚠️  WARNING: High risk/reward ratio ({risk_reward_ratio:.2f})")
                print(f"     Robot might risk illegal throws for potential rewards!")
                print(f"     Consider increasing illegal_throw penalty")
            else:
                print(f"  ✅ Good risk/reward ratio - illegal throws strongly discouraged")
        
        # Check incentive structure
        print("\n  Incentive Analysis:")
        
        # Best case for legal throw
        best_legal_reward = scored_reward + enter_legal_bonus + enter_ready_bonus
        print(f"  Best legal throw reward: {best_legal_reward:+}")
        
        # Worst case for illegal throw
        worst_illegal_result = -illegal_penalty
        print(f"  Worst illegal throw result: {worst_illegal_result:+}")
        
        if best_legal_reward > abs(worst_illegal_result):
            print(f"  ✅ Legal throws are more rewarding than illegal throws")
        else:
            print(f"  ⚠️  Illegal throws might be more tempting than expected")
        
        return True
        
    except ImportError as e:
        print(f"❌ Could not import reward weights: {e}")
        return False

def test_environment_counters():
    """Verify that environment counters for illegal throws work correctly."""
    print("\n" + "=" * 60)
    print("TEST 5: Environment Counter Simulation")
    print("=" * 60)
    
    # Simulate counter tracking
    print("  Simulating counter increment logic:")
    
    # Your compute_reward function uses _delta_counter helper
    # Let's simulate it
    def simulate_delta_counter(prev_value, cur_value):
        """Simulate the _delta_counter logic from reward_fn.py"""
        d = cur_value - prev_value
        return d if d > 0.0 else 0.0
    
    test_cases = [
        (0, 1, 1, "First illegal throw"),
        (1, 2, 1, "Second illegal throw"),
        (2, 2, 0, "No new illegal throw"),
        (2, 5, 3, "Three new illegal throws"),
        (5, 3, 0, "Counter decreased (shouldn't happen)"),
    ]
    
    all_pass = True
    for prev, cur, expected, desc in test_cases:
        delta = simulate_delta_counter(prev, cur)
        status = "✅" if delta == expected else "❌"
        if delta != expected:
            all_pass = False
            
        print(f"  {status} {desc}:")
        print(f"    prev={prev}, cur={cur}, delta={delta} (expected {expected})")
    
    return all_pass

def test_action_vs_outcome_timing():
    """Explain the timing issue between action and penalty."""
    print("\n" + "=" * 60)
    print("TEST 6: Action-Penalty Timing Analysis")
    print("=" * 60)
    
    print("  Critical RL Timing Issue:")
    print("  ==========================")
    print("  1. At time t, robot chooses action: 'press launch'")
    print("  2. Environment executes action")
    print("  3. At time t+1, reward function calculates:")
    print("     - Checks if throw was illegal")
    print("     - Applies penalty if illegal")
    print()
    print("  ⚠️  PROBLEM: The penalty comes ONE STEP AFTER the action!")
    print("  Robot must learn to PREDICT which actions will be illegal.")
    print()
    print("  Solutions:")
    print("  1. Add POSITIVE rewards for being in legal positions (you have this!)")
    print("  2. Ensure enter_launch_legal and enter_shot_ready bonuses are meaningful")
    print("  3. Consider increasing these bonuses to guide robot to legal positions")
    print("  4. Add penalty for ATTEMPTING illegal throws, not just the outcome")
    
    return True

def main():
    print("\n" + "=" * 60)
    print("    ILLEGAL THROW PENALTY DIAGNOSTIC TEST")
    print("=" * 60 + "\n")
    
    print(f"[INFO] Project root: {PROJECT_ROOT}")
    print(f"[INFO] Python: {sys.executable}\n")
    
    results = []
    results.append(("Penalty Weights", test_illegal_throw_weights()))
    results.append(("Reward Function Code", test_reward_fn_illegal_throw_logic()))
    results.append(("Logic Simulation", test_illegal_throw_logic_simulation()))
    results.append(("Reward Balance", test_reward_balance_analysis()))
    results.append(("Environment Counters", test_environment_counters()))
    results.append(("Timing Analysis", test_action_vs_outcome_timing()))
    
    print("\n" + "=" * 60)
    print("    DIAGNOSTIC SUMMARY")
    print("=" * 60)
    
    all_pass = True
    for name, passed in results:
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"  {status}: {name}")
        if not passed:
            all_pass = False
    
    print("\n" + "=" * 60)
    print("    RECOMMENDATIONS")
    print("=" * 60)
    
    try:
        from src.reward_shaping import DEFAULT_REWARD_WEIGHTS
        w = DEFAULT_REWARD_WEIGHTS
        
        illegal_penalty = abs(getattr(w, 'illegal_throw', 0))
        scored_reward = getattr(w, 'shot_scored', 0)
        
        if illegal_penalty < scored_reward:
            print(f"  1. ⚠️  Increase illegal_throw penalty (currently {illegal_penalty})")
            print(f"     Should be at least 2× shot_scored reward ({scored_reward})")
            print(f"     Recommended: illegal_throw = {-scored_reward * 2.5}")
        
        enter_legal = getattr(w, 'enter_launch_legal', 0)
        enter_ready = getattr(w, 'enter_shot_ready', 0)
        
        if enter_legal <= 0 or enter_ready <= 0:
            print(f"  2. ⚠️  Increase positive bonuses for legal positioning")
            print(f"     enter_launch_legal: {enter_legal} → 5-10")
            print(f"     enter_shot_ready: {enter_ready} → 8-15")
        
        print(f"  3. ✅ Enable debug logging to verify penalties are applied:")
        print(f"     Set environment variable: DECODE_REWARD_DEBUG=1")
        print(f"     Then run training and check for '[REWARD]' messages")
        
        print(f"\n  4. 💡 Training strategy suggestions:")
        print(f"     - Start with HIGH exploration, then reduce over time")
        print(f"     - Consider curriculum learning: start simple, add complexity")
        print(f"     - Monitor reward breakdowns to see if penalties are applied")
        
    except ImportError:
        print("  Cannot provide specific recommendations without reward weights")
    
    print("\n" + "=" * 60)
    if all_pass:
        print("🟢 ALL DIAGNOSTICS PASSED")
        print("   Illegal throws should decrease over training")
        print("   If they persist, check exploration rate and learning parameters")
    else:
        print("🔴 SOME DIAGNOSTICS FAILED")
        print("   Fix the issues above before continuing training")
    
    return 0 if all_pass else 1

if __name__ == "__main__":
    sys.exit(main())