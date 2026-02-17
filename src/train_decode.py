"""
train_decode.py - DEPRECATED

⚠️  WARNING: This file is DEPRECATED. Use tools/train_ppo.py instead!

This file had critical bugs:
1. npc_policy_fn=None - NPCs didn't move during training
2. norm_reward=True - Inconsistent with train_ppo.py

The function below is a thin wrapper that calls train_ppo.train_ppo() 
to ensure consistent behavior.
"""
from __future__ import annotations

import warnings
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from src.reward_shaping import RewardWeights


def train_decode(
    total_timesteps: int = 100_000,
    resume: bool = False,
    reward_weights: Optional["RewardWeights"] = None,
) -> None:
    """
    DEPRECATED: Use tools/train_ppo.py instead.
    
    This function now delegates to train_ppo.train_ppo() to ensure
    consistent training behavior.
    """
    warnings.warn(
        "train_decode() is DEPRECATED. Use 'python tools/train_ppo.py' instead. "
        "This function now delegates to train_ppo.train_ppo().",
        DeprecationWarning,
        stacklevel=2
    )
    
    # Import here to avoid circular imports
    from src.decode_types import AILevel
    
    # Try to import from tools
    try:
        from tools.train_ppo import train_ppo as _train_ppo
    except ImportError:
        # If tools is not in path, try relative import
        try:
            import sys
            import os
            # Add tools to path
            dojo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
            tools_path = os.path.join(dojo_root, "tools")
            if tools_path not in sys.path:
                sys.path.insert(0, tools_path)
            from train_ppo import train_ppo as _train_ppo
        except ImportError:
            raise ImportError(
                "Could not import train_ppo. Please use 'python tools/train_ppo.py' directly."
            )
    
    # Delegate to the unified training function
    _train_ppo(
        timesteps=total_timesteps,
        seed=None,
        resume=resume,
        teammate_level=AILevel.SMART,
        opp_level=AILevel.SMART,
        reward_w=reward_weights,
    )


# For backwards compatibility with direct execution
if __name__ == "__main__":
    import argparse
    
    print("=" * 60)
    print("⚠️  WARNING: train_decode.py is DEPRECATED")
    print("    Please use: python tools/train_ppo.py")
    print("=" * 60)
    
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=100_000)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    
    train_decode(
        total_timesteps=args.timesteps,
        resume=args.resume,
    )
