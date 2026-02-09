"""
Combined determinism + RNG hygiene smoke test for RobotZoo / DECODE env.

What it checks:
1) Determinism: same env seed + same fixed action sequence -> same end-state signature hash.
2) RNG hygiene: changing GLOBAL RNG state (random / np.random) should NOT change results if the env/modules
   correctly use env-owned RNGs (env.reset(seed=...) + env.np_random / env._py_rng), not global RNGs.
3) Optional static scan: warns about likely global RNG usage patterns in ACTIVE src/*.py (excludes backups).

Usage (from Dojo/ folder):
  python determinism_rng_smoke_v2.py --seed 123 --steps 30
  python determinism_rng_smoke_v2.py --seed 123 --steps 30 --no-baseline
  python determinism_rng_smoke_v2.py --seed 123 --steps 30 --baseline <sha256>

Exit codes:
  0 = pass (baseline match if enabled)
  2 = determinism failure (same env seed same global RNG seeds produced different hash)
  3 = RNG hygiene failure (same env seed but different GLOBAL RNG seeds produced different hash)
  4 = baseline mismatch
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from src.engines.robotzoo_3_7 import AILevel, make_decode_env


DEFAULT_BASELINE_SHA256 = "bc5b87f8d5a955c6d19f05b3a8a33d2ce780b65e5edb47a817fbc306766b42db"

# Directories to exclude from STATIC SCAN only (not from runtime tests).
# We exclude backups/archives so the scan focuses on active code paths.
STATIC_SCAN_EXCLUDE_DIR_NAMES = {
    "backup engines",
    "backups",
    "_backup",
    "_backups",
    "archive",
    "_archive",
    ".git",
    "__pycache__",
}


# ----------------------------
# Signature + hashing
# ----------------------------

def _json_hash(obj: Any) -> str:
    b = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(b).hexdigest()


def _period_name(p: Any) -> str:
    return getattr(p, "name", str(p))


def snapshot_env_signature(env) -> Dict[str, Any]:
    """Extract a stable-ish signature of the current env state (keep small & deterministic)."""
    s = env.state
    if s is None:
        return {"state": None}

    sig: Dict[str, Any] = {
        "period": _period_name(getattr(s, "period", None)),
        "time_elapsed": round(float(getattr(s, "time_elapsed", 0.0)), 6),
        "red_score": int(getattr(s, "red_score", 0)),
        "blue_score": int(getattr(s, "blue_score", 0)),
        "final_scores_locked": bool(getattr(s, "final_scores_locked", False)),
        "auto_diag_locked": bool(getattr(s, "auto_diag_locked", False)),
        "motif": str(getattr(s, "motif", "")),
    }

    robots_out: List[Dict[str, Any]] = []
    robots = getattr(s, "robots", []) or []
    for r in robots:
        robots_out.append(
            {
                "x": round(float(getattr(r, "x", 0.0)), 4),
                "y": round(float(getattr(r, "y", 0.0)), 4),
                "angle": round(float(getattr(r, "angle", 0.0)), 4),
                "artifacts_held": int(len(getattr(r, "artifacts_held", []) or [])),
                "leave_earned": bool(getattr(r, "leave_earned", False)),
                "started_on_launch_line": bool(getattr(r, "started_on_launch_line", False)),
            }
        )
    sig["robots"] = robots_out

    # Artifacts signature (small + order-independent)
    artifacts = getattr(s, "artifacts", []) or []
    if artifacts:
        held = 0
        in_play = 0
        pos_bucket: List[Tuple[float, float]] = []
        for a in artifacts:
            holder = getattr(a, "held_by", None)
            if holder is not None:
                held += 1
            else:
                in_play += 1
                pos_bucket.append(
                    (round(float(getattr(a, "x", 0.0)), 2), round(float(getattr(a, "y", 0.0)), 2))
                )
        pos_bucket.sort()
        sig["artifacts_summary"] = {
            "held": held,
            "in_play": in_play,
            "pos_sample": pos_bucket[:10],
        }

    return sig


# ----------------------------
# Runner
# ----------------------------

def run_episode(
    *,
    env_seed: int,
    global_py_seed: int,
    global_np_seed: int,
    steps: int,
    hero_level: AILevel,
    opp_level: AILevel,
    action_seed: int,
) -> Tuple[Dict[str, Any], str]:
    """
    Run one episode segment and return (signature, sha256).

    IMPORTANT: We deliberately seed global RNGs before creating/resetting env.
    If any module uses global RNG, changing these should change the signature.
    """
    random.seed(global_py_seed)
    np.random.seed(global_np_seed)

    env = make_decode_env(
        render_mode=None,
        hero_level=hero_level,
        opp_level=opp_level,
        controlled_robot_idx=0,
    )

    try:
        env.reset(seed=env_seed)

        # Deterministic action sequence generated from a *local* RNG (not global).
        rng = np.random.default_rng(action_seed)
        action_shape = env.action_space.shape
        action_low = getattr(env.action_space, "low", None)
        action_high = getattr(env.action_space, "high", None)

        terminated = truncated = False
        for _ in range(int(steps)):
            if action_low is not None and action_high is not None:
                action = rng.uniform(action_low, action_high, size=action_shape).astype(np.float32)
            else:
                action = rng.normal(size=action_shape).astype(np.float32)

            _, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break

        sig = snapshot_env_signature(env)
        h = _json_hash(sig)
        return sig, h
    finally:
        try:
            env.close()
        except Exception:
            pass


# ----------------------------
# Static scan (optional warning)
# ----------------------------

_SCAN_PATTERNS = [
    (re.compile(r"\brandom\.(random|randint|choice|choices|shuffle|uniform|gauss|randrange)\b"), "python random.*"),
    (re.compile(r"\bnp\.random\.(rand|randn|randint|choice|shuffle|uniform|normal|seed)\b"), "numpy np.random.*"),
]


def _is_excluded_from_scan(path: Path) -> bool:
    parts_lower = [p.lower() for p in path.parts]
    return any(excl in parts_lower for excl in STATIC_SCAN_EXCLUDE_DIR_NAMES)


def scan_for_global_rng(src_root: Path) -> List[Tuple[str, int, str, str]]:
    """Return list of (file, line_no, kind, line) matches (excludes backups)."""
    hits: List[Tuple[str, int, str, str]] = []
    if not src_root.exists():
        return hits

    for p in src_root.rglob("*.py"):
        if _is_excluded_from_scan(p):
            continue
        try:
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        except Exception:
            continue
        for i, line in enumerate(lines, start=1):
            for rx, kind in _SCAN_PATTERNS:
                if rx.search(line):
                    hits.append((str(p), i, kind, line.strip()))
    return hits


# ----------------------------
# Main
# ----------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=123, help="Env reset seed")
    ap.add_argument("--steps", type=int, default=30, help="Number of env.step calls")
    ap.add_argument("--baseline", type=str, default=DEFAULT_BASELINE_SHA256, help="SHA256 baseline (default is pinned)")
    ap.add_argument("--no-baseline", action="store_true", help="Disable baseline check")
    ap.add_argument("--hero", type=str, default="SMART", help="Hero level: RANDOM/EASY/SMART/EXPERT")
    ap.add_argument("--opp", type=str, default="SMART", help="Opponent level: RANDOM/EASY/SMART/EXPERT")
    ap.add_argument("--no-scan", action="store_true", help="Disable static scan for global RNG patterns")
    args = ap.parse_args()

    hero_level = AILevel[args.hero.upper()]
    opp_level = AILevel[args.opp.upper()]

    env_seed = int(args.seed)
    steps = int(args.steps)

    # Test A: baseline determinism (same env seed, same global RNG seeds)
    sig_a1, h_a1 = run_episode(
        env_seed=env_seed,
        global_py_seed=111,
        global_np_seed=111,
        steps=steps,
        hero_level=hero_level,
        opp_level=opp_level,
        action_seed=999,
    )
    sig_a2, h_a2 = run_episode(
        env_seed=env_seed,
        global_py_seed=111,
        global_np_seed=111,
        steps=steps,
        hero_level=hero_level,
        opp_level=opp_level,
        action_seed=999,
    )

    print("TEST A: same env seed + same GLOBAL RNG seeds")
    print("  hash #1:", h_a1)
    print("  hash #2:", h_a2)
    if h_a1 != h_a2:
        print("FAIL ❌ Determinism: hashes differ under identical conditions.")
        print("Signature #1:", json.dumps(sig_a1, sort_keys=True))
        print("Signature #2:", json.dumps(sig_a2, sort_keys=True))
        return 2
    print("PASS ✅")

    # Test B: RNG hygiene (same env seed, DIFFERENT global RNG seeds)
    sig_b, h_b = run_episode(
        env_seed=env_seed,
        global_py_seed=222,
        global_np_seed=222,
        steps=steps,
        hero_level=hero_level,
        opp_level=opp_level,
        action_seed=999,
    )

    print("TEST B: same env seed + DIFFERENT GLOBAL RNG seeds")
    print("  hash A:", h_a1)
    print("  hash B:", h_b)
    if h_a1 != h_b:
        print("FAIL ❌ RNG hygiene: changing global RNG changed the outcome.")
        print("This strongly suggests a module is using global random/np.random.")
        print("Signature A:", json.dumps(sig_a1, sort_keys=True))
        print("Signature B:", json.dumps(sig_b, sort_keys=True))
        code = 3
    else:
        print("PASS ✅")
        code = 0

    # Test C: (soft) different env seed should usually differ
    _, h_c = run_episode(
        env_seed=env_seed + 1,
        global_py_seed=111,
        global_np_seed=111,
        steps=steps,
        hero_level=hero_level,
        opp_level=opp_level,
        action_seed=999,
    )
    print("TEST C (soft): different env seed")
    print(f"  hash seed {env_seed}:", h_a1)
    print(f"  hash seed {env_seed + 1}:", h_c)
    if h_c == h_a1:
        print("WARN ⚠️ Different env seed produced the same hash (possible but unlikely).")
    else:
        print("OK ✅")

    # Baseline check (default is pinned)
    if not args.no_baseline:
        baseline = (args.baseline or "").strip()
        print("BASELINE CHECK")
        print("  baseline:", baseline)
        print("  current :", h_a1)
        if baseline != h_a1:
            print("FAIL ❌ baseline mismatch")
            return 4
        print("MATCH ✅")

    # Optional static scan (excludes backups/archives)
    if not args.no_scan:
        dojo_root = Path(__file__).resolve().parent
        src_root = dojo_root / "src"
        hits = scan_for_global_rng(src_root)
        print("STATIC SCAN: global RNG usage patterns (excluding backups)")
        if not hits:
            print("  No obvious global RNG calls found in active src/*.py ✅")
        else:
            print(f"  Found {len(hits)} potential global RNG call(s) ⚠️")
            for (f, line_no, kind, line) in hits[:25]:
                print(f"    {kind}: {f}:{line_no}: {line}")
            if len(hits) > 25:
                print(f"    ... ({len(hits) - 25} more)")
            print("  Note: some hits may be benign (tests, seeding, etc.), but they are worth reviewing.")

    return code


if __name__ == "__main__":
    raise SystemExit(main())
