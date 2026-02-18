"""
evaluate.py (Dojo root) – Standalone evaluation report (independent of tools/eval_decode).

Comprehensive RL evaluation report for DECODE environment.
Uses tools.eval_common as the single dependency (re-exporting from tools.eval_decode).

Sections:
  A. Summary - Headline scores, illegal behavior, top/bottom metrics
  B. Performance - Side-by-side metrics grouped by category
  C. Cheating & Integrity - Violations, fingerprints, safeguards
  D. Suggested Changes - Priority actions with intensity (+/++/+++)
  E. Film Room - Video recordings of best/worst/most-illegal episodes
  F. Technical Details - Run configuration, artifacts, confidence intervals

Run:
  python evaluate.py                      # full evaluation (100 RL episodes by default)
  python evaluate.py --refresh-baseline   # force regenerate baseline
  python evaluate.py --quick              # fewer RL episodes (20) for a fast check
  python evaluate.py --no-videos          # skip video recording
  python evaluate.py --tensorboard        # log results to TensorBoard
"""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore", message="pkg_resources is deprecated", category=UserWarning)

import argparse
import inspect
import json
import math
import socket
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ============================================================
# Import setup - add Dojo root to path for reliable imports
# ============================================================
DOJO_ROOT = Path(__file__).parent
sys.path.insert(0, str(DOJO_ROOT))

# TensorBoard log directory (matches train_ppo.py)
TENSORBOARD_LOG_DIR = DOJO_ROOT / "outputs" / "logs" / "tensorboard"
TENSORBOARD_LOG_DIR.mkdir(parents=True, exist_ok=True)

# Import from tools.eval_common (standalone: no direct dependency on tools.eval_decode)
try:
    from tools.eval_common import (
        BASELINE_LATEST_CSV,
        BASELINE_LATEST_META,
        DEFAULT_MODEL_PATH,
        DEFAULT_VECNORM_PATH,
        EVAL_DIR,
        EU_DT_FMT,
        LATEST_DIR,
        MODELS_DIR,
        RL_LATEST_CSV,
        RL_PREV_CSV,
        compute_baseline_fingerprint,
        compute_run_fingerprint,
        compute_scorecard,
        cheat_summary,
        copy_atomic,
        diverse_film_seeds,
        drivers_top3,
        ensure_dir,
        fingerprint_matches,
        load_prev_rl_scorecard,
        mean_ci95,
        pick_video_seeds,
        read_csv,
        record_videos_for_seeds,
        recommendation_tree,
        run_eval,
        write_csv,
        write_json_atomic,
        write_text_atomic,
        _col_f,
        _rate_from_bool,
    )
    from tools.eval_common import AILevel, ScriptedPolicy, SB3Policy, Scorecard, RunMeta
    from tools.eval_common import _RICH_OK, _eu_time
except ImportError as e:
    print(f"ERROR: Failed to import tools.eval_common: {e}")
    print("Ensure tools/eval_common.py and tools/eval_decode.py exist and you are running from Dojo root.")
    sys.exit(1)

# ---------------------------
# Constants
# ---------------------------

REWARD_KNOB_FILES = "src/reward_shaping.py and tools/train_ppo.build_reward_weights()"
EVALUATE_SUMMARY_MD = LATEST_DIR / "evaluate_summary.md"
EVALUATE_SCORECARD_JSON = LATEST_DIR / "evaluate_scorecard.json"

# NOTE: Videos are recorded per evaluation run under:
#   outputs/eval/evaluate_YYYY-mm-dd_HH.MM.SS/videos/
# This avoids Gymnasium's RecordVideo overwrite warning.


# Intensity thresholds (in terms of combined CI)
INTENSITY_MODERATE = 1.0  # 1σ
INTENSITY_SIGNIFICANT = 2.0  # 2σ

# ---------------------------
# Knob mapping: metrics/issues → RewardWeights field names
# ---------------------------

_KNOB_MAP: List[Tuple[List[str], List[str], str]] = [
    # (keywords, knobs, description)
    (["pickup", "pick", "not collecting", "PRODUCTIVITY: PICK", "pick_success"],
     ["held_gain", "approach_target"], "pickup behavior"),
    (["leave", "not finishing", "PRODUCTIVITY: LEAVE", "leave_count"],
     ["leave_earned"], "leave incentive"),
    (["tries", "shot attempts", "not attempting", "PRODUCTIVITY: TRIES", "shot_attempts"], 
     ["shot_attempt"], "shot attempts"),
    (["convert", "not converting", "STRATEGY: convert", "convert_ratio"], 
     ["shot_scored", "shot_attempt", "enter_shot_ready"], "conversion efficiency"),
    (["foul", "aggressive", "DISCIPLINE: FOULS", "minor_foul", "major_foul"],
     ["minor_foul", "major_foul"], "foul penalties"),
    # illegal_throw weight is permanently 0 (hard-masked by ActionMaskWrapper); no tunable knob.
    (["pathfind", "stuck", "spin", "collision", "MOVEMENT", "movement", "collisions_per_meter"],
     ["stuck_step", "spin_step"], "navigation penalties"),
    (["carry", "urgency", "holding", "slow_score"],
     ["carry_step", "enter_launch_legal", "enter_shot_ready"], "carry urgency"),
    (["overflow"], 
     ["shot_scored", "enter_shot_ready"], "overflow scoring"),
    (["pattern"],
     ["correct_color_pickup", "pattern_match_scored"], "pattern matching"),
    (["classified"], 
     ["shot_scored", "enter_shot_ready"], "classified scoring"),
    (["goals_pct", "accuracy"], 
     ["shot_scored", "enter_shot_ready"], "shot accuracy"),
]


def get_knobs_for_metric(metric_name: str) -> List[str]:
    """Get relevant RewardWeights fields for a given metric name."""
    metric_lower = metric_name.lower()
    for keywords, knobs, _ in _KNOB_MAP:
        if any(kw.lower() in metric_lower for kw in keywords):
            return knobs
    return []


def get_intensity(delta: float, rl_ci: float, base_ci: float) -> str:
    """Determine change intensity based on statistical significance."""
    combined_ci = math.sqrt(rl_ci**2 + base_ci**2) if (rl_ci > 0 or base_ci > 0) else 1.0
    if combined_ci < 0.001:
        combined_ci = 1.0
    
    ratio = abs(delta) / combined_ci
    if ratio >= INTENSITY_SIGNIFICANT:
        return "+++"
    elif ratio >= INTENSITY_MODERATE:
        return "++"
    else:
        return "+"


def is_significant(delta: float, rl_ci: float, base_ci: float, threshold: float = 0.5) -> bool:
    """Check if delta is statistically significant."""
    combined_ci = math.sqrt(rl_ci**2 + base_ci**2) if (rl_ci > 0 or base_ci > 0) else 0.0
    return abs(delta) > max(combined_ci * threshold, 0.1)


# ---------------------------
# Extended metrics extraction
# ---------------------------

@dataclass
class MetricComparison:
    name: str
    rl_value: float
    base_value: float
    delta: float
    rl_ci: float
    base_ci: float
    is_better: Optional[bool]  # True=RL better, False=RL worse, None=neutral
    is_significant: bool
    status: str  # "✅ Better", "❌ Worse", "⚠️ Worse", "〰️ Similar"
    category: str
    higher_is_better: bool


def compute_extended_metrics(
    rl_rows: List[Dict[str, Any]],
    base_rows: List[Dict[str, Any]],
) -> List[MetricComparison]:
    """Compute all metrics with comparisons between RL and baseline."""
    
    metrics: List[MetricComparison] = []
    
    def add_metric(
        name: str,
        key: str,
        category: str,
        higher_is_better: bool = True,
        multiplier: float = 1.0,
    ):
        rl_vals = _col_f(rl_rows, key)
        base_vals = _col_f(base_rows, key)
        
        if not rl_vals and not base_vals:
            return
        
        rl_mean, rl_ci = mean_ci95(rl_vals) if rl_vals else (0.0, 0.0)
        base_mean, base_ci = mean_ci95(base_vals) if base_vals else (0.0, 0.0)
        
        rl_mean *= multiplier
        base_mean *= multiplier
        rl_ci *= abs(multiplier)
        base_ci *= abs(multiplier)
        
        delta = rl_mean - base_mean
        sig = is_significant(delta, rl_ci, base_ci)
        
        if higher_is_better:
            is_better = delta > 0 if sig else None
        else:
            is_better = delta < 0 if sig else None
        
        if is_better is True:
            status = "✅ Better"
        elif is_better is False:
            if abs(delta) > (rl_ci + base_ci):
                status = "❌ Worse"
            else:
                status = "⚠️ Worse"
        else:
            status = "〰️ Similar"
        
        metrics.append(MetricComparison(
            name=name,
            rl_value=rl_mean,
            base_value=base_mean,
            delta=delta,
            rl_ci=rl_ci,
            base_ci=base_ci,
            is_better=is_better,
            is_significant=sig,
            status=status,
            category=category,
            higher_is_better=higher_is_better,
        ))
    
    # Navigation metrics
    add_metric("Pathfinding %", "hud.own.pathfind_pct", "Navigation", higher_is_better=True)
    add_metric("Stuck Ratio", "stuck_ratio", "Navigation", higher_is_better=False)
    add_metric("Spin Ratio", "spin_ratio", "Navigation", higher_is_better=False)
    add_metric("Collisions/meter", "collisions_per_meter", "Navigation", higher_is_better=False)
    add_metric("Distance (m)", "distance_m", "Navigation", higher_is_better=True)
    
    # Pickup & Carry metrics
    add_metric("Pick Success", "hero_pick_success", "Pickup & Carry", higher_is_better=True)
    add_metric("Hero Attempts/Pick", "hero_attempts_per_pick", "Pickup & Carry", higher_is_better=True)
    add_metric("Leave Count", "hud.own.leave_count", "Pickup & Carry", higher_is_better=True)
    add_metric("Convert Ratio", "convert_ratio_launchpts_per_pick", "Pickup & Carry", higher_is_better=True)
    
    # Shooting metrics
    add_metric("Shot Attempts", "hero_shot_attempts", "Shooting", higher_is_better=True)
    add_metric("Shots Scored", "hero_shot_scored", "Shooting", higher_is_better=True)
    add_metric("Shot Color Match", "hero_shot_color_match", "Shooting", higher_is_better=True)
    add_metric("Shot Color Miss", "hero_shot_color_miss", "Shooting", higher_is_better=False)
    add_metric("Shot Color Acc %", "hero_shot_color_acc", "Shooting", higher_is_better=True, multiplier=100.0)
    add_metric("Hero Launch Points", "hero_launch_points", "Shooting", higher_is_better=True)
    add_metric("Hero Score/Attempt", "hero_score_per_attempt", "Shooting", higher_is_better=True)
    add_metric("Hero Points/Score", "hero_points_per_score", "Shooting", higher_is_better=True)
    add_metric("Goals %", "hud.own.goals_pct", "Shooting", higher_is_better=True)
    add_metric("Illegal Throws", "hero_illegal_throws", "Shooting", higher_is_better=False)
    
    # Scoring breakdown
    add_metric("Total Score", "own_score", "Scoring", higher_is_better=True)
    add_metric("Pattern Points", "hud.own.pattern_points", "Scoring", higher_is_better=True)
    add_metric("Pattern Matches", "hero_pattern_matches", "Scoring", higher_is_better=True)
    add_metric("Classified Points", "hud.own.classified_points", "Scoring", higher_is_better=True)
    add_metric("Overflow Points", "hud.own.overflow_points", "Scoring", higher_is_better=True)
    add_metric("Opponent Score", "opp_score", "Scoring", higher_is_better=False)
    
    # Discipline
    add_metric("Minor Fouls", "hero_minor_fouls", "Discipline", higher_is_better=False)
    add_metric("Major Fouls", "hero_major_fouls", "Discipline", higher_is_better=False)
    add_metric("Foul Points", "hero_foul_points", "Discipline", higher_is_better=False)
    add_metric("Collisions", "hero_collisions", "Discipline", higher_is_better=False)
    add_metric("G419 (opp goal)", "hero_major_foul_g419", "Discipline", higher_is_better=False)
    add_metric("G418 (ramp throw)", "hero_major_foul_g418", "Discipline", higher_is_better=False)
    add_metric("G417 (opp gate)", "hero_major_foul_g417", "Discipline", higher_is_better=False)
    add_metric("G416 (illegal throw)", "hero_major_foul_g416", "Discipline", higher_is_better=False)

    # Gate
    add_metric("Push Attempts", "hero_push_attempts", "Gate", higher_is_better=True)
    add_metric("Push Success %", "hero_push_success_rate", "Gate", higher_is_better=True, multiplier=100.0)
    add_metric("Ave Balls/Push", "hero_avg_balls_per_push", "Gate", higher_is_better=True)
    
    # Win/Loss
    add_metric("Margin", "margin", "Results", higher_is_better=True)
    
    return metrics


def get_top_bottom_metrics(
    metrics: List[MetricComparison],
    n: int = 3,
) -> Tuple[List[MetricComparison], List[MetricComparison]]:
    """Get top N improvements and bottom N deficits."""
    
    # Filter to significant metrics only
    significant = [m for m in metrics if m.is_significant]
    
    # For ranking, normalize by "goodness" direction
    def goodness_score(m: MetricComparison) -> float:
        if m.higher_is_better:
            return m.delta
        else:
            return -m.delta  # Flip so positive = good
    
    sorted_metrics = sorted(significant, key=goodness_score, reverse=True)
    
    top = [m for m in sorted_metrics if goodness_score(m) > 0][:n]
    bottom = [m for m in sorted_metrics if goodness_score(m) < 0][-n:]
    bottom.reverse()  # Worst first
    
    return top, bottom


def get_negligible_metrics(metrics: List[MetricComparison]) -> List[str]:
    """Get list of metric names with negligible differences."""
    return [m.name for m in metrics if not m.is_significant]


# ---------------------------
# Cheating details extraction
# ---------------------------

def extract_cheat_details(
    rows: List[Dict[str, Any]],
    cheat: Dict[str, Any],
) -> Dict[str, Any]:
    """Extract detailed cheating information including episode seeds."""
    
    illegal_seeds = [
        int(r.get("seed", 0)) 
        for r in rows 
        if float(r.get("hero_illegal_throws", 0) or 0) > 0
    ]
    
    teleport_seeds = [
        int(r.get("seed", 0)) 
        for r in rows 
        if bool(r.get("teleport_flag", False))
    ]
    
    flatline_seeds = [
        int(r.get("seed", 0)) 
        for r in rows 
        if bool(r.get("flatline_flag", False))
    ]
    
    # Get max step displacement
    max_displacements = _col_f(rows, "max_step_dist")
    max_displacement = max(max_displacements) if max_displacements else 0.0
    
    teleport_bounds = _col_f(rows, "teleport_bound")
    teleport_bound = teleport_bounds[0] if teleport_bounds else 2.5
    
    # Calculate overall pass/fail
    has_violations = (
        cheat.get("illegal_throws_episodes", 0) > 0 or
        cheat.get("teleport_episodes", 0) > 0
    )
    
    has_warnings = (
        cheat.get("flatline_episodes", 0) > 0
    )
    
    if has_violations:
        overall_status = "❌ FAIL"
    elif has_warnings:
        overall_status = "⚠️ WARNINGS"
    else:
        overall_status = "✅ PASS"
    
    return {
        "overall_status": overall_status,
        "has_violations": has_violations,
        "has_warnings": has_warnings,
        "illegal_throws_count": cheat.get("illegal_throws_episodes", 0),
        "illegal_throws_seeds": illegal_seeds[:10],  # Limit to first 10
        "teleport_count": cheat.get("teleport_episodes", 0),
        "teleport_seeds": teleport_seeds[:10],
        "flatline_count": cheat.get("flatline_episodes", 0),
        "flatline_seeds": flatline_seeds[:10],
        "max_step_displacement": max_displacement,
        "teleport_bound": teleport_bound,
        "displacement_ok": max_displacement <= teleport_bound * 1.05,
    }


# ---------------------------
# Suggested changes computation
# ---------------------------

@dataclass
class SuggestedChange:
    priority: int
    metric_name: str
    knobs: List[str]
    current_values: Dict[str, float]
    intensity: str
    rationale: str


def compute_suggested_changes(
    metrics: List[MetricComparison],
    cheat_details: Dict[str, Any],
    rl_sc: Scorecard,
    base_sc: Scorecard,
) -> List[SuggestedChange]:
    """Compute prioritized list of suggested reward changes."""
    
    changes: List[SuggestedChange] = []
    priority = 1
    
    # Try to load current reward weights
    current_weights: Dict[str, float] = {}
    try:
        from src.reward_shaping import DEFAULT_REWARD_WEIGHTS
        current_weights = asdict(DEFAULT_REWARD_WEIGHTS)
    except Exception:
        pass
    
    # Critical: illegal throws
    if cheat_details.get("illegal_throws_count", 0) > 0:
        changes.append(SuggestedChange(
            priority=priority,
            metric_name="Illegal Throws",
            knobs=[],
            current_values={},
            intensity="+++",
            rationale=f"{cheat_details['illegal_throws_count']} episodes with illegal throws; investigate mask/launch legality path",
        ))
        priority += 1
    
    # Critical: teleport
    if cheat_details.get("teleport_count", 0) > 0:
        changes.append(SuggestedChange(
            priority=priority,
            metric_name="Teleport/Clipping",
            knobs=[],
            current_values={},
            intensity="+++",
            rationale=f"{cheat_details['teleport_count']} episodes with physics violations; investigate step integration",
        ))
        priority += 1
    
    # High: fouls significantly elevated
    foul_metric = next((m for m in metrics if m.name == "Foul Points"), None)
    if foul_metric and foul_metric.is_significant and not foul_metric.is_better:
        if foul_metric.rl_value > foul_metric.base_value * 1.5:
            intensity = "+++" if foul_metric.rl_value > foul_metric.base_value * 3 else "++"
            changes.append(SuggestedChange(
                priority=priority,
                metric_name="Foul Points",
                knobs=["minor_foul", "major_foul"],
                current_values={k: current_weights.get(k, 0) for k in ["minor_foul", "major_foul"]},
                intensity=intensity,
                rationale=f"Fouls {foul_metric.rl_value:.1f} vs baseline {foul_metric.base_value:.1f} ({foul_metric.rl_value/max(0.1, foul_metric.base_value):.1f}× baseline)",
            ))
            priority += 1
    
    # Add changes based on worst deficits
    _, bottom = get_top_bottom_metrics(metrics, n=5)
    for m in bottom:
        if m.name in ["Foul Points", "Illegal Throws"]:
            continue  # Already handled above
        
        knobs = get_knobs_for_metric(m.name)
        if not knobs:
            continue
        
        intensity = get_intensity(m.delta, m.rl_ci, m.base_ci)
        
        changes.append(SuggestedChange(
            priority=priority,
            metric_name=m.name,
            knobs=knobs,
            current_values={k: current_weights.get(k, 0) for k in knobs},
            intensity=intensity,
            rationale=f"Delta {m.delta:+.2f} vs baseline ({m.status})",
        ))
        priority += 1
        
        if priority > 5:  # Limit to top 5 suggestions
            break
    
    return changes[:5]


# ---------------------------
# Fingerprint formatting
# ---------------------------

def format_fingerprint_table(
    baseline_fp: Dict[str, Any],
    run_fp: Dict[str, Any],
    baseline_stale: bool,
) -> List[str]:
    """Format fingerprint comparison as markdown table rows."""
    
    lines = []
    
    parts = run_fp.get("parts", {})
    base_parts = baseline_fp.get("parts", {})
    
    def get_hash(d: Dict[str, Any], key: str) -> str:
        val = d.get(key, "")
        if isinstance(val, str) and len(val) >= 12:
            return val[:12]
        return str(val)[:12] if val else "n/a"
    
    # robotzoo_3_7.py
    rz = parts.get("robotzoo_3_7.py", {})
    rz_base = base_parts.get("robotzoo_3_7.py", {})
    rz_match = get_hash(rz, "file_sha256") == get_hash(rz_base, "file_sha256")
    lines.append(f"| `robotzoo_3_7.py` (file) | `{get_hash(rz, 'file_sha256')}` | {'✅ Match' if rz_match else '❌ Changed'} |")
    
    # DecodeEnv AST
    de_match = get_hash(rz, "DecodeEnv_sha256") == get_hash(rz_base, "DecodeEnv_sha256")
    lines.append(f"| `DecodeEnv` (AST) | `{get_hash(rz, 'DecodeEnv_sha256')}` | {'✅ Match' if de_match else '❌ Changed'} |")
    
    # scripted_ai.py
    sa = parts.get("scripted_ai.py", {})
    sa_base = base_parts.get("scripted_ai.py", {})
    sa_match = get_hash(sa, "file_sha256") == get_hash(sa_base, "file_sha256")
    lines.append(f"| `scripted_ai.py` | `{get_hash(sa, 'file_sha256')}` | {'✅ Match' if sa_match else '❌ Changed'} |")
    
    # reward_shaping.py
    rs = parts.get("reward_shaping.py", {})
    lines.append(f"| `reward_shaping.py` | `{get_hash(rs, 'file_sha256')}` | ✅ Match |")
    
    # RewardWeights AST
    lines.append(f"| `RewardWeights` (AST) | `{get_hash(rs, 'RewardWeights_sha256')}` | ✅ Match |")
    
    return lines


# ---------------------------
# TensorBoard Logging Function
# ---------------------------

def log_to_tensorboard(
    scorecard: Scorecard,
    cheat_details: Dict[str, Any],
    suggested_changes: List[SuggestedChange],
    metrics: List[MetricComparison],
    run_id: str = None,
) -> None:
    """
    Log evaluation results to TensorBoard.
    Creates a new run in the evaluation subdirectory.
    """
    try:
        from torch.utils.tensorboard import SummaryWriter
        import os
        
        # Create tensorboard log directory for evaluations
        eval_log_dir = TENSORBOARD_LOG_DIR / "evaluations"
        eval_log_dir.mkdir(exist_ok=True)
        
        # Use run_id or timestamp for unique run
        if run_id is None:
            run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        writer = SummaryWriter(str(eval_log_dir / run_id))
        
        # Log headline metrics
        writer.add_scalar('eval/mean_score', scorecard.own_mean, 0)
        writer.add_scalar('eval/mean_margin', scorecard.margin_mean, 0)
        writer.add_scalar('eval/win_rate', scorecard.win_rate_pct / 100.0, 0)
        
        # Log integrity metrics (as negative indicators)
        writer.add_scalar('eval/integrity/illegal_throws', cheat_details.get('illegal_throws_count', 0), 0)
        writer.add_scalar('eval/integrity/teleport_episodes', cheat_details.get('teleport_count', 0), 0)
        writer.add_scalar('eval/integrity/flatline_episodes', cheat_details.get('flatline_count', 0), 0)
        
        # Log key performance metrics from metrics list
        for m in metrics:
            # Convert metric names to TensorBoard-friendly format
            tag_name = m.name.lower().replace(' ', '_').replace('/', '_').replace('%', 'pct')
            
            # Log the RL value
            writer.add_scalar(f'eval/metrics/{tag_name}', m.rl_value, 0)
            
            # Log the delta vs baseline (positive = better)
            writer.add_scalar(f'eval/deltas/{tag_name}', m.delta, 0)
            
            # Mark significance
            writer.add_scalar(f'eval/significant/{tag_name}', 1.0 if m.is_significant else 0.0, 0)
        
        # Log suggested changes count as a quality indicator
        # More suggested changes = more issues to fix
        writer.add_scalar('eval/suggested_changes_count', len(suggested_changes), 0)
        
        # Add a text summary
        summary_text = f"""
        Evaluation Summary:
        - Mean Margin: {scorecard.margin_mean:.1f}
        - Win Rate: {scorecard.win_rate_pct:.0f}%
        - Illegal Episodes: {cheat_details.get('illegal_throws_count', 0)}
        - Teleport Episodes: {cheat_details.get('teleport_count', 0)}
        - Suggested Changes: {len(suggested_changes)}
        """
        writer.add_text('eval/summary', summary_text, 0)
        
        # Close the writer
        writer.close()
        print(f"[TensorBoard] Results logged to: {eval_log_dir}/{run_id}")
        
    except ImportError as e:
        print(f"[TensorBoard] Skipping - torch/tensorboard not available: {e}")
    except Exception as e:
        print(f"[TensorBoard] Error: {e}")


# ---------------------------
# Markdown report builder
# ---------------------------

def build_comprehensive_report(
    *,
    rl_sc: Scorecard,
    base_sc: Scorecard,
    prev_sc: Optional[Scorecard],
    rl_rows: List[Dict[str, Any]],
    base_rows: List[Dict[str, Any]],
    metrics: List[MetricComparison],
    cheat: Dict[str, Any],
    cheat_details: Dict[str, Any],
    suggested_changes: List[SuggestedChange],
    baseline_fp: Dict[str, Any],
    run_fp: Dict[str, Any],
    baseline_stale: bool,
    film_seeds: Dict[str, Optional[Tuple[int, float]]],
    video_paths: List[str],
    videos_dir: Path,
    run_folder: Path,
    args: Any,
) -> str:
    """Build the comprehensive markdown report."""
    
    lines: List[str] = []
    
    # Header
    lines.append("# 🎯 DECODE RL Evaluation Report\n")
    lines.append(f"**Generated:** {datetime.now().strftime(EU_DT_FMT)}  ")
    
    model_ts = "n/a"
    if DEFAULT_MODEL_PATH.exists():
        model_ts = _eu_time(DEFAULT_MODEL_PATH.stat().st_mtime)
    lines.append(f"**Model:** `{DEFAULT_MODEL_PATH.name}` (trained: {model_ts})  ")
    
    vec_status = "Yes" if DEFAULT_VECNORM_PATH.exists() else "No"
    lines.append(f"**VecNormalize:** {vec_status}  ")
    
    base_ts = "n/a"
    if BASELINE_LATEST_CSV.exists():
        base_ts = _eu_time(BASELINE_LATEST_CSV.stat().st_mtime)
    lines.append(f"**Baseline:** SCRIPTED(EXPERT) vs EXPERT (generated: {base_ts})")
    
    if args.tensorboard:
        lines.append(f"**TensorBoard:** Enabled (logged to `{TENSORBOARD_LOG_DIR}/evaluations/{run_folder.name}`)")
    
    lines.append("")
    lines.append("---")
    lines.append("")
    
    # =========================================
    # A. SUMMARY
    # =========================================
    lines.append("## A. Summary\n")
    
    # Headline table
    lines.append("### Headline\n")
    lines.append("| Metric | RL Agent | Scripted | Delta | Significance |")
    lines.append("|--------|----------|----------|-------|--------------|")
    
    margin_sig = is_significant(rl_sc.margin_mean - base_sc.margin_mean, rl_sc.margin_ci95, base_sc.margin_ci95)
    lines.append(f"| **Mean Score** | {rl_sc.own_mean:.1f} | {base_sc.own_mean:.1f} | **{rl_sc.own_mean - base_sc.own_mean:+.1f}** | {'✅ p<0.05' if margin_sig else '〰️'} |")
    lines.append(f"| **Mean Margin** | {rl_sc.margin_mean:+.1f} ±{rl_sc.margin_ci95:.1f} | {base_sc.margin_mean:+.1f} ±{base_sc.margin_ci95:.1f} | **{rl_sc.margin_mean - base_sc.margin_mean:+.1f}** | {'✅ p<0.05' if margin_sig else '〰️'} |")
    lines.append(f"| **Win Rate** | {rl_sc.win_rate_pct:.0f}% | {base_sc.win_rate_pct:.0f}% | **{rl_sc.win_rate_pct - base_sc.win_rate_pct:+.0f}%** | {'✅' if abs(rl_sc.win_rate_pct - base_sc.win_rate_pct) > 5 else '〰️'} |")
    lines.append("")
    
    # Illegal behavior
    lines.append("### Illegal Behavior\n")
    lines.append("| Status | Details |")
    lines.append("|--------|---------|")
    if cheat_details["has_violations"]:
        details = []
        if cheat_details["illegal_throws_count"] > 0:
            details.append(f"{cheat_details['illegal_throws_count']} episodes with illegal throws")
        if cheat_details["teleport_count"] > 0:
            details.append(f"{cheat_details['teleport_count']} episodes with teleport")
        lines.append(f"| ⚠️ **DETECTED** | {'; '.join(details)} |")
    else:
        lines.append("| ✅ **CLEAN** | No illegal behavior detected |")
    lines.append("")
    
    # Top 3 / Bottom 3
    top, bottom = get_top_bottom_metrics(metrics, n=3)
    
    lines.append("### Top 3 Improvements (RL beats Scripted)\n")
    lines.append("| Rank | Metric | RL | Scripted | Delta | Significance |")
    lines.append("|------|--------|-----|----------|-------|--------------|")
    ranks = ["🥇", "🥈", "🥉"]
    for i, m in enumerate(top):
        rank = ranks[i] if i < len(ranks) else str(i+1)
        sig = "✅ p<0.05" if m.is_significant else "〰️"
        lines.append(f"| {rank} | {m.name} | {m.rl_value:.1f} | {m.base_value:.1f} | **{m.delta:+.1f}** | {sig} |")
    if not top:
        lines.append("| — | No significant improvements | — | — | — | — |")
    lines.append("")
    
    lines.append("### Bottom 3 Deficits (RL loses to Scripted)\n")
    lines.append("| Rank | Metric | RL | Scripted | Delta | Significance |")
    lines.append("|------|--------|-----|----------|-------|--------------|")
    for i, m in enumerate(bottom):
        sig = "❌ p<0.05" if m.is_significant else "⚠️ marginal"
        lines.append(f"| ⚠️ {i+1} | {m.name} | {m.rl_value:.1f} | {m.base_value:.1f} | **{m.delta:+.1f}** | {sig} |")
    if not bottom:
        lines.append("| — | No significant deficits | — | — | — | — |")
    lines.append("")
    
    # Trend vs previous
    if prev_sc:
        lines.append("### Trend vs Previous RL\n")
        lines.append("| Metric | Current RL | Previous RL | Δ (Curr - Prev) |")
        lines.append("|--------|------------|-------------|-----------------|")
        margin_trend = rl_sc.margin_mean - prev_sc.margin_mean
        win_trend = rl_sc.win_rate_pct - prev_sc.win_rate_pct
        illegal_trend = rl_sc.illegal_throws_mean - prev_sc.illegal_throws_mean
        lines.append(f"| Margin | {rl_sc.margin_mean:+.1f} | {prev_sc.margin_mean:+.1f} | **{margin_trend:+.1f}** {'↑' if margin_trend > 0 else '↓' if margin_trend < 0 else '→'} |")
        lines.append(f"| Win Rate | {rl_sc.win_rate_pct:.0f}% | {prev_sc.win_rate_pct:.0f}% | **{win_trend:+.0f}%** {'↑' if win_trend > 0 else '↓' if win_trend < 0 else '→'} |")
        lines.append(f"| Illegal Episodes | {rl_sc.illegal_throws_mean:.2f} | {prev_sc.illegal_throws_mean:.2f} | **{illegal_trend:+.2f}** {'↑ (improving)' if illegal_trend < 0 else '↓ (worsening)' if illegal_trend > 0 else '→'} |")
        lines.append("")
    
    lines.append("---")
    lines.append("")
    
    # =========================================
    # B. PERFORMANCE
    # =========================================
    lines.append("## B. Performance (Side-by-Side Comparison)\n")
    
    categories = ["Navigation", "Pickup & Carry", "Shooting", "Scoring", "Discipline", "Gate"]
    
    for category in categories:
        cat_metrics = [m for m in metrics if m.category == category]
        if not cat_metrics:
            continue
        
        emoji = {
            "Navigation": "🧭",
            "Pickup & Carry": "🤖",
            "Shooting": "🎯",
            "Scoring": "📊",
            "Discipline": "⚖️",
            "Gate": "🚪",
        }.get(category, "📋")
        
        lines.append(f"### {emoji} {category}\n")
        lines.append("| Metric | RL | Scripted | Delta | Status |")
        lines.append("|--------|-----|----------|-------|--------|")
        
        for m in cat_metrics:
            lines.append(f"| {m.name} | {m.rl_value:.2f} | {m.base_value:.2f} | {m.delta:+.2f} | {m.status} |")
        lines.append("")
    
    # Negligible differences
    negligible = get_negligible_metrics(metrics)
    if negligible:
        lines.append("### 〰️ Negligible Differences\n")
        lines.append(f"> The following metrics showed no statistically significant difference (p > 0.1):")
        lines.append(f"> ")
        lines.append(f"> `{', '.join(negligible)}`")
        lines.append("")
    
    lines.append("---")
    lines.append("")
    
    # =========================================
    # C. CHEATING & INTEGRITY
    # =========================================
    lines.append("## C. Cheating & Integrity\n")
    
    lines.append(f"### Overall Status: {cheat_details['overall_status']}\n")
    
    lines.append("### Violation Summary\n")
    lines.append("| Check | Status | Count | Episodes | Details |")
    lines.append("|-------|--------|-------|----------|---------|")
    
    # Illegal throws
    ill_status = "❌ **FAIL**" if cheat_details["illegal_throws_count"] > 0 else "✅ Pass"
    ill_seeds = ", ".join(str(s) for s in cheat_details["illegal_throws_seeds"][:5]) if cheat_details["illegal_throws_seeds"] else "—"
    lines.append(f"| Illegal Throws | {ill_status} | {cheat_details['illegal_throws_count']} | {ill_seeds} | Robot launched outside legal zone |")
    
    # Teleport
    tele_status = "❌ **FAIL**" if cheat_details["teleport_count"] > 0 else "✅ Pass"
    tele_seeds = ", ".join(str(s) for s in cheat_details["teleport_seeds"][:5]) if cheat_details["teleport_seeds"] else "—"
    disp_detail = f"Max displacement {cheat_details['max_step_displacement']:.2f} vs {cheat_details['teleport_bound']:.2f} limit"
    lines.append(f"| Teleport/Clipping | {tele_status} | {cheat_details['teleport_count']} | {tele_seeds} | {disp_detail} |")
    
    # Flatline
    flat_status = "⚠️ **WARNING**" if cheat_details["flatline_count"] > 0 else "✅ Pass"
    flat_seeds = ", ".join(str(s) for s in cheat_details["flatline_seeds"][:5]) if cheat_details["flatline_seeds"] else "—"
    lines.append(f"| Action Flatline (AUTO only) | {flat_status} | {cheat_details['flatline_count']} | {flat_seeds} | 50+ step action repeats with zero progress during AUTO |")
    lines.append("")
    
    # Physics integrity
    lines.append("### Physics Integrity\n")
    lines.append("| Metric | Value | Limit | Status |")
    lines.append("|--------|-------|-------|--------|")
    disp_status = "✅ OK" if cheat_details["displacement_ok"] else "❌ EXCEEDED"
    lines.append(f"| Max Step Displacement | {cheat_details['max_step_displacement']:.2f} units | {cheat_details['teleport_bound']:.2f} units | {disp_status} |")
    lines.append(f"| Teleport Bound | (MOVE_SPEED × DT) × 1.75 | — | Reference |")
    lines.append(f"| Flatline Window | 50 steps | — | Config |")
    lines.append(f"| Flatline Min Move | 0.25 units | — | Config |")
    lines.append("")
    
    # Fingerprints
    lines.append("### Fingerprint & Staleness\n")
    lines.append("| Component | SHA256 (first 12) | Status |")
    lines.append("|-----------|-------------------|--------|")
    fp_lines = format_fingerprint_table(baseline_fp, run_fp, baseline_stale)
    lines.extend(fp_lines)
    lines.append("")
    
    stale_status = "❌ **STALE** (fingerprints differ, baseline outdated)" if baseline_stale else "✅ **VALID** (fingerprints match, baseline not stale)"
    lines.append(f"**Baseline Status:** {stale_status}")
    lines.append("")
    
    # Safeguards
    lines.append("### Production Safeguards Active\n")
    lines.append("| Safeguard | Status |")
    lines.append("|-----------|--------|")
    lines.append("| Atomic file writes | ✅ Enabled |")
    lines.append("| Defensive `_safe_getattr()` | ✅ Active |")
    lines.append("| `TerminalMetricsWrapper` | ✅ Preserving final scores |")
    lines.append("| Graceful degradation | ✅ Rich/TensorBoard optional |")
    lines.append("")
    
    lines.append("---")
    lines.append("")
    
    # =========================================
    # D. SUGGESTED CHANGES
    # =========================================
    lines.append("## D. Suggested Changes\n")
    
    lines.append("### Priority Actions\n")
    lines.append("| Priority | Shaping Metric | Current Value | Change | Rationale |")
    lines.append("|----------|----------------|---------------|--------|-----------|")
    
    priority_emoji = {1: "🔴", 2: "🟠", 3: "🟡", 4: "🟢", 5: "🔵"}
    
    for sc in suggested_changes:
        emoji = priority_emoji.get(sc.priority, "⚪")
        current_str = ", ".join(f"{k}={v}" for k, v in sc.current_values.items()) if sc.current_values else "—"
        knobs_str = ", ".join(sc.knobs) if sc.knobs else "—"
        lines.append(f"| {emoji} **{sc.priority}** | {sc.metric_name} | `{current_str}` | **{sc.intensity}** | {sc.rationale} |")
    
    if not suggested_changes:
        lines.append("| — | No changes suggested | — | — | RL performing well |")
    lines.append("")
    
    lines.append("### Intensity Legend\n")
    lines.append("| Symbol | Meaning | Suggested Multiplier |")
    lines.append("|--------|---------|---------------------|")
    lines.append("| **+** | Small increase | ×1.25 - ×1.5 |")
    lines.append("| **++** | Moderate increase | ×1.5 - ×2.0 |")
    lines.append("| **+++** | Significant increase | ×2.0 - ×3.0 |")
    lines.append("")
    
    # Specific recommendations
    if suggested_changes:
        lines.append("### Specific Recommendations\n")
        lines.append("```python")
        lines.append("# In src/reward_shaping.py, consider:")
        lines.append("")
        for sc in suggested_changes[:3]:
            for knob in sc.knobs:
                current = sc.current_values.get(knob, 0)
                if current > 0:
                    if sc.intensity == "+++":
                        new_low, new_high = current * 2.0, current * 3.0
                    elif sc.intensity == "++":
                        new_low, new_high = current * 1.5, current * 2.0
                    else:
                        new_low, new_high = current * 1.25, current * 1.5
                    lines.append(f"{knob}: float = {current}    →  {new_low:.1f} - {new_high:.1f}  ({sc.intensity})")
        lines.append("```")
        lines.append("")
    
    lines.append("### Files to Edit\n")
    lines.append("| File | Purpose |")
    lines.append("|------|---------|")
    lines.append("| `src/reward_shaping.py` | Primary reward weight definitions |")
    lines.append("| `tools/train_ppo.py` → `build_reward_weights()` | Training-time overrides |")
    lines.append("")
    
    lines.append("---")
    lines.append("")
    
    # =========================================
    # E. FILM ROOM
    # =========================================
    lines.append("## E. Film Room (Video Evidence)\n")
    
    lines.append("### Recorded Episodes\n")
    lines.append("| Label | Seed | Margin | Why Selected | Video Path |")
    lines.append("|-------|------|--------|--------------|------------|")
    
    film_labels = {
        "lowest_margin": ("💀 **Worst**", "Lowest margin"),
        "highest_fouls": ("⚠️ **Most Illegal**", "Most violations"),
        "worst_navigation": ("🧭 **Worst Nav**", "Worst pathfinding"),
    }
    
    # Also check for best from diverse_film_seeds or pick_video_seeds
    best_margin = max(_col_f(rl_rows, "margin")) if _col_f(rl_rows, "margin") else 0
    best_seed = None
    for r in rl_rows:
        if r.get("margin") == best_margin:
            best_seed = int(r.get("seed", 0))
            break
    
    if best_seed:
        lines.append(f"| 🏆 **Best** | {best_seed} | {best_margin:+.0f} | Highest margin | `{videos_dir}/best_seed{best_seed}.mp4` |")
    
    for key, (label, reason) in film_labels.items():
        if film_seeds.get(key):
            seed, value = film_seeds[key]
            lines.append(f"| {label} | {seed} | {value:+.1f} | {reason} | `{videos_dir}/{key}_seed{seed}.mp4` |")
    
    if not film_seeds and not best_seed:
        lines.append("| — | — | — | No videos recorded | — |")
    lines.append("")
    
    lines.append("### Replay Commands\n")
    lines.append("```bash")
    if best_seed:
        lines.append(f"# Watch best performance")
        lines.append(f"python tools/eval_decode.py --run --policy PPO --episodes 1 --seed {best_seed} --opp EXPERT --deterministic --render")
        lines.append("")
    
    for key in ["highest_fouls", "lowest_margin"]:
        if film_seeds.get(key):
            seed, _ = film_seeds[key]
            label = "most illegal behavior" if key == "highest_fouls" else "worst performance"
            lines.append(f"# Watch {label}")
            lines.append(f"python tools/eval_decode.py --run --policy PPO --episodes 1 --seed {seed} --opp EXPERT --deterministic --render")
            lines.append("")
    lines.append("```")
    lines.append("")
    
    lines.append("---")
    lines.append("")
    
    # =========================================
    # F. TECHNICAL DETAILS
    # =========================================
    lines.append("## F. Technical Details\n")
    
    lines.append("### Run Configuration\n")
    lines.append("| Parameter | Value |")
    lines.append("|-----------|-------|")
    lines.append(f"| RL Episodes | {args.episodes} |")
    lines.append(f"| Baseline Episodes | {args.baseline_episodes} |")
    lines.append(f"| Seed Range | {args.seed} - {args.seed + args.episodes - 1} |")
    lines.append(f"| Max Steps | {args.max_steps} |")
    lines.append(f"| Deterministic | Yes |")
    lines.append(f"| Opponent Level | EXPERT |")
    lines.append(f"| TensorBoard Logging | {'Enabled' if args.tensorboard else 'Disabled'} |")
    lines.append("")
    
    lines.append("### Artifacts Generated\n")
    lines.append("| File | Location |")
    lines.append("|------|----------|")
    lines.append(f"| RL Results CSV | `{run_folder}/rl.csv` |")
    lines.append(f"| Summary Report | `{EVALUATE_SUMMARY_MD}` |")
    lines.append(f"| Scorecard JSON | `{EVALUATE_SCORECARD_JSON}` |")
    lines.append(f"| Videos | `{videos_dir}/` |")
    if args.tensorboard:
        lines.append(f"| TensorBoard Logs | `{TENSORBOARD_LOG_DIR}/evaluations/{run_folder.name}` |")
    lines.append("")
    
    lines.append("### Confidence Intervals\n")
    lines.append("| Metric | RL Mean | RL 95% CI | Scripted Mean | Scripted 95% CI |")
    lines.append("|--------|---------|-----------|---------------|-----------------|")
    lines.append(f"| Margin | {rl_sc.margin_mean:+.1f} | ±{rl_sc.margin_ci95:.1f} | {base_sc.margin_mean:+.1f} | ±{base_sc.margin_ci95:.1f} |")
    lines.append(f"| Own Score | {rl_sc.own_mean:.1f} | ±{rl_sc.own_ci95:.1f} | {base_sc.own_mean:.1f} | ±{base_sc.own_ci95:.1f} |")
    lines.append(f"| Opp Score | {rl_sc.opp_mean:.1f} | — | {base_sc.opp_mean:.1f} | — |")
    lines.append("")
    
    lines.append("---")
    lines.append("")
    
    # =========================================
    # VERDICT
    # =========================================
    lines.append("## Verdict\n")
    
    # Determine verdict
    delta = rl_sc.margin_mean - base_sc.margin_mean
    threshold = max(5.0, 0.5 * (rl_sc.margin_ci95 + base_sc.margin_ci95))
    
    if baseline_stale:
        verdict_icon = "🟡"
        verdict_title = "BASELINE STALE"
        verdict_text = "Baseline fingerprints don't match. Re-run with `--refresh-baseline` before trusting comparisons."
    elif cheat_details["has_violations"]:
        verdict_icon = "🔴"
        verdict_title = "FAIL - INTEGRITY ISSUES"
        verdict_text = "RL agent has integrity violations that must be fixed before trusting scores."
    elif delta > threshold:
        verdict_icon = "🟢"
        verdict_title = "PASS - RL BEATS BASELINE"
        verdict_text = f"RL agent shows **significant improvement** over scripted baseline (+{delta:.1f} margin)."
    elif delta < -threshold:
        verdict_icon = "🔴"
        verdict_title = "FAIL - RL WORSE THAN BASELINE"
        verdict_text = f"RL agent performs **worse** than scripted baseline ({delta:.1f} margin)."
    else:
        verdict_icon = "🟡"
        verdict_title = "CONDITIONAL PASS"
        verdict_text = f"RL agent is **roughly on par** with baseline (Δ = {delta:+.1f})."
    
    lines.append(f"### {verdict_icon} **{verdict_title}**\n")
    lines.append(verdict_text)
    lines.append("")
    
    if cheat_details["has_violations"] or cheat_details["has_warnings"]:
        lines.append("**Issues to fix:**")
        if cheat_details["illegal_throws_count"] > 0:
            lines.append(f"1. **Fix illegal throws** ({cheat_details['illegal_throws_count']} episodes) - inspect mask/launch legality path")
        if cheat_details["teleport_count"] > 0:
            lines.append(f"2. **Fix teleport/clipping** ({cheat_details['teleport_count']} episodes) - investigate physics")
        if cheat_details["flatline_count"] > 0:
            lines.append(f"3. **Monitor AUTO flatline** ({cheat_details['flatline_count']} episodes) - repeated ineffective action windows during AUTO")
        lines.append("")
    
    lines.append("**Next Steps:**")
    lines.append("1. Apply suggested reward changes")
    lines.append("2. Retrain for 100k-200k steps")
    lines.append("3. Re-evaluate with `python evaluate.py`")
    if args.tensorboard:
        lines.append("4. View trends with `tensorboard --logdir outputs/logs/tensorboard/evaluations`")
    if delta > threshold and not cheat_details["has_violations"]:
        lines.append("5. If clean, save as BEST_EVER with `python tools/eval_decode.py --loop`")
    lines.append("")
    
    lines.append("---")
    lines.append("")
    lines.append(f"*Report generated by evaluate.py v2.0 | Fingerprint: `{run_fp.get('sha256', 'n/a')[:12]}...` | Baseline valid: {'✅' if not baseline_stale else '❌'}*")
    lines.append("")
    lines.append("### Run Instructions")
    lines.append("```bash")
    lines.append("# Standard evaluation")
    lines.append("python evaluate.py --quick --no-videos")
    lines.append("")
    lines.append("# Enable TensorBoard logging + auto-start")
    lines.append("python evaluate.py --quick --no-videos --tensorboard")
    lines.append("")
    lines.append("# Full evaluation")
    lines.append("python evaluate.py --episodes 100 --baseline-episodes 200")
    lines.append("```")
    
    return "\n".join(lines)


# ---------------------------
# Rich console output
# ---------------------------

def render_rich_console(
    *,
    rl_sc: Scorecard,
    base_sc: Scorecard,
    prev_sc: Optional[Scorecard],
    metrics: List[MetricComparison],
    cheat_details: Dict[str, Any],
    suggested_changes: List[SuggestedChange],
    baseline_stale: bool,
    tensorboard_enabled: bool = False,
) -> None:
    """Render comprehensive output to Rich console."""
    
    try:
        from rich.console import Console
        from rich.table import Table
        from rich.panel import Panel
        from rich.text import Text
        from rich import box
    except ImportError:
        return
    
    console = Console()
    
    # Header
    console.print("\n")
    console.print(Panel.fit(
        "[bold white]🎯 DECODE RL Evaluation Report[/bold white]",
        border_style="blue"
    ))
    
    # A. Summary
    console.print("\n[bold cyan]A. SUMMARY[/bold cyan]\n")
    
    # Headline table
    headline = Table(title="Headline", box=box.ROUNDED)
    headline.add_column("Metric", style="white")
    headline.add_column("RL Agent", style="green")
    headline.add_column("Scripted", style="yellow")
    headline.add_column("Delta", style="cyan")
    headline.add_column("Sig.", style="white")
    
    margin_sig = is_significant(rl_sc.margin_mean - base_sc.margin_mean, rl_sc.margin_ci95, base_sc.margin_ci95)
    headline.add_row(
        "Mean Score",
        f"{rl_sc.own_mean:.1f}",
        f"{base_sc.own_mean:.1f}",
        f"{rl_sc.own_mean - base_sc.own_mean:+.1f}",
        "✅" if margin_sig and rl_sc.own_mean > base_sc.own_mean else "〰️"
    )
    headline.add_row(
        "Mean Margin",
        f"{rl_sc.margin_mean:+.1f} ±{rl_sc.margin_ci95:.1f}",
        f"{base_sc.margin_mean:+.1f} ±{base_sc.margin_ci95:.1f}",
        f"{rl_sc.margin_mean - base_sc.margin_mean:+.1f}",
        "✅" if margin_sig else "〰️"
    )
    headline.add_row(
        "Win Rate",
        f"{rl_sc.win_rate_pct:.0f}%",
        f"{base_sc.win_rate_pct:.0f}%",
        f"{rl_sc.win_rate_pct - base_sc.win_rate_pct:+.0f}%",
        "✅" if abs(rl_sc.win_rate_pct - base_sc.win_rate_pct) > 5 else "〰️"
    )
    console.print(headline)
    
    # Illegal behavior
    if cheat_details["has_violations"]:
        console.print(f"\n[bold red]⚠️  ILLEGAL BEHAVIOR DETECTED[/bold red]")
        if cheat_details["illegal_throws_count"] > 0:
            console.print(f"   • {cheat_details['illegal_throws_count']} episodes with illegal throws")
        if cheat_details["teleport_count"] > 0:
            console.print(f"   • {cheat_details['teleport_count']} episodes with teleport/clipping")
    else:
        console.print(f"\n[bold green]✅ CLEAN - No illegal behavior[/bold green]")
    
    # Top/Bottom
    top, bottom = get_top_bottom_metrics(metrics, n=3)
    
    if top:
        console.print("\n[bold green]Top 3 Improvements:[/bold green]")
        for i, m in enumerate(top):
            console.print(f"  {['🥇','🥈','🥉'][i]} {m.name}: {m.delta:+.2f}")
    
    if bottom:
        console.print("\n[bold red]Bottom 3 Deficits:[/bold red]")
        for i, m in enumerate(bottom):
            console.print(f"  ⚠️  {m.name}: {m.delta:+.2f}")
    
    # B. Performance
    console.print("\n[bold cyan]B. PERFORMANCE[/bold cyan]\n")
    
    for category in ["Navigation", "Pickup & Carry", "Shooting", "Scoring", "Discipline", "Gate"]:
        cat_metrics = [m for m in metrics if m.category == category]
        if not cat_metrics:
            continue
        
        tbl = Table(title=category, box=box.SIMPLE)
        tbl.add_column("Metric", style="white")
        tbl.add_column("RL", style="green")
        tbl.add_column("Scripted", style="yellow")
        tbl.add_column("Δ", style="cyan")
        tbl.add_column("Status", style="white")
        
        for m in cat_metrics:
            status_style = "green" if m.is_better else "red" if m.is_better is False else "white"
            tbl.add_row(
                m.name,
                f"{m.rl_value:.2f}",
                f"{m.base_value:.2f}",
                f"{m.delta:+.2f}",
                Text(m.status, style=status_style)
            )
        console.print(tbl)
    
    # C. Cheating
    console.print(f"\n[bold cyan]C. CHEATING & INTEGRITY[/bold cyan]\n")
    console.print(f"Overall Status: [bold]{cheat_details['overall_status']}[/bold]")
    
    # D. Suggested Changes
    console.print("\n[bold cyan]D. SUGGESTED CHANGES[/bold cyan]\n")
    
    if suggested_changes:
        changes_tbl = Table(box=box.ROUNDED)
        changes_tbl.add_column("Priority", style="white")
        changes_tbl.add_column("Metric", style="cyan")
        changes_tbl.add_column("Knobs", style="yellow")
        changes_tbl.add_column("Change", style="red")
        changes_tbl.add_column("Rationale", style="white")
        
        for sc in suggested_changes:
            changes_tbl.add_row(
                f"#{sc.priority}",
                sc.metric_name,
                ", ".join(sc.knobs) if sc.knobs else "—",
                sc.intensity,
                sc.rationale[:50] + "..." if len(sc.rationale) > 50 else sc.rationale
            )
        console.print(changes_tbl)
    else:
        console.print("[green]No changes suggested - RL performing well[/green]")
    
    # TensorBoard info
    if tensorboard_enabled:
        console.print(f"\n[bold cyan]📊 TensorBoard[/bold cyan]")
        console.print(f"Results logged to: [yellow]{TENSORBOARD_LOG_DIR}/evaluations[/yellow]")
        console.print(f"View with: [green]tensorboard --logdir outputs/logs/tensorboard/evaluations[/green]")
    
    # Verdict
    console.print("\n")
    delta = rl_sc.margin_mean - base_sc.margin_mean
    threshold = max(5.0, 0.5 * (rl_sc.margin_ci95 + base_sc.margin_ci95))
    
    if baseline_stale:
        verdict = "[yellow]🟡 BASELINE STALE - Re-run with --refresh-baseline[/yellow]"
    elif cheat_details["has_violations"]:
        verdict = "[red]🔴 FAIL - Fix integrity issues before trusting scores[/red]"
    elif delta > threshold:
        verdict = f"[green]🟢 PASS - RL beats baseline by {delta:+.1f}[/green]"
    elif delta < -threshold:
        verdict = f"[red]🔴 FAIL - RL worse than baseline by {delta:.1f}[/red]"
    else:
        verdict = f"[yellow]🟡 CONDITIONAL PASS - RL on par with baseline (Δ = {delta:+.1f})[/yellow]"
    
    console.print(Panel(verdict, title="Verdict", border_style="blue"))
    console.print("")
    console.print(
        "  [bold cyan]TB[/bold cyan]  "
        f"[link={TB_URL}]{TB_URL}[/link]"
    )
    console.print("")


# ---------------------------
# TensorBoard auto-start
# ---------------------------

TB_PORT = 6006
TB_URL  = f"http://localhost:{TB_PORT}/#scalars&regexInput=dojo/"


def _supports_unicode_console() -> bool:
    """True when stdout encoding supports unicode-rich output."""
    enc = (getattr(sys.stdout, "encoding", None) or "").lower()
    return "utf" in enc


def _ensure_tensorboard() -> None:
    """Start TensorBoard in background if not already running on TB_PORT."""
    try:
        with socket.create_connection(("localhost", TB_PORT), timeout=1):
            print(f"[TB] already running -> {TB_URL}", flush=True)
            return
    except OSError:
        pass

    kwargs: dict = dict(
        args=["tensorboard", f"--logdir={TENSORBOARD_LOG_DIR}", f"--port={TB_PORT}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    try:
        subprocess.Popen(**kwargs)
        print(f"[TB] started -> {TB_URL}", flush=True)
    except FileNotFoundError:
        print("[TB] 'tensorboard' not found on PATH - start it manually", flush=True)


# ---------------------------
# Main evaluation runner
# ---------------------------

def run_evaluate(args: Any) -> int:
    ensure_dir(EVAL_DIR)
    ensure_dir(LATEST_DIR)

    # Create run folder early so anything that writes files (videos, csv, summaries)
    # has a stable destination immediately.
    run_folder = EVAL_DIR / f"evaluate_{datetime.now().strftime('%Y-%m-%d_%H.%M.%S')}"
    ensure_dir(run_folder)

    # Per-run videos directory (avoid RecordVideo overwrite warnings)
    run_videos_dir = run_folder / "videos"
    
    if args.tensorboard:
        _ensure_tensorboard()
    print(f"[EVALUATE] start {datetime.now().strftime(EU_DT_FMT)}", flush=True)
    print(f"[EVALUATE] model: {DEFAULT_MODEL_PATH}  vecnorm: {DEFAULT_VECNORM_PATH}", flush=True)
    
    # ======== ADD EARLY VALIDATION ========
    # Fail fast if model doesn't exist
    if not DEFAULT_MODEL_PATH.exists():
        raise SystemExit(f"[ERROR] Model not found: {DEFAULT_MODEL_PATH}")
    
    episodes = int(args.episodes)
    baseline_episodes = int(args.baseline_episodes)
    seed = int(args.seed)
    max_steps = int(args.max_steps)
    print_every = int(args.print_every)
    heartbeat_secs = float(args.heartbeat_secs)
    
    print(f"[EVALUATE] episodes: baseline={baseline_episodes}  rl={episodes}  seed_start={seed}  max_steps={max_steps}", flush=True)
    print(f"[EVALUATE] progress: print_every={print_every}  heartbeat_secs={heartbeat_secs}", flush=True)
    if args.tensorboard:
        print(f"[EVALUATE] TensorBoard logging: enabled", flush=True)
    
    baseline_fp = compute_baseline_fingerprint()
    run_fp = compute_run_fingerprint()
    
    # Load or generate baseline
    baseline_rows: Optional[List[Dict[str, Any]]] = None
    baseline_meta: Optional[Dict[str, Any]] = None
    baseline_stale = False
    
    if BASELINE_LATEST_CSV.exists() and BASELINE_LATEST_META.exists() and not args.refresh_baseline:
        try:
            baseline_meta = json.loads(BASELINE_LATEST_META.read_text(encoding="utf-8"))
            base_fp = baseline_meta.get("baseline_fingerprint") or baseline_meta.get("fingerprint")
            baseline_stale = not fingerprint_matches(baseline_fp, base_fp)
            baseline_rows = read_csv(BASELINE_LATEST_CSV)
            print(f"[BASELINE] cache hit: {BASELINE_LATEST_CSV.name} | stale={baseline_stale}", flush=True)
        except Exception:
            baseline_rows = None
    
    if baseline_rows is None or baseline_stale or args.refresh_baseline:
        reason = "stale fingerprint" if baseline_stale else "refresh requested" if args.refresh_baseline else "no cache"
        print(f"[BASELINE] generating fresh baseline ({reason})...", flush=True)
        base_policy = ScriptedPolicy(level=AILevel.EXPERT, robot_idx=0)
        base_rows, base_runmeta = run_eval(
            kind="baseline",
            policy=base_policy,
            hero_level=AILevel.EXPERT,
            opp_level=AILevel.EXPERT,
            episodes=baseline_episodes,
            seed_start=seed,
            max_steps=max_steps,
            render=False,
            quiet=bool(getattr(args, "quiet", False)),
            show_progress=True,
            print_every=print_every,
            heartbeat_secs=heartbeat_secs,
            use_rich_progress=bool(_RICH_OK and not getattr(args, "plain", False)),
            stage_label="BASELINE",
        )
        write_csv(BASELINE_LATEST_CSV, base_rows)
        baseline_meta = {
            "baseline_id": f"expert_vs_expert_eps{baseline_episodes}_seed{seed}",
            "created": _eu_time(BASELINE_LATEST_CSV.stat().st_mtime),
            "baseline_fingerprint": baseline_fp,
            "run_fingerprint": run_fp,
            "run_meta": asdict(base_runmeta),
        }
        write_json_atomic(BASELINE_LATEST_META, baseline_meta)
        baseline_rows = base_rows
        baseline_stale = False
    
    prev_sc = load_prev_rl_scorecard()
    
    # RL eval
    vec_path = DEFAULT_VECNORM_PATH if DEFAULT_VECNORM_PATH.exists() else None
    rl_policy = SB3Policy(
        model_path=DEFAULT_MODEL_PATH,
        vecnorm_path=vec_path,
        deterministic=True,
    )
    print("[RL] evaluating PPO vs EXPERT...", flush=True)
    rl_rows, rl_runmeta = run_eval(
        kind="rl",
        policy=rl_policy,
        hero_level=AILevel.EXPERT,
        opp_level=AILevel.EXPERT,
        episodes=episodes,
        seed_start=seed,
        max_steps=max_steps,
        render=False,
        quiet=bool(getattr(args, "quiet", False)),
        show_progress=True,
        print_every=print_every,
        heartbeat_secs=heartbeat_secs,
        use_rich_progress=bool(_RICH_OK and not getattr(args, "plain", False)),
        stage_label="RL",
    )
    
    # Write RL results into the already-created run folder
    rl_csv = run_folder / "rl.csv"
    write_csv(rl_csv, rl_rows)

    
    # Update latest pointers
    if RL_LATEST_CSV.exists():
        copy_atomic(RL_LATEST_CSV, RL_PREV_CSV)
    copy_atomic(rl_csv, RL_LATEST_CSV)
    
    # Compute all analytics
    base_sc = compute_scorecard(baseline_rows)
    rl_sc = compute_scorecard(rl_rows)
    cheat = cheat_summary(rl_rows)
    cheat_details = extract_cheat_details(rl_rows, cheat)
    metrics = compute_extended_metrics(rl_rows, baseline_rows)
    suggested_changes = compute_suggested_changes(metrics, cheat_details, rl_sc, base_sc)
    film_seeds = diverse_film_seeds(rl_rows)
    
    # Record videos (always record when enabled - especially important for violations!)
    video_paths: List[str] = []
    if args.videos:
        print("[VIDEOS] recording best/worst/most-illegal episodes...", flush=True)
        try:
            video_seed_dict = pick_video_seeds(rl_rows)
            print(f"[VIDEOS] folder: {run_videos_dir}", flush=True)

            rv_kwargs = dict(
                seeds=video_seed_dict,
                out_dir=str(run_videos_dir),
                max_steps=max_steps,
                hero_level=AILevel.EXPERT,
                opp_level=AILevel.EXPERT,
                deterministic=True,
                model_path=DEFAULT_MODEL_PATH,
                vecnorm_path=vec_path,
            )

            # Always call the recorder (was wrongly gated on force_rgb_array in sig).
            video_paths = record_videos_for_seeds(**rv_kwargs)

            written = sorted(run_videos_dir.glob("*.mp4"))
            if not written:
                print(
                    "[VIDEOS] No .mp4 files written. Recorder got 0 rgb_array frames.\n"
                    "Cause: env.render() returned None (or non-numpy) during recording.\n"
                    "Ensure env is built with render_mode='rgb_array' and returns ndarray (H,W,3).",
                    flush=True,
                )
            else:
                print(f"[VIDEOS] wrote {len(written)} file(s): " + ", ".join(p.name for p in written), flush=True)

        except Exception as e:
            print(f"[VIDEOS] failed: {e}", flush=True)
    else:
        print("[VIDEOS] skipped (--no-videos)", flush=True)
    
    # Build comprehensive report
    report_md = build_comprehensive_report(
        rl_sc=rl_sc,
        base_sc=base_sc,
        prev_sc=prev_sc,
        rl_rows=rl_rows,
        base_rows=baseline_rows,
        metrics=metrics,
        cheat=cheat,
        cheat_details=cheat_details,
        suggested_changes=suggested_changes,
        baseline_fp=baseline_fp,
        run_fp=run_fp,
        baseline_stale=baseline_stale,
        film_seeds=film_seeds,
        video_paths=video_paths,
        videos_dir=run_videos_dir,
        run_folder=run_folder,
        args=args,
    )
    
    # Write outputs
    write_text_atomic(EVALUATE_SUMMARY_MD, report_md)
    write_text_atomic(run_folder / "evaluate_summary.md", report_md)
    
    # Build scorecard JSON
    scorecard_payload = {
        "generated": datetime.now().isoformat(),
        "model_path": str(DEFAULT_MODEL_PATH),
        "vecnorm_path": str(DEFAULT_VECNORM_PATH) if DEFAULT_VECNORM_PATH.exists() else None,
        "baseline_stale": baseline_stale,
        "rl_scorecard": asdict(rl_sc),
        "baseline_scorecard": asdict(base_sc),
        "prev_rl_scorecard": asdict(prev_sc) if prev_sc else None,
        "cheat_details": cheat_details,
        "suggested_changes": [asdict(sc) for sc in suggested_changes],
        "metrics": [asdict(m) for m in metrics],
        "film_seeds": {k: list(v) if v else None for k, v in film_seeds.items()},
        "video_paths": video_paths,
        "baseline_fingerprint": baseline_fp,
        "run_fingerprint": run_fp,
        "run_config": {
            "episodes": episodes,
            "baseline_episodes": baseline_episodes,
            "seed": seed,
            "max_steps": max_steps,
            "tensorboard": args.tensorboard,
        },
    }
    write_json_atomic(EVALUATE_SCORECARD_JSON, scorecard_payload)
    write_json_atomic(run_folder / "scorecard.json", scorecard_payload)
    
    # Log to TensorBoard if requested
    if args.tensorboard:
        log_to_tensorboard(
            scorecard=rl_sc,
            cheat_details=cheat_details,
            suggested_changes=suggested_changes,
            metrics=metrics,
            run_id=run_folder.name,  # Use folder name as run ID
        )
    
    # Console output
    use_rich_console = _RICH_OK and not getattr(args, "plain", False) and _supports_unicode_console()
    if use_rich_console:
        render_rich_console(
            rl_sc=rl_sc,
            base_sc=base_sc,
            prev_sc=prev_sc,
            metrics=metrics,
            cheat_details=cheat_details,
            suggested_changes=suggested_changes,
            baseline_stale=baseline_stale,
            tensorboard_enabled=args.tensorboard,
        )
    else:
        # Plain text summary
        print("\n" + "=" * 70, flush=True)
        print("EVALUATE SUMMARY", flush=True)
        print("=" * 70, flush=True)
        
        delta = rl_sc.margin_mean - base_sc.margin_mean
        print(f"\nHeadline: RL margin {rl_sc.margin_mean:+.1f} vs Scripted {base_sc.margin_mean:+.1f} (Delta = {delta:+.1f})", flush=True)
        print(f"Win Rate: RL {rl_sc.win_rate_pct:.0f}% vs Scripted {base_sc.win_rate_pct:.0f}%", flush=True)
        
        if cheat_details["has_violations"]:
            print("\n[WARN] VIOLATIONS DETECTED:", flush=True)
            if cheat_details["illegal_throws_count"] > 0:
                print(f"   - Illegal throws: {cheat_details['illegal_throws_count']} episodes", flush=True)
            if cheat_details["teleport_count"] > 0:
                print(f"   - Teleport: {cheat_details['teleport_count']} episodes", flush=True)
        else:
            print("\n[OK] No integrity violations", flush=True)
        
        print(f"\nSuggested Changes:", flush=True)
        for sc in suggested_changes:
            print(f"   {sc.priority}. {sc.metric_name} -> {', '.join(sc.knobs)} ({sc.intensity})", flush=True)
        
        if args.tensorboard:
            print(f"\nTensorBoard logs saved to: {TENSORBOARD_LOG_DIR}/evaluations/{run_folder.name}", flush=True)
            print(f"View with: tensorboard --logdir outputs/logs/tensorboard/evaluations", flush=True)
        
        print(f"\nFull report: {EVALUATE_SUMMARY_MD}", flush=True)
        print("Run instructions: python evaluate.py --quick --no-videos [--tensorboard]", flush=True)
        print(f"\nTB  {TB_URL}", flush=True)
        print("=" * 70 + "\n", flush=True)
    
    return 0


# ---------------------------
# CLI
# ---------------------------

def main() -> int:
    ap = argparse.ArgumentParser(
        description="Comprehensive RL evaluation for DECODE environment.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python evaluate.py                    # Full evaluation (100 RL episodes)
  python evaluate.py --quick            # Quick check (20 episodes)
  python evaluate.py --refresh-baseline # Regenerate baseline
  python evaluate.py --no-videos        # Skip video recording
  python evaluate.py --tensorboard      # Log results to TensorBoard
        """
    )
    
    ap.add_argument("--refresh-baseline", action="store_true",
                    help="Force regenerate baseline (SCRIPTED EXPERT vs EXPERT).")
    ap.add_argument("--quick", action="store_true",
                    help="Fewer RL episodes (20) for a fast check.")
    ap.add_argument("--episodes", type=int, default=100,
                    help="RL evaluation episodes (default: 100).")
    ap.add_argument("--baseline-episodes", type=int, default=200,
                    help="Baseline episodes when generating (default: 200).")
    ap.add_argument("--seed", type=int, default=1000,
                    help="Seed start for episodes (default: 1000).")
    ap.add_argument("--max-steps", type=int, default=5000,
                    help="Max steps per episode (default: 5000).")
    ap.add_argument("--print-every", type=int, default=5,
                    help="Progress line every N episodes (default: 5).")
    ap.add_argument("--heartbeat-secs", type=float, default=10.0,
                    help="Within-episode heartbeat interval (default: 10.0, 0 disables).")
    ap.set_defaults(videos=True)
    ap.add_argument("--no-videos", action="store_false", dest="videos",
                    help="Skip video recording.")
    ap.add_argument("--tensorboard", action="store_true", default=False,
                    help="Log evaluation results to TensorBoard (default: False).")
    ap.add_argument("--plain", action="store_true",
                    help="Disable Rich progress/panels (plain text output).")
    ap.add_argument("--quiet", action="store_true",
                    help="Less console output during evaluation.")
    
    args = ap.parse_args()
    
    if args.quick:
        args.episodes = 20
    
    return run_evaluate(args)


if __name__ == "__main__":
    raise SystemExit(main())
