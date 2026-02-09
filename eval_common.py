"""
eval_common.py - Common evaluation utilities

This module re-exports all evaluation functions, classes, and constants
from eval_decode.py to provide a stable import interface for evaluation
scripts like evaluate.py.

This is the single dependency for standalone evaluation scripts.
"""

from eval_decode import (
    # Constants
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
    _RICH_OK,

    # Utility functions
    _eu_time,
    _col_f,
    _rate_from_bool,
    ensure_dir,
    copy_atomic,
    write_text_atomic,
    write_json_atomic,
    mean_ci95,
    read_csv,
    write_csv,

    # Fingerprinting
    compute_baseline_fingerprint,
    compute_run_fingerprint,
    fingerprint_matches,

    # Video recording
    pick_video_seeds,
    record_videos_for_seeds,
    diverse_film_seeds,

    # Evaluation
    run_eval,
    compute_scorecard,
    load_prev_rl_scorecard,

    # Analysis
    cheat_summary,
    drivers_top3,
    recommendation_tree,

    # Classes and types
    AILevel,
    ScriptedPolicy,
    SB3Policy,
    Scorecard,
    RunMeta,
)

__all__ = [
    # Constants
    "BASELINE_LATEST_CSV",
    "BASELINE_LATEST_META",
    "DEFAULT_MODEL_PATH",
    "DEFAULT_VECNORM_PATH",
    "EVAL_DIR",
    "EU_DT_FMT",
    "LATEST_DIR",
    "MODELS_DIR",
    "RL_LATEST_CSV",
    "RL_PREV_CSV",
    "_RICH_OK",

    # Utility functions
    "_eu_time",
    "_col_f",
    "_rate_from_bool",
    "ensure_dir",
    "copy_atomic",
    "write_text_atomic",
    "write_json_atomic",
    "mean_ci95",
    "read_csv",
    "write_csv",

    # Fingerprinting
    "compute_baseline_fingerprint",
    "compute_run_fingerprint",
    "fingerprint_matches",

    # Video recording
    "pick_video_seeds",
    "record_videos_for_seeds",
    "diverse_film_seeds",

    # Evaluation
    "run_eval",
    "compute_scorecard",
    "load_prev_rl_scorecard",

    # Analysis
    "cheat_summary",
    "drivers_top3",
    "recommendation_tree",

    # Classes and types
    "AILevel",
    "ScriptedPolicy",
    "SB3Policy",
    "Scorecard",
    "RunMeta",
]
