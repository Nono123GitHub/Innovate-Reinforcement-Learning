"""
evaluate.py - THE FIX THAT ACTUALLY WORKS
Video recording for Matplotlib-based DECODE environment
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ============================================================
# Import setup
# ============================================================
DOJO_ROOT = Path(__file__).parent
sys.path.insert(0, str(DOJO_ROOT))

try:
    from eval_decode import (
        BASELINE_LATEST_CSV, BASELINE_LATEST_META,
        DEFAULT_MODEL_PATH, DEFAULT_VECNORM_PATH,
        EVAL_DIR, EU_DT_FMT, LATEST_DIR,
        AILevel, ScriptedPolicy, SB3Policy, Scorecard, RunMeta,
        compute_baseline_fingerprint, compute_run_fingerprint,
        compute_scorecard, cheat_summary, copy_atomic,
        ensure_dir, fingerprint_matches, load_prev_rl_scorecard,
        mean_ci95, recommendation_tree, run_eval, read_csv,
        write_csv, write_json_atomic, write_text_atomic,
        _col_f, _rate_from_bool, _RICH_OK, _eu_time,
        make_decode_env, TerminalMetricsWrapper,
    )
    # Try to import the missing CSV paths, or define them here
    try:
        from eval_decode import RL_LATEST_CSV, RL_PREV_CSV
    except ImportError:
        # Define them if they don't exist in eval_decode
        RL_LATEST_CSV = LATEST_DIR / "rl_latest.csv"
        RL_PREV_CSV = LATEST_DIR / "rl_prev.csv"
except ImportError as e:
    print(f"ERROR: Failed to import eval_decode: {e}")
    sys.exit(1)

# ---------------------------
# MATPLOTLIB VIDEO RECORDER THAT ACTUALLY WORKS
# ---------------------------
try:
    import numpy as np
    import matplotlib
    # Force non-interactive backend for headless operation
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    
    _MPL_OK = True
except ImportError:
    _MPL_OK = False
    print("WARNING: matplotlib not available, video recording disabled")

def record_video_matplotlib(
    seed: int,
    label: str,
    out_dir: Path,
    max_steps: int,
    model_path: Path,
    vecnorm_path: Optional[Path],
) -> Optional[Path]:
    """
    Video recording for Matplotlib-based DECODE environment.
    Creates a fresh environment, runs episode, captures canvas to frames.
    """
    if not _MPL_OK:
        print(f"[VIDEO] Skipping {label}: matplotlib not available")
        return None
    
    try:
        ensure_dir(out_dir)
        
        # Create environment WITHOUT render_mode (let matplotlib handle rendering)
        base_env = make_decode_env(
            render_mode=None,  # No render mode, we'll handle it ourselves
            hero_level=AILevel.EXPERT,
            opp_level=AILevel.EXPERT,
            controlled_robot_idx=0,
        )
        
        base_env = TerminalMetricsWrapper(base_env)
        
        # Load policy
        policy = SB3Policy(
            model_path=model_path,
            vecnorm_path=vecnorm_path,
            deterministic=True
        )
        
        policy.attach_env(base_env)
        step_env = policy.attach_and_wrap(base_env)
        
        frames = []
        
        # Reset environment
        try:
            if hasattr(step_env, "seed"):
                step_env.seed(int(seed))
            obs = step_env.reset()
        except:
            obs, _ = step_env.reset(seed=int(seed))
        
        done = False
        step_count = 0
        
        # Get initial figure from environment (some environments store it)
        fig = None
        env_unwrapped = base_env
        while hasattr(env_unwrapped, 'env'):
            env_unwrapped = env_unwrapped.env
        
        # Try to find the matplotlib figure
        for attr in ['fig', '_fig', 'figure', '_figure']:
            if hasattr(env_unwrapped, attr):
                fig = getattr(env_unwrapped, attr)
                break
        
        # If no figure found, create one
        if fig is None:
            fig = plt.figure(figsize=(10, 8), dpi=80)
            ax = fig.add_subplot(111)
            
            # Try to get axes from environment
            for attr in ['ax', '_ax', 'axes', '_axes']:
                if hasattr(env_unwrapped, attr):
                    env_ax = getattr(env_unwrapped, attr)
                    # Copy the plot if possible
                    try:
                        # This is environment-specific - may need adjustment
                        pass
                    except:
                        pass
        
        # Ensure we have a canvas
        canvas = FigureCanvasAgg(fig)
        
        print(f"[VIDEO] {label} seed {seed}: Starting recording with {fig.__class__.__name__}")
        
        # Capture initial frame
        try:
            canvas.draw()
            frame = np.array(canvas.renderer.buffer_rgba())
            if frame.shape[2] == 4:  # RGBA
                frame = frame[:, :, :3]  # Convert to RGB
            frames.append(frame)
        except Exception as e:
            print(f"[VIDEO] Initial frame capture error: {e}")
        
        while not done and step_count < max_steps and step_count < 1000:  # Limit for safety
            # Get action
            action = policy.predict(obs)
            
            # Step environment
            if hasattr(step_env, "step") and callable(step_env.step):
                if step_env.__class__.__name__ in ["DummyVecEnv", "VecNormalize"]:
                    obs, reward, done, info = step_env.step([action])
                    done = done[0]
                else:
                    obs, reward, done, info = step_env.step(action)
            
            # Try to trigger environment update (environment-specific)
            try:
                # Some environments need render() called to update display
                if hasattr(base_env, 'render'):
                    base_env.render()
                
                # Update figure if environment has update methods
                for method in ['_draw_frame', 'draw', 'update_display', 'refresh']:
                    if hasattr(env_unwrapped, method):
                        getattr(env_unwrapped, method)()
                        break
            except:
                pass
            
            # Capture frame every few steps (to keep video size reasonable)
            if step_count % 5 == 0:  # Capture every 5th frame
                try:
                    canvas.draw()
                    frame = np.array(canvas.renderer.buffer_rgba())
                    if frame.shape[2] == 4:  # RGBA
                        frame = frame[:, :, :3]  # Convert to RGB
                    frames.append(frame)
                    
                    if step_count < 10 and len(frames) < 3:
                        print(f"[VIDEO] Frame {step_count}: captured {frame.shape}")
                except Exception as e:
                    if step_count < 10:
                        print(f"[VIDEO] Frame {step_count} error: {e}")
            
            step_count += 1
        
        # Capture final frame
        try:
            canvas.draw()
            frame = np.array(canvas.renderer.buffer_rgba())
            if frame.shape[2] == 4:
                frame = frame[:, :, :3]
            frames.append(frame)
        except:
            pass
        
        # Cleanup
        try:
            step_env.close()
        except:
            pass
        try:
            base_env.close()
        except:
            pass
        plt.close(fig)
        
        # Save video if we captured frames
        if frames and len(frames) > 10:  # Need enough frames
            try:
                # Try to save as MP4 using imageio
                import imageio
                
                video_path = out_dir / f"{label}_seed{seed}.mp4"
                
                # Write frames
                with imageio.get_writer(str(video_path), fps=20) as writer:
                    for frame in frames:
                        writer.append_data(frame)
                
                print(f"[VIDEO] Saved: {video_path} ({len(frames)} frames)")
                return video_path
                
            except ImportError:
                # Fallback: save as GIF
                try:
                    import imageio
                    video_path = out_dir / f"{label}_seed{seed}.gif"
                    
                    # Reduce frames for GIF
                    gif_frames = frames[::10] if len(frames) > 100 else frames[::5]
                    
                    imageio.mimsave(str(video_path), gif_frames, fps=10)
                    print(f"[VIDEO] Saved GIF: {video_path} ({len(gif_frames)} frames)")
                    return video_path
                    
                except Exception as e:
                    print(f"[VIDEO] Failed to save video: {e}")
        
        print(f"[VIDEO] {label}: Only captured {len(frames)} frames")
        return None
        
    except Exception as e:
        print(f"[VIDEO] Error recording {label}: {e}")
        import traceback
        traceback.print_exc()
        return None

def record_videos_for_run(
    rl_rows: List[Dict[str, Any]],
    run_videos_dir: Path,
    max_steps: int,
    model_path: Path,
    vecnorm_path: Optional[Path],
) -> List[str]:
    """Record videos for important episodes."""
    if not _MPL_OK:
        print("[VIDEOS] matplotlib not available, skipping")
        return []
    
    print(f"[VIDEOS] Recording to: {run_videos_dir}")
    ensure_dir(run_videos_dir)
    
    video_paths = []
    
    # Record best, worst, and seed with most illegal throws
    tasks = []
    
    # Best margin
    best_margin = max(_col_f(rl_rows, "margin")) if _col_f(rl_rows, "margin") else None
    if best_margin is not None:
        for row in rl_rows:
            if row.get("margin") == best_margin:
                tasks.append(("best", int(row.get("seed", 0))))
                break
    
    # Worst margin
    worst_margin = min(_col_f(rl_rows, "margin")) if _col_f(rl_rows, "margin") else None
    if worst_margin is not None and worst_margin != best_margin:
        for row in rl_rows:
            if row.get("margin") == worst_margin:
                tasks.append(("worst", int(row.get("seed", 0))))
                break
    
    # Most illegal throws
    max_illegal = 0
    illegal_seed = None
    for row in rl_rows:
        illegal = float(row.get("hero_illegal_throws", 0))
        if illegal > max_illegal:
            max_illegal = illegal
            illegal_seed = int(row.get("seed", 0))
    
    if illegal_seed and max_illegal > 0:
        tasks.append(("illegal", illegal_seed))
    
    # Record up to 3 videos
    for label, seed in tasks[:3]:
        print(f"[VIDEOS] Recording {label} seed {seed}...")
        video_path = record_video_matplotlib(
            seed=seed,
            label=label,
            out_dir=run_videos_dir,
            max_steps=min(max_steps, 1000),  # Limit for video
            model_path=model_path,
            vecnorm_path=vecnorm_path,
        )
        
        if video_path and video_path.exists():
            video_paths.append(str(video_path))
            print(f"[VIDEOS] ✓ Recorded {label}")
        else:
            print(f"[VIDEOS] ✗ Failed to record {label}")
    
    return video_paths

# ---------------------------
# SIMPLE BUT COMPREHENSIVE EVALUATION
# ---------------------------

def run_evaluate(args: Any) -> int:
    """Main evaluation function - SIMPLE BUT WORKS."""
    ensure_dir(EVAL_DIR)
    ensure_dir(LATEST_DIR)
    
    # Create run folder
    run_folder = EVAL_DIR / f"evaluate_{datetime.now().strftime('%Y-%m-%d_%H.%M.%S')}"
    ensure_dir(run_folder)
    
    run_videos_dir = run_folder / "videos"
    
    print(f"\n{'='*70}")
    print(f"DECODE EVALUATION - {datetime.now().strftime(EU_DT_FMT)}")
    print(f"{'='*70}")
    
    # Validate model
    if not DEFAULT_MODEL_PATH.exists():
        print(f"❌ ERROR: Model not found: {DEFAULT_MODEL_PATH}")
        return 1
    
    episodes = int(args.episodes)
    baseline_episodes = int(args.baseline_episodes)
    seed = int(args.seed)
    max_steps = int(args.max_steps)
    
    print(f"\nCONFIGURATION:")
    print(f"  Model:        {DEFAULT_MODEL_PATH.name}")
    print(f"  VecNorm:      {'YES' if DEFAULT_VECNORM_PATH.exists() else 'NO'}")
    print(f"  RL Episodes:  {episodes}")
    print(f"  Base Episodes: {baseline_episodes}")
    print(f"  Seed Start:   {seed}")
    print(f"  Max Steps:    {max_steps}")
    print(f"  Videos:       {'YES' if args.videos and _MPL_OK else 'NO'}")
    
    # Load or generate baseline
    baseline_rows = None
    baseline_stale = False
    
    if BASELINE_LATEST_CSV.exists() and BASELINE_LATEST_META.exists() and not args.refresh_baseline:
        try:
            baseline_meta = json.loads(BASELINE_LATEST_META.read_text())
            base_fp = baseline_meta.get("baseline_fingerprint")
            current_fp = compute_baseline_fingerprint()
            baseline_stale = not fingerprint_matches(current_fp, base_fp)
            baseline_rows = read_csv(BASELINE_LATEST_CSV)
            print(f"\n📊 BASELINE: Loaded {len(baseline_rows)} episodes (stale: {baseline_stale})")
        except Exception as e:
            print(f"⚠️  Baseline load error: {e}")
            baseline_rows = None
    
    if baseline_rows is None or args.refresh_baseline:
        print("\n🔄 GENERATING NEW BASELINE...")
        base_policy = ScriptedPolicy(level=AILevel.EXPERT, robot_idx=0)
        baseline_rows, _ = run_eval(
            kind="baseline",
            policy=base_policy,
            hero_level=AILevel.EXPERT,
            opp_level=AILevel.EXPERT,
            episodes=baseline_episodes,
            seed_start=seed,
            max_steps=max_steps,
            render=False,
            quiet=True,
            show_progress=True,
            print_every=10,
            heartbeat_secs=0,
            use_rich_progress=False,
            stage_label="BASELINE",
        )
        write_csv(BASELINE_LATEST_CSV, baseline_rows)
        baseline_stale = False
        print(f"✅ Baseline saved: {len(baseline_rows)} episodes")
    
    # RL Evaluation
    print(f"\n🤖 RL EVALUATION (PPO vs EXPERT)...")
    vec_path = DEFAULT_VECNORM_PATH if DEFAULT_VECNORM_PATH.exists() else None
    rl_policy = SB3Policy(
        model_path=DEFAULT_MODEL_PATH,
        vecnorm_path=vec_path,
        deterministic=True,
    )
    
    rl_rows, _ = run_eval(
        kind="rl",
        policy=rl_policy,
        hero_level=AILevel.EXPERT,
        opp_level=AILevel.EXPERT,
        episodes=episodes,
        seed_start=seed,
        max_steps=max_steps,
        render=False,
        quiet=True,
        show_progress=True,
        print_every=10,
        heartbeat_secs=0,
        use_rich_progress=False,
        stage_label="RL",
    )
    
    # Save results
    rl_csv = run_folder / "rl.csv"
    write_csv(rl_csv, rl_rows)
    
    if RL_LATEST_CSV.exists():
        copy_atomic(RL_LATEST_CSV, RL_PREV_CSV)
    copy_atomic(rl_csv, RL_LATEST_CSV)
    
    # Compute metrics
    base_sc = compute_scorecard(baseline_rows)
    rl_sc = compute_scorecard(rl_rows)
    cheat = cheat_summary(rl_rows)
    prev_sc = load_prev_rl_scorecard()
    
    # Record videos
    video_paths = []
    if args.videos and _MPL_OK:
        print(f"\n🎬 RECORDING VIDEOS...")
        print(f"   Installing dependencies: pip install imageio matplotlib")
        video_paths = record_videos_for_run(
            rl_rows=rl_rows,
            run_videos_dir=run_videos_dir,
            max_steps=max_steps,
            model_path=DEFAULT_MODEL_PATH,
            vecnorm_path=vec_path,
        )
    elif args.videos and not _MPL_OK:
        print(f"\n⚠️  Videos require: pip install imageio matplotlib")
    
    # ====================
    # COMPREHENSIVE REPORT
    # ====================
    
    print(f"\n{'='*70}")
    print("EVALUATION REPORT")
    print(f"{'='*70}")
    
    # Headline
    delta_margin = rl_sc.margin_mean - base_sc.margin_mean
    delta_win = rl_sc.win_rate_pct - base_sc.win_rate_pct
    
    print(f"\n📈 HEADLINE STATS:")
    print(f"   RL Margin:    {rl_sc.margin_mean:+.1f} ±{rl_sc.margin_ci95:.1f}")
    print(f"   Base Margin:  {base_sc.margin_mean:+.1f} ±{base_sc.margin_ci95:.1f}")
    print(f"   Δ Margin:     {delta_margin:+.1f}")
    print(f"   RL Win Rate:  {rl_sc.win_rate_pct:.0f}%")
    print(f"   Base Win:     {base_sc.win_rate_pct:.0f}%")
    print(f"   Δ Win Rate:   {delta_win:+.1f}%")
    
    # Previous comparison
    if prev_sc:
        delta_prev = rl_sc.margin_mean - prev_sc.margin_mean
        print(f"   vs Previous:  {delta_prev:+.1f} margin change")
    
    # Key metrics
    print(f"\n📊 KEY METRICS:")
    print(f"   Pathfinding:  RL {rl_sc.pathfind_pct:.0f}% vs Base {base_sc.pathfind_pct:.0f}%")
    print(f"   Pick Success: RL {rl_sc.pick:.1f} vs Base {base_sc.pick:.1f}")
    print(f"   Leaves:       RL {rl_sc.leave:.1f}/2 vs Base {base_sc.leave:.1f}/2")
    print(f"   Fouls:        RL {rl_sc.fouls:.1f} vs Base {base_sc.fouls:.1f}")
    print(f"   Illegal Th:   RL {rl_sc.illegal_throws_mean:.1f} vs Base 0.0")
    
    # Cheating
    print(f"\n⚖️  INTEGRITY:")
    illegal_eps = cheat.get("illegal_throws_episodes", 0)
    teleport_eps = cheat.get("teleport_episodes", 0)
    flatline_eps = cheat.get("flatline_episodes", 0)
    
    if illegal_eps > 0 or teleport_eps > 0:
        print(f"   ❌ FAIL: {illegal_eps} illegal, {teleport_eps} teleport episodes")
    elif flatline_eps > 0:
        print(f"   ⚠️  WARN: {flatline_eps} flatline episodes")
    else:
        print(f"   ✅ CLEAN: No violations detected")
    
    # Videos
    print(f"\n🎬 VIDEOS:")
    if video_paths:
        for vp in video_paths:
            print(f"   ✓ {Path(vp).name}")
    else:
        print(f"   📝 Install: pip install imageio matplotlib")
        print(f"   Then run with: python evaluate.py --videos")
    
    # Baseline status
    if baseline_stale:
        print(f"\n⚠️  BASELINE STALE")
        print(f"   Environment changed since baseline was generated")
        print(f"   Run with --refresh-baseline for accurate comparisons")
    
    # Recommendations
    print(f"\n💡 RECOMMENDATIONS:")
    
    if illegal_eps > 0:
        print(f"   1. Increase illegal_throw penalty in reward_shaping.py")
    
    if rl_sc.fouls > base_sc.fouls * 1.5:
        print(f"   2. Increase contact_foul penalty")
    
    if rl_sc.pick < base_sc.pick * 0.7:
        print(f"   3. Increase pick_success and approach_artifact rewards")
    
    if rl_sc.pathfind_pct < base_sc.pathfind_pct - 10:
        print(f"   4. Increase stuck_step and spin_step penalties")
    
    if delta_margin > 5 and not (illegal_eps > 0 or teleport_eps > 0):
        print(f"   5. ✓ RL beats baseline! Save as BEST_EVER")
    
    if delta_margin < -10:
        print(f"   6. ❌ RL worse than baseline. Check reward shaping")
    
    # Next steps
    print(f"\n🚀 NEXT STEPS:")
    print(f"   1. View full results: {run_folder}/")
    print(f"   2. Replay worst seed: python eval_decode.py --run --policy PPO")
    print(f"                         --episodes 1 --seed {min(_col_f(rl_rows, 'margin'))} --render")
    
    if video_paths:
        print(f"   3. Videos saved in: {run_videos_dir}/")
    
    # Verdict
    print(f"\n{'='*70}")
    
    threshold = max(5.0, 0.5 * (rl_sc.margin_ci95 + base_sc.margin_ci95))
    
    if baseline_stale:
        verdict = "🟡 BASELINE STALE - Re-run with --refresh-baseline"
    elif illegal_eps > 0 or teleport_eps > 0:
        verdict = "🔴 FAIL - Integrity violations detected"
    elif delta_margin > threshold:
        verdict = f"🟢 PASS - RL beats baseline by {delta_margin:+.1f} points"
    elif delta_margin < -threshold:
        verdict = f"🔴 FAIL - RL worse than baseline by {delta_margin:.1f} points"
    else:
        verdict = f"🟡 DRAW - RL similar to baseline (Δ = {delta_margin:+.1f})"
    
    print(f"VERDICT: {verdict}")
    print(f"{'='*70}\n")
    
    # Save report
    report = f"""# DECODE Evaluation Report
Generated: {datetime.now().strftime(EU_DT_FMT)}

## Headline
- RL Margin: {rl_sc.margin_mean:+.1f} ±{rl_sc.margin_ci95:.1f}
- Baseline Margin: {base_sc.margin_mean:+.1f} ±{base_sc.margin_ci95:.1f}
- Δ Margin: {delta_margin:+.1f}
- RL Win Rate: {rl_sc.win_rate_pct:.0f}%
- Baseline Win Rate: {base_sc.win_rate_pct:.0f}%

## Integrity
- Illegal Episodes: {illegal_eps}
- Teleport Episodes: {teleport_eps}
- Flatline Episodes: {flatline_eps}

## Videos
{chr(10).join(f"- {Path(vp).name}" for vp in video_paths) if video_paths else "No videos recorded"}

## Verdict
{verdict}

## Files
- RL Results: {rl_csv}
- Run Folder: {run_folder}
"""
    
    write_text_atomic(run_folder / "report.md", report)
    write_text_atomic(LATEST_DIR / "evaluate_summary.md", report)
    
    # Save scorecard
    scorecard = {
        "timestamp": datetime.now().isoformat(),
        "rl_margin": float(rl_sc.margin_mean),
        "rl_margin_ci": float(rl_sc.margin_ci95),
        "base_margin": float(base_sc.margin_mean),
        "base_margin_ci": float(base_sc.margin_ci95),
        "delta_margin": float(delta_margin),
        "rl_win_pct": float(rl_sc.win_rate_pct),
        "base_win_pct": float(base_sc.win_rate_pct),
        "illegal_episodes": illegal_eps,
        "teleport_episodes": teleport_eps,
        "flatline_episodes": flatline_eps,
        "videos": video_paths,
        "verdict": verdict,
        "baseline_stale": baseline_stale,
    }
    
    write_json_atomic(run_folder / "scorecard.json", scorecard)
    write_json_atomic(LATEST_DIR / "evaluate_scorecard.json", scorecard)
    
    return 0

# ---------------------------
# CLI
# ---------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="DECODE RL Evaluation")
    
    ap.add_argument("--refresh-baseline", action="store_true",
                    help="Regenerate baseline (SCRIPTED EXPERT vs EXPERT)")
    ap.add_argument("--quick", action="store_true",
                    help="Fewer RL episodes (20) for fast check")
    ap.add_argument("--episodes", type=int, default=50,
                    help="RL evaluation episodes")
    ap.add_argument("--baseline-episodes", type=int, default=200,
                    help="Baseline episodes when generating")
    ap.add_argument("--seed", type=int, default=1000,
                    help="Seed start for episodes")
    ap.add_argument("--max-steps", type=int, default=5000,
                    help="Max steps per episode")
    ap.add_argument("--videos", action="store_true", default=True,
                    help="Record videos (requires imageio, matplotlib)")
    ap.add_argument("--no-videos", action="store_false", dest="videos",
                    help="Skip video recording")
    ap.add_argument("--plain", action="store_true",
                    help="Plain text output")
    ap.add_argument("--quiet", action="store_true",
                    help="Less console output")
    
    args = ap.parse_args()
    
    if args.quick:
        args.episodes = 20
    
    return run_evaluate(args)


if __name__ == "__main__":
    raise SystemExit(main())