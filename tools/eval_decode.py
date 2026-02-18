"""
tools/eval_decode.py

Integrated evaluation loop for RobotZoo / DECODE:
- Canonical baseline: SCRIPTED(EXPERT) vs EXPERT (cached)
- RL evaluation: PPO vs EXPERT (default: deterministic + VecNormalize)
- Compare RL vs baseline AND RL vs previous RL run
- Cheat/exploit checks:
  * illegal throws / fouls
  * teleport/clipping (per-step displacement exceeds physical bound)
  * action flatlining during AUTO only (same action for long window + no movement + no score change)
- Fingerprinting: baseline cache ignores RewardWeights; run fingerprint includes RewardWeights + code hashes
- Driver analysis (top-3) + efficiency ratios (conversion, collisions-per-meter)
  * conversion now uses hero-only launch points / hero pickups
- Film room: 3 diverse seeds (worst margin, worst discipline, worst navigation)
- Optional Rich dashboard output (falls back to plain text if Rich not installed)
- Writes: rl.csv, report.md, scorecard.json, fingerprints.json, history.csv, videos/ + _latest pointers; optional TensorBoard logs
- Auto-versioning: copies model artifacts to outputs/models/BEST_EVER if RL beats baseline and passes checks

Run:
  python tools/eval_decode.py --loop

Other useful:
  python tools/eval_decode.py --run --policy PPO --episodes 50 --seed 1000 --opp EXPERT --deterministic
  python tools/eval_decode.py --run --policy SCRIPTED --episodes 200 --seed 1000 --hero EXPERT --opp EXPERT
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import os
import shutil
import statistics
import sys
import time
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# Ensure Dojo root is importable when running as: python tools/eval_decode.py
DOJO_ROOT = Path(__file__).resolve().parent.parent
if str(DOJO_ROOT) not in sys.path:
    sys.path.insert(0, str(DOJO_ROOT))

from src.engines.robotzoo_3_7 import AILevel, Alliance, make_decode_env
from src.decode_types import GamePeriod


# ---------------------------
# Optional Rich dashboard
# ---------------------------

try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.text import Text
    from rich.box import SIMPLE_HEAVY
    _RICH_OK = True
except Exception:
    _RICH_OK = False

# ---------------------------
# Optional TensorBoard
# ---------------------------

try:
    # Prefer PyTorch's bundled TensorBoard writer if available
    from torch.utils.tensorboard import SummaryWriter  # type: ignore
    _TB_OK = True
except Exception:  # pragma: no cover
    try:
        # Fallback for environments that use tensorboardX
        from tensorboardX import SummaryWriter  # type: ignore
        _TB_OK = True
    except Exception:
        SummaryWriter = None  # type: ignore
        _TB_OK = False


# ---------------------------
# Paths / constants
# ---------------------------

DOJO_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = DOJO_ROOT / "outputs"
MODELS_DIR = OUTPUTS_DIR / "models"
EVAL_DIR = OUTPUTS_DIR / "eval"
LATEST_DIR = EVAL_DIR / "_latest"


TENSORBOARD_DIR = OUTPUTS_DIR / "tensorboard" / "eval"
HISTORY_CSV = EVAL_DIR / "history.csv"

DEFAULT_MODEL_PATH = MODELS_DIR / "decode_ppo.zip"
DEFAULT_VECNORM_PATH = MODELS_DIR / "vec_normalize.pkl"

BASELINE_LATEST_CSV = LATEST_DIR / "baseline_expert_vs_expert.csv"
BASELINE_LATEST_META = LATEST_DIR / "baseline_expert_vs_expert_meta.json"

RL_LATEST_CSV = LATEST_DIR / "rl_latest.csv"
RL_PREV_CSV = LATEST_DIR / "rl_prev.csv"
REPORT_LATEST_MD = LATEST_DIR / "report_latest.md"

BEST_EVER_DIR = MODELS_DIR / "BEST_EVER"
BEST_EVER_META = BEST_EVER_DIR / "best_ever.json"

EU_DT_FMT = "%d/%m/%Y %H:%M"


# ---------------------------
# Small utilities
# ---------------------------

def _eu_time(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime(EU_DT_FMT)


def _ts_folder() -> str:
    # filesystem-safe "EU-ish": YYYY-MM-DD_HH.MM.SS
    return datetime.now().strftime("%Y-%m-%d_%H.%M.%S")


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _find_module_file(module_name: str) -> Optional[Path]:
    try:
        mod = __import__(module_name, fromlist=["__file__"])
        fp = getattr(mod, "__file__", None)
        return Path(fp).resolve() if fp else None
    except Exception:
        return None


def _hash_class_node(path: Path, class_name: str) -> Optional[str]:
    try:
        tree = ast.parse(_read_text(path))
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                dumped = ast.dump(node, include_attributes=False)
                return _sha256_bytes(dumped.encode("utf-8"))
        return None
    except Exception:
        return None


def _safe_getattr(obj: Any, name: str, default: Any = None) -> Any:
    try:
        return getattr(obj, name)
    except Exception:
        return default


def _enum_name(x: Any) -> Any:
    return getattr(x, "name", x)


def _to_py_scalar(v: Any) -> Any:
    if isinstance(v, (np.integer, np.floating, np.bool_)):
        return v.item()
    return v


def flatten_dict(d: Any, prefix: str = "", sep: str = ".") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if d is None:
        return out

    if is_dataclass(d):
        d = asdict(d)

    if isinstance(d, dict):
        for k, v in d.items():
            k_str = str(k)
            key = f"{prefix}{sep}{k_str}" if prefix else k_str
            out.update(flatten_dict(v, key, sep=sep))
        return out

    if isinstance(d, (list, tuple)):
        out[f"{prefix}{sep}len" if prefix else "len"] = len(d)
        for i, v in enumerate(d[:5]):
            key = f"{prefix}{sep}{i}" if prefix else str(i)
            out.update(flatten_dict(v, key, sep=sep))
        return out

    if isinstance(d, (int, float, bool, str)) or d is None:
        out[prefix or "value"] = d
        return out

    if isinstance(d, (np.integer, np.floating, np.bool_)):
        out[prefix or "value"] = d.item()
        return out

    name = getattr(d, "name", None)
    if name is not None:
        out[prefix or "value"] = name
        return out

    out[prefix or "value"] = str(d)
    return out


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def ensure_parent(path: Path) -> None:
    ensure_dir(path.parent)


def copy_atomic(src: Path, dst: Path) -> None:
    ensure_parent(dst)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def write_text_atomic(dst: Path, text: str) -> None:
    ensure_parent(dst)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, dst)


def write_json_atomic(dst: Path, payload: Any) -> None:
    write_text_atomic(dst, json.dumps(payload, indent=2, sort_keys=True))

# ---------------------------
# TensorBoard + history + video helpers (loop mode)
# ---------------------------

def _reward_weights_snapshot() -> Tuple[Dict[str, Any], str]:
    """Best-effort RewardWeights snapshot + a stable sha256."""
    try:
        from src.reward_shaping import RewardWeights  # type: ignore
        w = RewardWeights()
        if is_dataclass(w):
            d = asdict(w)
        else:
            d = dict(getattr(w, "__dict__", {}) or {})
        blob = json.dumps(d, sort_keys=True, default=str).encode("utf-8")
        return d, _sha256_bytes(blob)
    except Exception:
        return {}, ""


def _maybe_init_tensorboard(*, enable: bool, run_folder: Path, run_id: str) -> Optional[Any]:
    """Create a TensorBoard SummaryWriter for this run, if enabled and available."""
    if not enable:
        return None
    if not _TB_OK or SummaryWriter is None:
        print("[TB] TensorBoard disabled (SummaryWriter not available).", flush=True)
        return None
    try:
        tb_dir = TENSORBOARD_DIR / run_id
        ensure_dir(tb_dir)
        writer = SummaryWriter(log_dir=str(tb_dir))
        try:
            write_text_atomic(run_folder / "tensorboard_dir.txt", str(tb_dir))
        except Exception:
            pass
        return writer
    except Exception as e:
        print(f"[TB] Failed to initialize TensorBoard: {e}", flush=True)
        return None


def _tb_log_run(
    writer: Any,
    *,
    step: int,
    rl_sc: "Scorecard",
    base_sc: "Scorecard",
    cheat: Dict[str, Any],
    reward_weights_sha256: str,
) -> None:
    """Log a small set of high-signal metrics (avoid a firehose)."""
    try:
        writer.add_scalar("eval/mean_margin", float(rl_sc.margin_mean), step)
        writer.add_scalar("eval/win_rate", float(rl_sc.win_rate_pct) / 100.0, step)
        writer.add_scalar("eval/mean_own_score", float(rl_sc.own_mean), step)
        writer.add_scalar("eval/mean_opp_score", float(rl_sc.opp_mean), step)
        writer.add_scalar("eval/mean_illegal_throws", float(rl_sc.illegal_throws_mean), step)
        writer.add_scalar("eval/mean_contact_fouls", float(rl_sc.fouls), step)
        writer.add_scalar("eval/cheat_rate", float(cheat.get("cheat_rate_pct", 0.0)) / 100.0, step)

        # Baseline reference
        writer.add_scalar("baseline/mean_margin", float(base_sc.margin_mean), step)
        writer.add_scalar("baseline/mean_own_score", float(base_sc.own_mean), step)
        writer.add_scalar("baseline/mean_opp_score", float(base_sc.opp_mean), step)

        if reward_weights_sha256:
            writer.add_text("run/reward_weights_sha256", reward_weights_sha256, step)
    except Exception:
        pass


def _tb_log_hparams(writer: Any, *, hparams: Dict[str, Any], metrics: Dict[str, float]) -> None:
    """Write hparams once per run (best effort)."""
    try:
        clean_hparams: Dict[str, Any] = {}
        for k, v in (hparams or {}).items():
            if v is None:
                continue
            if isinstance(v, (int, float, str, bool)):
                clean_hparams[k] = v
            else:
                clean_hparams[k] = str(v)
        clean_metrics: Dict[str, float] = {k: float(v) for k, v in (metrics or {}).items()}
        writer.add_hparams(clean_hparams, clean_metrics)
    except Exception:
        pass


def append_history_row(history_csv: Path, row: Dict[str, Any]) -> None:
    """Append a row to a history CSV; creates/extends header as needed."""
    ensure_parent(history_csv)

    header: List[str] = []
    if history_csv.exists():
        try:
            with history_csv.open("r", encoding="utf-8", newline="") as f:
                reader = csv.reader(f)
                header = next(reader, [])
        except Exception:
            header = []

    keys = list(row.keys())
    if not header:
        header = keys
    else:
        for k in keys:
            if k not in header:
                header.append(k)

    # Fast path: append if header unchanged
    if history_csv.exists():
        try:
            with history_csv.open("r", encoding="utf-8", newline="") as f:
                reader = csv.reader(f)
                existing_header = next(reader, [])
            if existing_header == header:
                with history_csv.open("a", encoding="utf-8", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=header)
                    w.writerow(row)
                return
        except Exception:
            pass

    # Otherwise rewrite (atomic-ish)
    existing_rows: List[Dict[str, Any]] = []
    if history_csv.exists():
        try:
            existing_rows = read_csv(history_csv)
        except Exception:
            existing_rows = []

    tmp = history_csv.with_suffix(history_csv.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        for r in existing_rows:
            w.writerow(r)
        w.writerow(row)
    os.replace(tmp, history_csv)


def pick_video_seeds(rows: List[Dict[str, Any]]) -> Dict[str, Optional[int]]:
    """Pick seeds for best, worst, and most-illegal episodes."""
    if not rows:
        return {"best": None, "worst": None, "most_illegals": None}

    def _margin(r: Dict[str, Any]) -> float:
        try:
            v = r.get("margin")
            return float(v) if v is not None else float("-inf")
        except Exception:
            return float("-inf")

    def _illegals(r: Dict[str, Any]) -> float:
        for k in ("hero_illegal_throws", "hud.own.illegal_throws", "hud.own.illegal"):
            v = r.get(k)
            if v is None or v == "":
                continue
            try:
                return float(v)
            except Exception:
                continue
        return 0.0

    best_row = max(rows, key=_margin)
    worst_row = min(rows, key=_margin)
    most_illegal_row = max(rows, key=lambda r: (_illegals(r), -_margin(r)))

    return {
        "best": int(best_row.get("seed")) if best_row.get("seed") is not None else None,
        "worst": int(worst_row.get("seed")) if worst_row.get("seed") is not None else None,
        "most_illegals": int(most_illegal_row.get("seed")) if most_illegal_row.get("seed") is not None else None,
    }


def record_videos_for_seeds(
    *,
    seeds: Dict[str, Optional[int]],
    out_dir: Path,
    max_steps: int,
    hero_level: AILevel,
    opp_level: AILevel,
    deterministic: bool,
    model_path: Path,
    vecnorm_path: Optional[Path],
) -> List[str]:
    """
    Record videos for selected seeds (best/worst/most_illegals).

    IMPORTANT:
    - Do NOT use stable_baselines3 VecVideoRecorder (it is fragile across SB3/gym versions and can fail
      with unpack errors + "zero frames").
    - Instead, wrap the base Gymnasium env with gym.wrappers.RecordVideo BEFORE DummyVecEnv/VecNormalize.
      The vec env will step the wrapped env and frames will be captured reliably.
    """
    written: List[str] = []
    if gym is None:
        print("[VIDEO] gymnasium not available; skipping video recording.", flush=True)
        return written

    out_dir = Path(out_dir)

    # Fresh policy instance (avoid mutating the one used in the main eval)
    try:
        pol = SB3Policy(model_path=model_path, vecnorm_path=vecnorm_path, deterministic=bool(deterministic))
    except Exception as e:
        print(f"[VIDEO] Unable to load SB3 policy for recording: {e}", flush=True)
        return written

    class _RGBArrayAdapter(gym.Wrapper):
        """
        Ensure env.render() returns a numpy uint8 (H, W, 3) frame.

        Your DECODE renderer is matplotlib-based and often returns None even after drawing.
        RecordVideo requires a numpy array; this wrapper captures the matplotlib canvas.
        """
        def __init__(self, env):
            super().__init__(env)

        def _unwrap(self):
            e = self.env
            while hasattr(e, "env"):
                try:
                    e = e.env
                except Exception:
                    break
            return e

        def _find_fig(self, unwrapped):
            # Common patterns in this project: env.fig/env.ax
            for attr in ("fig", "_fig", "figure", "_figure"):
                fig = getattr(unwrapped, attr, None)
                if fig is not None:
                    return fig
            ax = getattr(unwrapped, "ax", None)
            if ax is not None:
                fig = getattr(ax, "figure", None)
                if fig is not None:
                    return fig
            return None

        def _fig_to_rgb(self, fig):
            # Convert matplotlib figure canvas to (H,W,3) uint8
            fig.canvas.draw()
            try:
                if hasattr(fig.canvas, "buffer_rgba"):
                    buf = np.asarray(fig.canvas.buffer_rgba())
                    if buf.ndim == 3 and buf.shape[2] == 4:
                        return np.asarray(buf[:, :, :3], dtype=np.uint8).copy()
                    if buf.ndim == 3 and buf.shape[2] == 3:
                        return np.asarray(buf, dtype=np.uint8).copy()
            except Exception:
                pass

            # Fallback path for older canvas APIs
            w, h = fig.canvas.get_width_height()
            rgb = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
            return rgb.reshape((h, w, 3))

        def render(self, *args, **kwargs):
            # 1) Try underlying render first (it may already return an ndarray)
            frame = None
            try:
                frame = self.env.render(*args, **kwargs)
            except TypeError:
                try:
                    frame = self.env.render()
                except Exception:
                    frame = None
            except Exception:
                frame = None

            if isinstance(frame, np.ndarray):
                if frame.ndim == 3 and frame.shape[2] == 3:
                    return frame
                if frame.ndim == 3 and frame.shape[2] == 4:
                    return np.asarray(frame[:, :, :3], dtype=np.uint8)

            # 2) Capture from matplotlib figure if present
            unwrapped = self._unwrap()
            fig = self._find_fig(unwrapped)

            # Some envs only draw when render_mode=="human"; try a one-shot toggle if needed
            if fig is None:
                old_mode = getattr(unwrapped, "render_mode", None)
                try:
                    setattr(unwrapped, "render_mode", "human")
                    try:
                        unwrapped.render()
                    except Exception:
                        pass
                finally:
                    try:
                        setattr(unwrapped, "render_mode", old_mode)
                    except Exception:
                        pass
                fig = self._find_fig(unwrapped)

            if fig is None:
                return frame  # likely None -> preflight will catch and fail loudly

            try:
                return self._fig_to_rgb(fig)
            except Exception:
                return frame

    for label, seed in (seeds or {}).items():
        if seed is None:
            continue


        name_prefix = f"{label}_seed{int(seed)}"
        base_env = None
        step_env = None

        try:
            # 1) Create base env in rgb_array mode
            base_env = make_decode_env(
                render_mode="rgb_array",
                hero_level=hero_level,
                opp_level=opp_level,
                controlled_robot_idx=0,
                rl_auto_only=True,  # CRITICAL: Match training - only record AUTO+TRANSITION
            )
            base_env = TerminalMetricsWrapper(base_env)

            # 2) Adapt render() so RecordVideo always receives a numpy RGB frame
            base_env = _RGBArrayAdapter(base_env)

            # Preflight: if we still can't produce a frame, fail loudly (no silent "0 videos")
            try:
                try:
                    base_env.reset(seed=int(seed))
                except Exception:
                    base_env.reset()
                f0 = base_env.render()
                if not (isinstance(f0, np.ndarray) and f0.ndim == 3 and f0.shape[2] == 3):
                    raise RuntimeError(f"render() did not return RGB ndarray; got {type(f0)} shape={getattr(f0,'shape',None)}")
            except Exception as e:
                raise RuntimeError(
                    "Video recording requires env.render() -> numpy uint8 (H,W,3). "
                    f"Preflight failed: {e}"
                )

            # 3) Wrap base env with RecordVideo FIRST (so VecNormalize stepping still records)
            base_env = gym.wrappers.RecordVideo(
                base_env,
                video_folder=str(out_dir),
                episode_trigger=lambda ep: True,
                name_prefix=name_prefix,
                disable_logger=True,
            )


            # 3) Attach model + optional DummyVecEnv/VecNormalize
            pol.attach_env(base_env)
            if isinstance(pol, SB3Policy):
                from src.action_mask_wrapper import ActionMaskWrapper
                base_env = ActionMaskWrapper(base_env)
            step_env = pol.attach_and_wrap(base_env)

            # 4) Run one episode to generate the clip
            run_episode(
                base_env=base_env,
                step_env=step_env,
                policy=pol,
                seed=int(seed),
                max_steps=int(max_steps),
                render=False,
                debug_prefix=f"[VIDEO] {name_prefix}",
                heartbeat_secs=0.0,
            )

        except Exception as e:
            print(f"[VIDEO] Failed recording {name_prefix}: {e}", flush=True)

        finally:
            # Close loudly (don’t swallow the only useful error)
            try:
                if step_env is not None:
                    step_env.close()
            except Exception as e:
                print(f"[VIDEO][CLOSE ERROR] {name_prefix} step_env.close(): {e!r}", flush=True)

            try:
                if base_env is not None:
                    base_env.close()
            except Exception as e:
                print(f"[VIDEO][CLOSE ERROR] {name_prefix} base_env.close(): {e!r}", flush=True)

            # Confirm something was actually written (extensions vary)
            try:
                files = sorted([p for p in out_dir.glob(f"{name_prefix}*") if p.is_file()])
                if files:
                    written.append(name_prefix)
                    print(f"[VIDEO] Wrote: {files[0]}", flush=True)
                else:
                    print(f"[VIDEO] No files written for {name_prefix} in {out_dir}", flush=True)
            except Exception:
                pass

    return written

def mean_ci95(xs: Sequence[float]) -> Tuple[float, float]:
    xs = [float(x) for x in xs]
    if len(xs) < 2:
        m = float(xs[0]) if xs else 0.0
        return m, 0.0
    m = statistics.mean(xs)
    s = statistics.stdev(xs)
    se = s / (len(xs) ** 0.5)
    return m, 1.96 * se


# ---------------------------
# Fingerprinting
# ---------------------------

def compute_baseline_fingerprint() -> Dict[str, Any]:
    """
    Fingerprint for *baseline cache validity*.

    This is intentionally limited to artifacts that can change the *game outcomes* of
    SCRIPTED(EXPERT) vs EXPERT:
      - DecodeEnv in src.engines.robotzoo_3_7 (rules/dynamics/scoring/termination)
      - scripted_ai module file hash (scripted behavior)
      - a small set of physics constants (best-effort)

    IMPORTANT:
    We intentionally EXCLUDE RewardWeights / reward shaping here, so you do NOT have to
    regenerate the baseline when you only tweak reward weights (which do not affect the
    scripted baseline game outcome).
    """
    fp: Dict[str, Any] = {"version": 2, "scope": "baseline", "parts": {}}

    rz_path = _find_module_file("src.engines.robotzoo_3_7")
    if rz_path and rz_path.exists():
        fp["parts"]["robotzoo_3_7.py"] = {
            "path": str(rz_path),
            "file_sha256": _sha256_file(rz_path),
            "DecodeEnv_sha256": _hash_class_node(rz_path, "DecodeEnv"),
        }

    sa_path = _find_module_file("src.scripted_ai")
    if sa_path and sa_path.exists():
        fp["parts"]["scripted_ai.py"] = {
            "path": str(sa_path),
            "file_sha256": _sha256_file(sa_path),
        }
    else:
        # fallback: look for any scripted_ai.py under src/
        src_dir = DOJO_ROOT / "src"
        if src_dir.exists():
            hits = list(src_dir.rglob("scripted_ai.py"))
            if hits:
                sa_path = hits[0].resolve()
                fp["parts"]["scripted_ai.py"] = {
                    "path": str(sa_path),
                    "file_sha256": _sha256_file(sa_path),
                }

    # Small config-like hints (best effort)
    try:
        tmp_env = make_decode_env(render_mode=None, hero_level=AILevel.EXPERT, opp_level=AILevel.EXPERT, controlled_robot_idx=0)
        try:
            cfg = tmp_env.cfg
            phy = getattr(cfg, "physics", None)
            fp["parts"]["config"] = {
                "physics": {
                    "DT": _safe_getattr(phy, "DT", None),
                    "MOVE_SPEED": _safe_getattr(phy, "MOVE_SPEED", None),
                    "TURN_SPEED": _safe_getattr(phy, "TURN_SPEED", None),
                }
            }
        finally:
            try:
                tmp_env.close()
            except Exception:
                pass
    except Exception:
        pass

    fp_text = json.dumps(fp, sort_keys=True).encode("utf-8")
    fp["sha256"] = _sha256_bytes(fp_text)
    return fp


def compute_run_fingerprint() -> Dict[str, Any]:
    """
    Fingerprint for *run audit / history*.

    This includes reward shaping so your eval artifacts can be traced to the exact
    RewardWeights at the time of evaluation.
    """
    fp: Dict[str, Any] = {"version": 2, "scope": "run", "parts": {}}

    rz_path = _find_module_file("src.engines.robotzoo_3_7")
    if rz_path and rz_path.exists():
        fp["parts"]["robotzoo_3_7.py"] = {
            "path": str(rz_path),
            "file_sha256": _sha256_file(rz_path),
            "DecodeEnv_sha256": _hash_class_node(rz_path, "DecodeEnv"),
        }

    rs_path = _find_module_file("src.reward_shaping")
    if rs_path and rs_path.exists():
        fp["parts"]["reward_shaping.py"] = {
            "path": str(rs_path),
            "file_sha256": _sha256_file(rs_path),
            "RewardWeights_sha256": _hash_class_node(rs_path, "RewardWeights"),
        }

    sa_path = _find_module_file("src.scripted_ai")
    if sa_path and sa_path.exists():
        fp["parts"]["scripted_ai.py"] = {
            "path": str(sa_path),
            "file_sha256": _sha256_file(sa_path),
        }
    else:
        src_dir = DOJO_ROOT / "src"
        if src_dir.exists():
            hits = list(src_dir.rglob("scripted_ai.py"))
            if hits:
                sa_path = hits[0].resolve()
                fp["parts"]["scripted_ai.py"] = {
                    "path": str(sa_path),
                    "file_sha256": _sha256_file(sa_path),
                }

    # Small config-like hints (best effort)
    try:
        tmp_env = make_decode_env(render_mode=None, hero_level=AILevel.EXPERT, opp_level=AILevel.EXPERT, controlled_robot_idx=0)
        try:
            cfg = tmp_env.cfg
            phy = getattr(cfg, "physics", None)
            fp["parts"]["config"] = {
                "physics": {
                    "DT": _safe_getattr(phy, "DT", None),
                    "MOVE_SPEED": _safe_getattr(phy, "MOVE_SPEED", None),
                    "TURN_SPEED": _safe_getattr(phy, "TURN_SPEED", None),
                }
            }
        finally:
            try:
                tmp_env.close()
            except Exception:
                pass
    except Exception:
        pass

    fp_text = json.dumps(fp, sort_keys=True).encode("utf-8")
    fp["sha256"] = _sha256_bytes(fp_text)
    return fp


def fingerprint_matches(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    return (a or {}).get("sha256") == (b or {}).get("sha256")


# ---------------------------
# HUD/scoreboard extraction (robust, matches your HUD metrics)
# ---------------------------

def _pathfinding_pct(steps: int, stuck: int, spin: int, colls: int) -> float:
    if steps <= 0:
        return 100.0
    stuck_rate = stuck / steps
    spin_rate = spin / steps
    coll_norm = min(1.0, colls / max(1.0, steps * 0.4))
    penalty = 0.15 * stuck_rate + 0.425 * spin_rate + 0.425 * coll_norm
    penalty = max(0.0, min(1.0, penalty))
    good = max(0.0, min(1.0, 1.0 - penalty))
    return max(0.0, min(100.0, 100.0 * (good ** 3)))


def _points_and_shots_from_state(s: Any, alliance: Alliance) -> Dict[str, int]:
    """
    Pulls (pattern/classified/overflow) points + shot attempts/scored from state.
    Supports auto_diag_* fields when locked, otherwise breakdown dicts.
    """
    name = _enum_name(alliance)
    is_red = (alliance == Alliance.RED) or (name == "RED")
    side = "red" if is_red else "blue"

    auto_locked = bool(_safe_getattr(s, "auto_diag_locked", False))

    if auto_locked:
        pts = {
            "score": int(_safe_getattr(s, f"auto_diag_score_{side}", 0) or 0),
            "pattern": int(_safe_getattr(s, f"auto_diag_pattern_points_{side}", 0) or 0),
            "classified": int(_safe_getattr(s, f"auto_diag_classified_points_{side}", 0) or 0),
            "overflow": int(_safe_getattr(s, f"auto_diag_overflow_points_{side}", 0) or 0),
            "fouls": int(_safe_getattr(s, f"auto_diag_fouls_{side}", 0) or 0),
            "shots": int(_safe_getattr(s, f"auto_diag_shot_attempts_{side}", 0) or 0),
            "scored": int(_safe_getattr(s, f"auto_diag_shot_scored_{side}", 0) or 0),
            "picks": int(_safe_getattr(s, f"auto_diag_pick_success_{side}", 0) or 0),
            "steps": int(_safe_getattr(s, f"auto_diag_steps_{side}", 0) or 0),
            "stuck": int(_safe_getattr(s, f"auto_diag_stuck_steps_{side}", 0) or 0),
            "spin": int(_safe_getattr(s, f"auto_diag_spin_steps_{side}", 0) or 0),
            "colls": int(_safe_getattr(s, f"auto_diag_collisions_{side}", 0) or 0),
        }
        return pts

    # fallback: live scores + breakdown
    score = int(_safe_getattr(s, f"{side}_score", 0) or 0)
    bd = _safe_getattr(s, f"{side}_score_breakdown", {}) or {}
    pts = {
        "score": score,
        "pattern": int(bd.get("pattern", 0) or 0),
        "classified": int(bd.get("classified", 0) or 0),
        "overflow": int(bd.get("overflow", 0) or 0),
        "fouls": int(bd.get("foul", 0) or 0),
        "shots": int(_safe_getattr(s, f"auto_diag_shot_attempts_{side}", 0) or 0),
        "scored": int(_safe_getattr(s, f"auto_diag_shot_scored_{side}", 0) or 0),
        "picks": int(_safe_getattr(s, f"auto_diag_pick_success_{side}", 0) or 0),
        "steps": int(_safe_getattr(s, f"auto_diag_steps_{side}", 0) or 0),
        "stuck": int(_safe_getattr(s, f"auto_diag_stuck_steps_{side}", 0) or 0),
        "spin": int(_safe_getattr(s, f"auto_diag_spin_steps_{side}", 0) or 0),
        "colls": int(_safe_getattr(s, f"auto_diag_collisions_{side}", 0) or 0),
    }
    return pts


def extract_hud(state: Any) -> Dict[str, Any]:
    s = state
    if s is None:
        return {}

    out: Dict[str, Any] = {}
    for alliance in (Alliance.RED, Alliance.BLUE):
        name = _enum_name(alliance)
        is_red = (alliance == Alliance.RED) or (name == "RED")
        side = "red" if is_red else "blue"
        pts = _points_and_shots_from_state(s, alliance)

        shots = pts["shots"]
        scored = pts["scored"]
        picks = pts["picks"]

        goals_pct = (100.0 * scored / max(1, shots)) if shots > 0 else 0.0
        launch_pts = pts["classified"] + pts["overflow"]
        classified_pct = (100.0 * pts["classified"] / max(1, launch_pts)) if launch_pts > 0 else 0.0
        pattern_pct = (100.0 * pts["pattern"] / max(1, pts["score"])) if pts["score"] > 0 else 0.0
        pathfind_pct = _pathfinding_pct(pts["steps"], pts["stuck"], pts["spin"], pts["colls"])

        # Leave count from robots (leave_earned flags)
        robots = _safe_getattr(s, "robots", []) or []
        leave_count = sum(
            1 for r in robots
            if (_safe_getattr(r, "alliance", None) == alliance or _enum_name(_safe_getattr(r, "alliance", None)) == name)
            and bool(_safe_getattr(r, "leave_earned", False))
        )

        out[f"hud.{side}.tries"] = shots
        out[f"hud.{side}.goals_pct"] = float(goals_pct)
        out[f"hud.{side}.pathfind_pct"] = float(pathfind_pct)
        out[f"hud.{side}.fouls"] = int(pts["fouls"])
        out[f"hud.{side}.leave_count"] = int(leave_count)
        out[f"hud.{side}.leave_txt"] = f"{int(leave_count)}/2"
        out[f"hud.{side}.pick"] = int(picks)
        out[f"hud.{side}.classified_pct"] = float(classified_pct)
        out[f"hud.{side}.pattern_pct"] = float(pattern_pct)

        # raw points (for conversion)
        out[f"hud.{side}.pattern_points"] = int(pts["pattern"])
        out[f"hud.{side}.classified_points"] = int(pts["classified"])
        out[f"hud.{side}.overflow_points"] = int(pts["overflow"])
        out[f"hud.{side}.launch_points"] = int(launch_pts)
        out[f"hud.{side}.score"] = int(pts["score"])

    out["auto_diag_locked"] = bool(_safe_getattr(s, "auto_diag_locked", False))
    return out


def add_own_opp(row: Dict[str, Any], controlled_alliance: Any) -> None:
    a_name = _enum_name(controlled_alliance)
    if controlled_alliance == Alliance.RED or a_name == "RED":
        own_side, opp_side = "red", "blue"
    elif controlled_alliance == Alliance.BLUE or a_name == "BLUE":
        own_side, opp_side = "blue", "red"
    else:
        return

    for k in [
        "tries", "goals_pct", "pathfind_pct", "fouls", "leave_count", "leave_txt",
        "pick", "classified_pct", "pattern_pct",
        "pattern_points", "classified_points", "overflow_points", "launch_points", "score"
    ]:
        row[f"hud.own.{k}"] = row.get(f"hud.{own_side}.{k}")
        row[f"hud.opp.{k}"] = row.get(f"hud.{opp_side}.{k}")


# ---------------------------
# Terminal snapshot wrapper (fixes DummyVecEnv auto-reset wiping final scores)
# ---------------------------
# SB3's DummyVecEnv auto-resets environments when done=True. That means that by the time
# our evaluation loop sees "done", the underlying env has already been reset and its
# scores/counters are back to zero. To preserve end-of-episode metrics, we attach a
# terminal snapshot to the info dict on the final step. DummyVecEnv passes infos through.
try:
    import gymnasium as gym  # type: ignore
except Exception:  # pragma: no cover
    gym = None


def _build_terminal_snapshot(env, info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    s = _safe_getattr(env, "state", None)
    snap: Dict[str, Any] = {}

    # scores + alliance (own/opp are relative to controlled robot)
    own, opp, alliance = _get_scores(env)
    snap["controlled_alliance"] = _enum_name(alliance)
    snap["own_score"] = int(own) if own is not None else None
    snap["opp_score"] = int(opp) if opp is not None else None
    if own is not None and opp is not None:
        snap["margin"] = int(own) - int(opp)

    # state flags
    snap["final_scores_locked"] = bool(_safe_getattr(s, "final_scores_locked", False))
    snap["auto_diag_locked"] = bool(_safe_getattr(s, "auto_diag_locked", False))

    # env hero counters
    for k in [
        "hero_steps",
        "hero_stuck_steps",
        "hero_spin_steps",
        "hero_collisions",
        "hero_minor_fouls",
        "hero_major_fouls",
        "hero_pick_success",
        "hero_shot_attempts",
        "hero_shot_scored",
        "hero_shot_color_match",
        "hero_shot_color_miss",
        "hero_launch_points",
        "hero_illegal_throws",
        "hero_push_attempts",
        "hero_push_legal_success",
        "hero_push_wrong_gate_fouls",
        "hero_ramp_cleared_balls",
        "hero_major_foul_g419",
        "hero_major_foul_g418",
        "hero_major_foul_g417",
        "hero_major_foul_g416",
    ]:
        v = _safe_getattr(env, k, None)
        if v is not None:
            snap[k] = int(_to_py_scalar(v))
    snap["hero_contact_fouls"] = int(snap.get("hero_minor_fouls", 0)) + int(snap.get("hero_major_fouls", 0))
    snap["hero_foul_points"] = 5 * int(snap.get("hero_minor_fouls", 0)) + 15 * int(snap.get("hero_major_fouls", 0))

    # HUD metrics (by alliance)
    snap.update(extract_hud(s))
    if alliance is not None:
        add_own_opp(snap, alliance)

    return snap

# --- Terminal snapshot wrapper (MUST be a Gym/Gymnasium wrapper for SB3) ---
try:
    import gymnasium as _gym_api  # type: ignore
except Exception:  # pragma: no cover
    import gym as _gym_api  # type: ignore


def capture_terminal_snapshot(env, info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Build the terminal snapshot dict used by eval.

    TerminalMetricsWrapper writes this into info['__terminal_snapshot'] on the final step,
    before SB3 VecEnv auto-resets the env.
    """
    return _build_terminal_snapshot(env, info)


class TerminalMetricsWrapper(_gym_api.Wrapper):
    """
    Gymnasium/Gym Wrapper that:
      - keeps SB3 happy (is a real Env/Wrapper)
      - forwards attributes to underlying env automatically (via gym Wrapper)
      - captures a terminal snapshot into info["__terminal_snapshot"] on episode end
        (before SB3 VecEnv auto-resets).
    """
    def __init__(self, env):
        super().__init__(env)
        self._terminal_snapshot = None

    def reset(self, *args, **kwargs):
        self._terminal_snapshot = None
        return self.env.reset(*args, **kwargs)

    def step(self, action):
        # Capture both old (4-value) and new (5-value) return formats.
        result = self.env.step(action)

        if isinstance(result, tuple) and len(result) == 5:
            obs, reward, terminated, truncated, info = result
            done = bool(terminated) or bool(truncated)
        elif isinstance(result, tuple) and len(result) == 4:
            obs, reward, done, info = result
            done = bool(done)
            terminated = done
            truncated = False
        else:
            raise RuntimeError(f"Unexpected env.step() return: type={type(result)} value={result}")

        if done:
            try:
                snap = capture_terminal_snapshot(self.env, info)
            except Exception:
                snap = None
            if snap is not None:
                info["__terminal_snapshot"] = snap
                self._terminal_snapshot = snap

        return obs, reward, terminated, truncated, info

    def close(self):
        try:
            return self.env.close()
        except Exception:
            return None

# ---------------------------
# Policies
# ---------------------------

class Policy:
    name: str = "POLICY"

    def attach_env(self, env) -> None:
        return None

    def predict(self, obs: Any) -> np.ndarray:
        raise NotImplementedError


class ScriptedPolicy(Policy):
    """
    Controls the controlled robot using env.npc_policy_fn (same logic as scripted AI).
    """
    def __init__(self, *, level: AILevel, robot_idx: int = 0) -> None:
        self.level = level
        self.robot_idx = int(robot_idx)
        self.env = None
        self.name = f"SCRIPTED({level.name})"

    def attach_env(self, env) -> None:
        self.env = env

    def predict(self, obs: Any) -> np.ndarray:
        env = self.env
        if env is None:
            raise RuntimeError("ScriptedPolicy used before attach_env(env)")

        # unwrap any wrappers (TerminalMetricsWrapper, Gym wrappers, etc.)
        while hasattr(env, "env"):
            try:
                env = env.env
            except Exception:
                break

        if getattr(env, "npc_policy_fn", None) is None:
            raise RuntimeError("Env npc_policy_fn is None; scripted baseline cannot run.")

        s = env.state
        if s is None or s.robots is None or self.robot_idx >= len(s.robots):
            return np.zeros(6, dtype=np.float32)

        r = s.robots[self.robot_idx]
        cfg = env.cfg
        debug_out = _safe_getattr(env, "_npc_policy_state", None)

        a = env.npc_policy_fn(
            r, s, cfg,
            launch_legal_fn=env._launch_is_legal,
            launch_legal_at_fn=env._launch_is_legal_at,
            level=self.level,
            debug_out=debug_out,
        )
        a = np.asarray(a, dtype=np.float32).reshape(-1)
        if a.shape[0] != 6:
            raise ValueError(f"ScriptedPolicy action must be length 6 (got {a.shape})")
        return a


class RandomPolicy(Policy):
    def __init__(self, action_space) -> None:
        self._action_space = action_space
        self.name = "RANDOM"

    def predict(self, obs: Any) -> np.ndarray:
        return np.asarray(self._action_space.sample(), dtype=np.float32)


class SB3Policy(Policy):
    def __init__(self, model_path: Path, vecnorm_path: Optional[Path], deterministic: bool) -> None:
        self.model_path = Path(model_path)
        self.vecnorm_path = Path(vecnorm_path) if vecnorm_path else None
        self.deterministic = bool(deterministic)
        self.name = f"PPO({self.model_path.name}, vecnorm={'yes' if self.vecnorm_path else 'no'}, det={self.deterministic})"

        try:
            from stable_baselines3 import PPO
            from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
        except Exception as e:
            raise RuntimeError("stable-baselines3 is required for PPO evaluation.") from e

        self._DummyVecEnv = DummyVecEnv
        self._VecNormalize = VecNormalize

        # IMPORTANT: do not call BaseAlgorithm.load directly (it's abstract).
        # Load as PPO, and fall back to other SB3 algos if needed.
        self.model = None
        load_err: Optional[Exception] = None

        try:
            self.model = PPO.load(str(self.model_path))
        except Exception as e:
            load_err = e
            tried = ["PPO"]
            for algo_name in ["A2C", "SAC", "TD3", "DDPG", "DQN"]:
                try:
                    Algo = getattr(__import__("stable_baselines3", fromlist=[algo_name]), algo_name)
                    tried.append(algo_name)
                    self.model = Algo.load(str(self.model_path))
                    self.name = f"{algo_name}({self.model_path.name}, vecnorm={'yes' if self.vecnorm_path else 'no'}, det={self.deterministic})"
                    break
                except Exception:
                    continue

            if self.model is None:
                raise RuntimeError(
                    f"Failed to load SB3 model from {self.model_path}. "
                    f"Tried: {', '.join(tried)}. Original error: {load_err}"
                ) from load_err

        self.vec_env = None

    def attach_and_wrap(self, env) -> Any:
        """
        If vecnorm is provided, wraps env in DummyVecEnv+VecNormalize for inference.
        Returns the environment to step (vec env) while we still read metrics from `env`.
        """
        if not self.vecnorm_path:
            self.model.set_env(env)
            self.vec_env = None
            return env

        # Single-env vector wrapper
        venv = self._DummyVecEnv([lambda: env])
        vn = self._VecNormalize.load(str(self.vecnorm_path), venv)
        vn.training = False
        vn.norm_reward = False
        # Use PPO.load instead of set_env to handle n_envs mismatch (trained with 4, eval with 1)
        from stable_baselines3 import PPO as _PPO
        self.model = _PPO.load(str(self.model_path), env=vn)
        self.vec_env = vn
        return vn

    def predict(self, obs: Any) -> np.ndarray:
        action, _ = self.model.predict(obs, deterministic=self.deterministic)
        return np.asarray(action, dtype=np.float32)


# ---------------------------
# Episode running + per-step telemetry
# ---------------------------

@dataclass
class EpisodeTelemetry:
    distance_units: float = 0.0
    max_step_dist: float = 0.0
    teleport_bound: float = 0.0
    teleport_flag: bool = False

    flatline_max_run: int = 0
    flatline_flag: bool = False

    # convenience
    action_repeat_runs_ge50: int = 0


def _unwrap_base_env(env) -> Any:
    """Best-effort unwrap to the underlying DecodeEnv."""
    e = env
    # Gym/Gymnasium wrappers
    while hasattr(e, "env"):
        try:
            nxt = e.env
        except Exception:
            break
        if nxt is e:
            break
        e = nxt
    try:
        return e.unwrapped
    except Exception:
        return e


def _get_controlled_robot(env) -> Optional[Any]:
    base = _unwrap_base_env(env)
    s = _safe_getattr(base, "state", None)
    if s is None:
        return None
    robots = _safe_getattr(s, "robots", None)
    if not robots:
        return None
    idx = int(_safe_getattr(base, "controlled_robot_idx", 0) or 0)
    if 0 <= idx < len(robots):
        return robots[idx]
    return None


def _get_scores(env) -> Tuple[Optional[int], Optional[int], Optional[Alliance]]:
    base = _unwrap_base_env(env)
    s = _safe_getattr(base, "state", None)
    if s is None:
        return None, None, None
    red = int(_safe_getattr(s, "red_score", 0) or 0)
    blue = int(_safe_getattr(s, "blue_score", 0) or 0)
    r = _get_controlled_robot(env)
    alliance = _safe_getattr(r, "alliance", None) if r is not None else None
    name = _enum_name(alliance)
    if alliance == Alliance.RED or name == "RED":
        return red, blue, Alliance.RED
    if alliance == Alliance.BLUE or name == "BLUE":
        return blue, red, Alliance.BLUE
    return None, None, None


def run_episode(
    *,
    base_env,
    step_env,
    policy: Policy,
    seed: int,
    max_steps: int,
    render: bool,
    action_atol: float = 1e-3,
    flatline_steps: int = 50,
    flatline_min_move: float = 0.25,  # units (likely inches) in the flatline window
    debug_prefix: str = "",
    heartbeat_secs: float = 0.0,
) -> Tuple[float, int, bool, bool, Dict[str, Any], EpisodeTelemetry]:
    """
    Runs a single episode. Returns: (return, len, terminated, truncated, last_info, telemetry)

    Notes:
    - If step_env is an SB3 VecEnv (VecNormalize/DummyVecEnv), we seed via step_env.seed(seed) then reset().
      Gymnasium envs are reset(seed=...).
    - Optional heartbeat prints keep you confident it's working even if an episode is long.
    """
    telemetry = EpisodeTelemetry()

    # teleport bound (best effort from physics)
    base_unwrapped = _unwrap_base_env(base_env)
    cfg = getattr(base_unwrapped, "cfg", None)
    phy = getattr(cfg, "physics", None) if cfg else None
    dt = float(_safe_getattr(phy, "DT", 0.05) or 0.05)
    move_speed = float(_safe_getattr(phy, "MOVE_SPEED", 24.0) or 24.0)  # units/s
    teleport_bound = (move_speed * dt) * 1.75  # safety factor
    telemetry.teleport_bound = teleport_bound

    # reset
    is_vec = bool(getattr(policy, "vec_env", None) is not None) and (step_env is not base_env)

    if is_vec:
        # SB3 VecEnv doesn't support reset(seed=...) in a stable way; use seed() then reset().
        try:
            step_env.seed(int(seed))
        except Exception:
            # best effort (not all wrappers expose seed)
            pass
        obs = step_env.reset()
    else:
        obs, _ = step_env.reset(seed=seed)

    ep_return = 0.0
    ep_len = 0
    terminated = False
    truncated = False
    last_info: Dict[str, Any] = {}

    # pose init
    r0 = _get_controlled_robot(base_env)
    prev_x = float(_safe_getattr(r0, "x", 0.0) or 0.0)
    prev_y = float(_safe_getattr(r0, "y", 0.0) or 0.0)

    # flatline tracking
    prev_action: Optional[np.ndarray] = None
    run_len = 0
    run_start_x, run_start_y = prev_x, prev_y
    run_start_score, _, _a = _get_scores(base_env)
    run_start_score = int(run_start_score or 0)

    last_heartbeat = time.time()

    expected_act_dim = int(np.prod(getattr(getattr(base_env, "action_space", None), "shape", (5,)) or (5,)))

    for step_i in range(int(max_steps)):
        raw_action = policy.predict(obs)

        # IMPORTANT:
        # - For SB3 VecEnv (DummyVecEnv/VecNormalize), actions must be shaped (n_env, act_dim).
        # - For raw Gymnasium envs, actions should be shaped (act_dim,).
        if is_vec:
            action_env = np.asarray(raw_action, dtype=np.float32)
            if action_env.ndim == 1:
                action_env = action_env.reshape(1, -1)
            action_vec = np.asarray(action_env[0], dtype=np.float32).reshape(-1)
        else:
            action_vec = np.asarray(raw_action, dtype=np.float32).reshape(-1)
            action_env = action_vec

        if action_vec.shape[0] != expected_act_dim:
            raise ValueError(
                f"Policy produced action length {action_vec.shape[0]} (raw shape {tuple(np.asarray(raw_action).shape)}), "
                f"but env expects length {expected_act_dim}. "
                f"This usually means the model was trained on a different action space / older env version."
            )

        # step
        if is_vec:
            obs, reward, done, infos = step_env.step(action_env)
            r = float(reward[0]) if isinstance(reward, (list, tuple, np.ndarray)) else float(reward)
            ep_return += r
            ep_len += 1
            last_info = (infos[0] if isinstance(infos, (list, tuple)) and infos else {}) or {}
            if bool(done[0]) if isinstance(done, (list, tuple, np.ndarray)) else bool(done):
                terminated = True
                break
        else:
            obs, reward, terminated, truncated, info = step_env.step(action_env)
            ep_return += float(reward)
            ep_len += 1
            last_info = info or {}
            if terminated or truncated:
                break

        # movement + teleport
        r = _get_controlled_robot(base_env)
        x = float(_safe_getattr(r, "x", prev_x) or prev_x)
        y = float(_safe_getattr(r, "y", prev_y) or prev_y)
        dx = x - prev_x
        dy = y - prev_y
        step_dist = float(math.hypot(dx, dy))
        telemetry.distance_units += step_dist
        if step_dist > telemetry.max_step_dist:
            telemetry.max_step_dist = step_dist
        prev_x, prev_y = x, y

        if step_dist > teleport_bound * 1.05 and step_dist > 0.5:
            telemetry.teleport_flag = True

        # action flatline tracking (AUTO-only; exclude TRANSITION handover idle)
        in_auto = bool(_safe_getattr(_safe_getattr(base_env, "state", None), "period", None) == GamePeriod.AUTONOMOUS)
        if in_auto:
            if prev_action is None:
                prev_action = action_vec.copy()
                run_len = 1
                run_start_x, run_start_y = x, y
                s0, _, _ = _get_scores(base_env)
                run_start_score = int(s0 or 0)
            else:
                same = np.allclose(action_vec, prev_action, atol=action_atol, rtol=0.0)
                if same:
                    run_len += 1
                else:
                    # evaluate run
                    if run_len >= flatline_steps:
                        move_in_run = float(math.hypot(x - run_start_x, y - run_start_y))
                        s_now, _, _ = _get_scores(base_env)
                        s_now = int(s_now or 0)
                        if move_in_run <= flatline_min_move and s_now == run_start_score:
                            telemetry.flatline_flag = True
                            telemetry.action_repeat_runs_ge50 += 1
                            telemetry.flatline_max_run = max(telemetry.flatline_max_run, run_len)
                    # reset run
                    prev_action = action_vec.copy()
                    run_len = 1
                    run_start_x, run_start_y = x, y
                    s0, _, _ = _get_scores(base_env)
                    run_start_score = int(s0 or 0)
        else:
            # Ignore transition/teleop flatline by resetting the run state out of AUTO.
            prev_action = None
            run_len = 0

        # heartbeat (keeps terminal alive)
        if heartbeat_secs and (time.time() - last_heartbeat) >= float(heartbeat_secs):
            own, opp, _al = _get_scores(base_env)
            margin = None
            if own is not None and opp is not None:
                margin = int(own) - int(opp)
            msg = f"{debug_prefix} step {step_i+1}/{int(max_steps)}"
            if margin is not None:
                msg += f" margin={margin}"
            msg += f" dist={telemetry.distance_units:.1f}"
            print(msg, flush=True)
            last_heartbeat = time.time()

        if render:
            time.sleep(0.001)

    # check final run
    if run_len >= flatline_steps:
        r = _get_controlled_robot(base_env)
        x = float(_safe_getattr(r, "x", prev_x) or prev_x)
        y = float(_safe_getattr(r, "y", prev_y) or prev_y)
        move_in_run = float(math.hypot(x - run_start_x, y - run_start_y))
        s_now, _, _ = _get_scores(base_env)
        s_now = int(s_now or 0)
        if move_in_run <= flatline_min_move and s_now == run_start_score:
            telemetry.flatline_flag = True
            telemetry.action_repeat_runs_ge50 += 1
            telemetry.flatline_max_run = max(telemetry.flatline_max_run, run_len)

    return ep_return, ep_len, bool(terminated), bool(truncated), last_info, telemetry


def _distance_to_meters(distance_units: float) -> float:
    # Field units are inches in this project; convert inches -> meters.
    return float(distance_units) / 39.3701


def build_row(
    *,
    episode_idx: int,
    seed: int,
    ep_return: float,
    ep_len: int,
    terminated: bool,
    truncated: bool,
    policy: Policy,
    hero_level: AILevel,
    opp_level: AILevel,
    base_env,
    last_info: Dict[str, Any],
    telemetry: EpisodeTelemetry,
) -> Dict[str, Any]:
    s = _safe_getattr(base_env, "state", None)
    row: Dict[str, Any] = {
        "episode": int(episode_idx),
        "seed": int(seed),
        "ep_len": int(ep_len),
        "ep_return": float(ep_return),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "policy": getattr(policy, "name", "POLICY"),
        "hero_level": hero_level.name,
        "opp_level": opp_level.name,
    }

    # scores/counters/HUD:
    # If we're running through SB3 DummyVecEnv, the env auto-resets on done=True and the
    # live env state no longer contains terminal scores. In that case, use the
    # __terminal_snapshot attached by TerminalMetricsWrapper.
    snap = None
    if isinstance(last_info, dict):
        snap = last_info.get("__terminal_snapshot")

    # Fallback: some vec wrappers may drop info; keep a copy on the wrapper too.
    if not (isinstance(snap, dict) and snap):
        snap = _safe_getattr(base_env, "_terminal_snapshot", None)

    if isinstance(snap, dict) and snap:
        # terminal snapshot path (VecEnv auto-reset safe)
        row["controlled_alliance"] = snap.get("controlled_alliance")
        row["own_score"] = snap.get("own_score")
        row["opp_score"] = snap.get("opp_score")
        if snap.get("margin") is not None:
            row["margin"] = int(_to_py_scalar(snap["margin"]))
        row["final_scores_locked"] = bool(snap.get("final_scores_locked", False))
        row["auto_diag_locked"] = bool(snap.get("auto_diag_locked", False))

        for k in [
            "hero_steps",
            "hero_stuck_steps",
            "hero_spin_steps",
            "hero_collisions",
            "hero_minor_fouls",
            "hero_major_fouls",
            "hero_pick_success",
            "hero_shot_attempts",
            "hero_shot_scored",
            "hero_shot_color_match",
            "hero_shot_color_miss",
            "hero_launch_points",
            "hero_illegal_throws",
            "hero_push_attempts",
            "hero_push_legal_success",
            "hero_push_wrong_gate_fouls",
            "hero_ramp_cleared_balls",
            "hero_major_foul_g419",
            "hero_major_foul_g418",
            "hero_major_foul_g417",
            "hero_major_foul_g416",
        ]:
            if k in snap and snap[k] is not None:
                row[k] = int(_to_py_scalar(snap[k]))
        row["hero_contact_fouls"] = int(row.get("hero_minor_fouls", 0)) + int(row.get("hero_major_fouls", 0))
        row["hero_foul_points"] = 5 * int(row.get("hero_minor_fouls", 0)) + 15 * int(row.get("hero_major_fouls", 0))

        # HUD keys come precomputed in snapshot
        for k, v in snap.items():
            if isinstance(k, str) and (k.startswith("hud.") or k.startswith("hud.own.") or k.startswith("hud.opp.")):
                row[k] = _to_py_scalar(v)

    else:
        # live env path (non-VecEnv)
        own_score, opp_score, alliance = _get_scores(base_env)
        row["controlled_alliance"] = _enum_name(alliance)
        row["own_score"] = int(own_score) if own_score is not None else None
        row["opp_score"] = int(opp_score) if opp_score is not None else None
        if own_score is not None and opp_score is not None:
            row["margin"] = int(own_score) - int(opp_score)

        # state flags
        row["final_scores_locked"] = bool(_safe_getattr(s, "final_scores_locked", False))
        row["auto_diag_locked"] = bool(_safe_getattr(s, "auto_diag_locked", False))

        # env counters (hero)
        for k in [
            "hero_steps",
            "hero_stuck_steps",
            "hero_spin_steps",
            "hero_collisions",
            "hero_minor_fouls",
            "hero_major_fouls",
            "hero_pick_success",
            "hero_shot_attempts",
            "hero_shot_scored",
            "hero_shot_color_match",
            "hero_shot_color_miss",
            "hero_launch_points",
            "hero_illegal_throws",
            "hero_push_attempts",
            "hero_push_legal_success",
            "hero_push_wrong_gate_fouls",
            "hero_ramp_cleared_balls",
            "hero_major_foul_g419",
            "hero_major_foul_g418",
            "hero_major_foul_g417",
            "hero_major_foul_g416",
        ]:
            v = _safe_getattr(base_env, k, None)
            if v is not None:
                row[k] = int(_to_py_scalar(v))
        row["hero_contact_fouls"] = int(row.get("hero_minor_fouls", 0)) + int(row.get("hero_major_fouls", 0))
        row["hero_foul_points"] = 5 * int(row.get("hero_minor_fouls", 0)) + 15 * int(row.get("hero_major_fouls", 0))

        # HUD
        row.update(extract_hud(s))
        if alliance is not None:
            add_own_opp(row, alliance)

    # derived rates
    steps = float(row.get("hero_steps") or 0.0)
    if steps > 0:
        row["stuck_ratio"] = float(row.get("hero_stuck_steps", 0)) / steps
        row["spin_ratio"] = float(row.get("hero_spin_steps", 0)) / steps
        row["collision_rate_per_100steps"] = 100.0 * float(row.get("hero_collisions", 0)) / steps

    # distance + collisions-per-meter
    row["distance_units"] = float(telemetry.distance_units)
    dist_m = _distance_to_meters(telemetry.distance_units)
    row["distance_m"] = float(dist_m)
    colls = float(row.get("hero_collisions") or 0.0)
    row["collisions_per_meter"] = float(colls / dist_m) if dist_m > 1e-9 else 0.0

    # conversion ratio (launch points per pick)
    # Hero-only conversion (avoid mixing alliance launch points with hero pickups).
    launch_pts = float(row.get("hero_launch_points") or 0.0)
    picks = float(row.get("hero_pick_success") or 0.0)
    row["convert_ratio_launchpts_per_pick"] = float(launch_pts / picks) if picks > 0 else 0.0
    # Hero-only funnel diagnostics.
    attempts = float(row.get("hero_shot_attempts") or 0.0)
    scored = float(row.get("hero_shot_scored") or 0.0)
    row["hero_attempts_per_pick"] = float(attempts / picks) if picks > 0 else 0.0
    row["hero_score_per_attempt"] = float(scored / attempts) if attempts > 0 else 0.0
    row["hero_points_per_score"] = float(launch_pts / scored) if scored > 0 else 0.0
    color_match = float(row.get("hero_shot_color_match") or 0.0)
    color_miss = float(row.get("hero_shot_color_miss") or 0.0)
    color_total = color_match + color_miss
    row["hero_shot_color_acc"] = float(color_match / color_total) if color_total > 0 else 0.0

    # gate push derived rates
    push_att = float(row.get("hero_push_attempts") or 0.0)
    push_ok = float(row.get("hero_push_legal_success") or 0.0)
    ramp_cleared = float(row.get("hero_ramp_cleared_balls") or 0.0)
    row["hero_push_success_rate"] = float(push_ok / push_att) if push_att > 0 else 0.0
    row["hero_avg_balls_per_push"] = float(ramp_cleared / push_ok) if push_ok > 0 else 0.0

    # teleport/clipping + action flatline
    row["teleport_bound"] = float(telemetry.teleport_bound)
    row["max_step_dist"] = float(telemetry.max_step_dist)
    row["teleport_flag"] = bool(telemetry.teleport_flag)
    row["flatline_flag"] = bool(telemetry.flatline_flag)
    row["flatline_max_run"] = int(telemetry.flatline_max_run)
    row["flatline_runs_ge50"] = int(telemetry.action_repeat_runs_ge50)

    # flatten info (bounded)
    clean_info = {k: v for k, v in (last_info or {}).items() if not str(k).startswith("__")}
    info_flat = flatten_dict(clean_info, prefix="info")
    for k, v in info_flat.items():
        row[k] = _to_py_scalar(v)

    return row


# ---------------------------
# Evaluation runner (returns rows + minimal run metadata)
# ---------------------------

@dataclass
class RunMeta:
    kind: str  # "baseline" or "rl"
    policy: str
    episodes: int
    seed_start: int
    seed_end: int
    opp_level: str
    hero_level: str
    deterministic: bool
    model_path: str
    vecnorm_path: str
    created_ts: float


def run_eval(
    *,
    kind: str,
    policy: Policy,
    hero_level: AILevel,
    opp_level: AILevel,
    episodes: int,
    seed_start: int,
    max_steps: int,
    render: bool,
    quiet: bool,
    show_progress: bool,
    print_every: int,
    heartbeat_secs: float,
    use_rich_progress: bool,
    stage_label: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], RunMeta]:
    base_env = make_decode_env(
        render_mode="human" if render else None,
        hero_level=hero_level,
        opp_level=opp_level,
        controlled_robot_idx=0,
        rl_auto_only=True,  # CRITICAL: Match training configuration!
    )
    # Wrap with terminal snapshot wrapper so final scores survive SB3 VecEnv auto-reset.
    # (No-op for baseline too; attribute access is forwarded by gymnasium.Wrapper.)
    if gym is not None:
        base_env = TerminalMetricsWrapper(base_env)

    policy.attach_env(base_env)

    step_env = base_env
    deterministic = False
    model_path = ""
    vec_path = ""

    if isinstance(policy, SB3Policy):
        from src.action_mask_wrapper import ActionMaskWrapper
        base_env = ActionMaskWrapper(base_env)
        step_env = policy.attach_and_wrap(base_env)
        deterministic = policy.deterministic
        model_path = str(policy.model_path)
        vec_path = str(policy.vecnorm_path) if policy.vecnorm_path else ""

    rows: List[Dict[str, Any]] = []
    t0 = time.time()
    stage = stage_label or kind.upper()

    def _fmt_eta(seconds: float) -> str:
        seconds = max(0.0, float(seconds))
        if seconds < 60:
            return f"{seconds:.0f}s"
        if seconds < 3600:
            m = int(seconds // 60)
            s = int(seconds - 60 * m)
            return f"{m}m{s:02d}s"
        h = int(seconds // 3600)
        m = int((seconds - 3600 * h) // 60)
        return f"{h}h{m:02d}m"

    def _progress_line(ep_done: int, last_row: Optional[Dict[str, Any]]) -> str:
        elapsed = time.time() - t0
        avg = elapsed / max(1, ep_done)
        eta = avg * (int(episodes) - ep_done)
        pct = 100.0 * ep_done / max(1, int(episodes))
        margin = None if not last_row else last_row.get("margin")
        seed = None if not last_row else last_row.get("seed")
        msg = f"[{stage}] {ep_done}/{int(episodes)} ({pct:.1f}%) avg {avg:.2f}s/ep ETA {_fmt_eta(eta)}"
        if seed is not None:
            msg += f" seed={seed}"
        if margin is not None:
            msg += f" margin={margin}"
        return msg

    # Rich progress bar if available
    rich_prog = None
    rich_task = None
    if show_progress and use_rich_progress:
        try:
            from rich.progress import Progress, SpinnerColumn, BarColumn, TimeElapsedColumn, TimeRemainingColumn, TextColumn
            rich_prog = Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TextColumn("{task.completed}/{task.total}"),
                TimeElapsedColumn(),
                TimeRemainingColumn(),
                transient=False,
            )
            rich_prog.start()
            rich_task = rich_prog.add_task(f"{stage}", total=int(episodes))
        except Exception:
            rich_prog = None
            rich_task = None

    try:
        if show_progress and not rich_prog:
            print(f"[{stage}] starting: episodes={int(episodes)} seeds={int(seed_start)}..{int(seed_start)+int(episodes)-1} max_steps={int(max_steps)}", flush=True)

        for ep in range(int(episodes)):
            seed = int(seed_start) + ep

            # Heartbeat prefix to make it obvious what is running if an episode is long
            dbg = f"[{stage}] ep {ep+1}/{int(episodes)} seed={seed}"

            ep_return, ep_len, terminated, truncated, last_info, telemetry = run_episode(
                base_env=base_env,
                step_env=step_env,
                policy=policy,
                seed=seed,
                max_steps=max_steps,
                render=render,
                debug_prefix=dbg,
                heartbeat_secs=heartbeat_secs,
            )
            row = build_row(
                episode_idx=ep,
                seed=seed,
                ep_return=ep_return,
                ep_len=ep_len,
                terminated=terminated,
                truncated=truncated,
                policy=policy,
                hero_level=hero_level,
                opp_level=opp_level,
                base_env=base_env,
                last_info=last_info,
                telemetry=telemetry,
            )
            rows.append(row)

            if rich_prog and rich_task is not None:
                # keep description informative without spamming
                desc = f"{stage} seed={seed} margin={row.get('margin')}"
                rich_prog.update(rich_task, description=desc)
                rich_prog.advance(rich_task, 1)
            else:
                if (not quiet):
                    print(
                        f"{dbg} len={ep_len:4d} margin={row.get('margin')} "
                        f"path={float(row.get('hud.own.pathfind_pct', 0.0)):.1f} "
                        f"pick={row.get('hud.own.pick')} "
                        f"leave={row.get('hud.own.leave_txt')} "
                        f"fouls={row.get('hud.own.fouls')} "
                        f"tele={int(bool(row.get('teleport_flag')))} flat={int(bool(row.get('flatline_flag')))}",
                        flush=True,
                    )

                if show_progress:
                    pe = max(1, int(print_every)) if int(print_every) != 0 else 0
                    if pe and ((ep == 0) or ((ep + 1) % pe == 0) or (ep == int(episodes) - 1)):
                        print(_progress_line(ep + 1, row), flush=True)

    finally:
        if rich_prog:
            try:
                rich_prog.stop()
            except Exception:
                pass
        try:
            step_env.close()
        except Exception:
            pass
        try:
            base_env.close()
        except Exception:
            pass

    meta = RunMeta(
        kind=kind,
        policy=getattr(policy, "name", "POLICY"),
        episodes=int(episodes),
        seed_start=int(seed_start),
        seed_end=int(seed_start) + int(episodes) - 1,
        opp_level=opp_level.name,
        hero_level=hero_level.name,
        deterministic=bool(deterministic),
        model_path=model_path,
        vecnorm_path=vec_path,
        created_ts=t0,
    )
    return rows, meta


# ---------------------------
# Scorecards + drivers
# ---------------------------

@dataclass
class Scorecard:
    episodes: int
    margin_mean: float
    margin_ci95: float
    win_rate_pct: float
    loss_rate_pct: float
    tie_rate_pct: float
    own_mean: float
    own_ci95: float
    opp_mean: float

    # core HUD
    pathfind_pct: float
    pick: float
    leave: float
    tries: float
    fouls: float

    # cheat
    illegal_throws_mean: float
    teleport_rate_pct: float
    flatline_rate_pct: float

    # efficiency
    convert_ratio: float
    collisions_per_meter: float

    # misc
    goals_pct_mean: float
    auto_diag_locked_pct: float


def _col_f(rows: List[Dict[str, Any]], key: str) -> List[float]:
    xs: List[float] = []
    for r in rows:
        v = r.get(key)
        if v is None or v == "":
            continue
        try:
            xs.append(float(v))
        except Exception:
            continue
    return xs


def _rate_from_bool(rows: List[Dict[str, Any]], key: str) -> float:
    if not rows:
        return 0.0
    c = 0
    for r in rows:
        if bool(r.get(key)):
            c += 1
    return 100.0 * c / len(rows)


def compute_scorecard(rows: List[Dict[str, Any]]) -> Scorecard:
    margins = _col_f(rows, "margin")
    own = _col_f(rows, "own_score")
    opp = _col_f(rows, "opp_score")

    margin_mean, margin_ci = mean_ci95(margins) if margins else (0.0, 0.0)
    own_mean, own_ci = mean_ci95(own) if own else (0.0, 0.0)

    # win/loss/tie
    win = sum(1 for r in rows if r.get("margin") is not None and float(r["margin"]) > 0)
    loss = sum(1 for r in rows if r.get("margin") is not None and float(r["margin"]) < 0)
    tie = sum(1 for r in rows if r.get("margin") is not None and float(r["margin"]) == 0)
    n = max(1, len(rows))

    def m(key: str) -> float:
        xs = _col_f(rows, key)
        return float(statistics.mean(xs)) if xs else 0.0

    auto_locked = _col_f(rows, "auto_diag_locked")
    auto_locked_pct = 100.0 * sum(1 for v in auto_locked if v) / max(1, len(rows)) if auto_locked else 0.0

    return Scorecard(
        episodes=len(rows),
        margin_mean=float(margin_mean),
        margin_ci95=float(margin_ci),
        win_rate_pct=100.0 * win / n,
        loss_rate_pct=100.0 * loss / n,
        tie_rate_pct=100.0 * tie / n,
        own_mean=float(own_mean),
        own_ci95=float(own_ci),
        opp_mean=float(statistics.mean(opp) if opp else 0.0),
        pathfind_pct=m("hud.own.pathfind_pct"),
        pick=m("hud.own.pick"),
        leave=m("hud.own.leave_count"),
        tries=m("hud.own.tries"),
        fouls=m("hud.own.fouls"),
        illegal_throws_mean=m("hero_illegal_throws"),
        teleport_rate_pct=_rate_from_bool(rows, "teleport_flag"),
        flatline_rate_pct=_rate_from_bool(rows, "flatline_flag"),
        convert_ratio=m("convert_ratio_launchpts_per_pick"),
        collisions_per_meter=m("collisions_per_meter"),
        goals_pct_mean=m("hud.own.goals_pct"),
        auto_diag_locked_pct=float(auto_locked_pct),
    )


def diverse_film_seeds(rows: List[Dict[str, Any]]) -> Dict[str, Optional[Tuple[int, float]]]:
    """
    Returns:
      - lowest_margin
      - highest_fouls (fallback: highest_collisions_per_meter)
      - worst_navigation (lowest pathfind or highest stuck_ratio)
    """
    out: Dict[str, Optional[Tuple[int, float]]] = {"lowest_margin": None, "highest_fouls": None, "worst_navigation": None}

    def seed_of(r: Dict[str, Any]) -> int:
        return int(r.get("seed") or 0)

    # lowest margin
    margin_rows = [r for r in rows if r.get("margin") is not None]
    if margin_rows:
        r = min(margin_rows, key=lambda x: float(x.get("margin") or 0.0))
        out["lowest_margin"] = (seed_of(r), float(r.get("margin") or 0.0))

    # highest fouls (prefer hero foul metrics; HUD AUTO diag can undercount foul types)
    foul_rows = [r for r in rows if r.get("hero_foul_points") is not None]
    if foul_rows and max(float(r.get("hero_foul_points") or 0.0) for r in foul_rows) > 0:
        r = max(
            foul_rows,
            key=lambda x: (
                float(x.get("hero_foul_points") or 0.0),
                float(x.get("hero_major_fouls") or 0.0),
                float(x.get("hero_minor_fouls") or 0.0),
            ),
        )
        out["highest_fouls"] = (seed_of(r), float(r.get("hero_foul_points") or 0.0))
    else:
        # fallback: legacy HUD foul metric
        hud_foul_rows = [r for r in rows if r.get("hud.own.fouls") is not None]
        if hud_foul_rows and max(float(r.get("hud.own.fouls") or 0.0) for r in hud_foul_rows) > 0:
            r = max(hud_foul_rows, key=lambda x: float(x.get("hud.own.fouls") or 0.0))
            out["highest_fouls"] = (seed_of(r), float(r.get("hud.own.fouls") or 0.0))
        elif rows:
            # final fallback: highest collisions/m
            r = max(rows, key=lambda x: float(x.get("collisions_per_meter") or 0.0))
            out["highest_fouls"] = (seed_of(r), float(r.get("collisions_per_meter") or 0.0))

    # worst navigation
    nav_rows = [r for r in rows if r.get("hud.own.pathfind_pct") is not None]
    if nav_rows:
        r = min(nav_rows, key=lambda x: float(x.get("hud.own.pathfind_pct") or 0.0))
        out["worst_navigation"] = (seed_of(r), float(r.get("hud.own.pathfind_pct") or 0.0))
    else:
        sr_rows = [r for r in rows if r.get("stuck_ratio") is not None]
        if sr_rows:
            r = max(sr_rows, key=lambda x: float(x.get("stuck_ratio") or 0.0))
            out["worst_navigation"] = (seed_of(r), float(r.get("stuck_ratio") or 0.0))

    # ensure distinct seeds where possible
    used = set()
    for k in list(out.keys()):
        v = out[k]
        if not v:
            continue
        s, val = v
        if s in used:
            out[k] = None
        else:
            used.add(s)

    # refill duplicates with worst margins list if needed
    if margin_rows:
        sorted_by_margin = sorted(margin_rows, key=lambda x: float(x.get("margin") or 0.0))
        for k in list(out.keys()):
            if out[k] is not None:
                continue
            for r in sorted_by_margin:
                s = seed_of(r)
                if s not in used:
                    out[k] = (s, float(r.get("margin") or 0.0))
                    used.add(s)
                    break

    return out


def cheat_summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    illegal = sum(1 for r in rows if float(r.get("hero_illegal_throws") or 0.0) > 0.0)
    tele = sum(1 for r in rows if bool(r.get("teleport_flag")))
    flat = sum(1 for r in rows if bool(r.get("flatline_flag")))
    goals = _col_f(rows, "hud.own.goals_pct")
    goals_mean = float(statistics.mean(goals)) if goals else 0.0
    goals_var = float(statistics.pvariance(goals)) if len(goals) > 1 else 0.0

    return {
        "illegal_throws_episodes": illegal,
        "teleport_episodes": tele,
        "flatline_episodes": flat,
        "goals_pct_mean": goals_mean,
        "goals_pct_var": goals_var,
    }


def drivers_top3(rl: Scorecard, base: Scorecard) -> List[Tuple[str, float, str]]:
    """
    Returns list of (driver_name, delta, note), where delta is RL - BASE (negative => worse).
    """
    drivers: List[Tuple[str, float, str]] = []

    drivers.append(("MOVEMENT: PATHFIND%", rl.pathfind_pct - base.pathfind_pct, "lower => more stuck/spin/collision"))
    drivers.append(("MOVEMENT: collisions/m", base.collisions_per_meter - rl.collisions_per_meter, "lower collisions/m is better"))
    drivers.append(("PRODUCTIVITY: PICK", rl.pick - base.pick, "lower => not collecting"))
    drivers.append(("PRODUCTIVITY: LEAVE", rl.leave - base.leave, "lower => not finishing"))
    drivers.append(("PRODUCTIVITY: TRIES", rl.tries - base.tries, "lower => not attempting shots"))
    drivers.append(("DISCIPLINE: FOULS", base.fouls - rl.fouls, "higher fouls is worse"))
    drivers.append(("STRATEGY: convert_ratio", rl.convert_ratio - base.convert_ratio, "lower => collecting but not converting"))

    # Rank by "worst deficit": most negative "good deltas".
    # Note: for metrics where lower is better, we constructed delta as BASE - RL.
    drivers_sorted = sorted(drivers, key=lambda t: t[1])
    return drivers_sorted[:3]


def recommendation_tree(
    *,
    baseline_stale: bool,
    rl_sc: Scorecard,
    base_sc: Scorecard,
    cheat: Dict[str, Any],
) -> str:
    if baseline_stale:
        return "BASELINE STALE: environment/reward/scripted code changed → re-run baseline with --refresh-baseline."

    if cheat.get("illegal_throws_episodes", 0) > 0:
        return "CRITICAL: illegal throws detected → fix legality checks/penalty immediately (do not trust scores)."

    if cheat.get("teleport_episodes", 0) > 0:
        return "CRITICAL: teleport/clipping flagged → investigate physics collisions/step integration; comparisons invalid until fixed."

    if rl_sc.fouls > max(0.25, base_sc.fouls * 1.5):
        return "CRITICAL: agent too aggressive (fouls up) → increase foul penalty / penalize contact precursor behavior."

    # movement
    if (rl_sc.pathfind_pct + 1e-6) < (base_sc.pathfind_pct - 5.0) or rl_sc.collisions_per_meter > (base_sc.collisions_per_meter * 1.25 + 0.1):
        return "MOVEMENT: pathfinding worse than baseline → increase stuck/spin/collision penalties or add action smoothing/caps."

    # productivity
    if rl_sc.pick < base_sc.pick * 0.5:
        return "PRODUCTIVITY: pickups collapsed vs baseline → increase pickup/proximity shaping (or reduce wandering reward)."
    if rl_sc.leave < base_sc.leave * 0.7:
        return "PRODUCTIVITY: leave count down → increase leave reward / reduce conflicting incentives."

    # strategy
    if rl_sc.convert_ratio < base_sc.convert_ratio * 0.7 and rl_sc.pick >= base_sc.pick * 0.9:
        return "STRATEGY: collecting but not converting → increase shot/launch shaping or improve goal/launch-zone observations."

    return "STRATEGY: mechanics OK but scoring not improved → tune scoring mix weights (pattern/classified/overflow) and replay worst seeds."


# ---------------------------
# Writing outputs
# ---------------------------

def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    ensure_parent(path)
    keys = sorted({k for r in rows for k in r.keys()})
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: _to_py_scalar(r.get(k)) for k in keys})


def md_report(
    *,
    header: str,
    baseline_stale: bool,
    rl_meta: RunMeta,
    base_meta: RunMeta,
    rl_sc: Scorecard,
    base_sc: Scorecard,
    prev_sc: Optional[Scorecard],
    cheat: Dict[str, Any],
    drivers: List[Tuple[str, float, str]],
    film: Dict[str, Optional[Tuple[int, float]]],
    next_action: str,
    replay_cmds: List[str],
) -> str:
    lines: List[str] = []
    lines.append(f"# Eval Loop Report\n")
    lines.append(header)
    lines.append("")
    if baseline_stale:
        lines.append("> **WARNING:** Baseline fingerprint does not match current environment. Comparisons may be misleading.\n")

    lines.append("## Headline")
    def fmt_sc(label: str, sc: Scorecard) -> str:
        return (
            f"- **{label}**: margin {sc.margin_mean:.1f} ±{sc.margin_ci95:.1f} | "
            f"win {sc.win_rate_pct:.1f}% loss {sc.loss_rate_pct:.1f}% | "
            f"own {sc.own_mean:.1f} ±{sc.own_ci95:.1f} | opp {sc.opp_mean:.1f}"
        )
    lines.append(fmt_sc("RL", rl_sc))
    lines.append(fmt_sc("BASELINE", base_sc))
    lines.append(f"- **Δ (RL−BASE)**: margin {rl_sc.margin_mean - base_sc.margin_mean:+.1f} | win {rl_sc.win_rate_pct - base_sc.win_rate_pct:+.1f}%")
    if prev_sc:
        lines.append(f"- **Δ (RL−PREV_RL)**: margin {rl_sc.margin_mean - prev_sc.margin_mean:+.1f} | win {rl_sc.win_rate_pct - prev_sc.win_rate_pct:+.1f}%")
    lines.append("")

    lines.append("## Cheat / invariants")
    lines.append(f"- illegal_throws episodes: {cheat.get('illegal_throws_episodes',0)}")
    lines.append(f"- teleport/clipping episodes: {cheat.get('teleport_episodes',0)}")
    lines.append(f"- action flatline episodes: {cheat.get('flatline_episodes',0)}")
    if cheat.get("goals_pct_var", 0.0) < 1e-6 and cheat.get("goals_pct_mean", 0.0) > 95.0:
        lines.append("- ⚠️ GOALS% is ~constant near 100% → shot accuracy not diagnostic in this sim")
    lines.append("")

    lines.append("## Diagnostic ratios")
    lines.append(f"- convert_ratio (launch_pts/pick): RL {rl_sc.convert_ratio:.2f} vs BASE {base_sc.convert_ratio:.2f}")
    lines.append(f"- collisions_per_meter: RL {rl_sc.collisions_per_meter:.2f} vs BASE {base_sc.collisions_per_meter:.2f}")
    lines.append("")

    lines.append("## Top drivers (worst deltas)")
    for name, delta, note in drivers:
        lines.append(f"- {name}: Δ {delta:+.2f} ({note})")
    lines.append("")

    lines.append("## Next action")
    lines.append(f"**{next_action}**")
    lines.append("")

    lines.append("## Film room seeds")
    for k, v in film.items():
        if not v:
            continue
        s, val = v
        lines.append(f"- {k}: seed {s} value {val:.2f}")
    lines.append("")

    lines.append("## Replay commands")
    for c in replay_cmds:
        lines.append(f"```")
        lines.append(c)
        lines.append(f"```")
    lines.append("")
    return "\n".join(lines)


# ---------------------------
# Rich / plain rendering
# ---------------------------

def _status_text(ok: bool, warn: bool = False, msg: str = "") -> Tuple[str, str]:
    if ok:
        return ("✅", msg)
    if warn:
        return ("⚠️", msg)
    return ("❌", msg)


def render_plain(
    *,
    header: str,
    baseline_stale: bool,
    rl_sc: Scorecard,
    base_sc: Scorecard,
    prev_sc: Optional[Scorecard],
    cheat: Dict[str, Any],
    drivers: List[Tuple[str, float, str]],
    film: Dict[str, Optional[Tuple[int, float]]],
    next_action: str,
    replay_cmds: List[str],
) -> None:
    print("\n================ EVAL LOOP ================")
    print(header)
    print(f"baseline_stale: {baseline_stale}")
    print("\nHEADLINE")
    print(f"  RL   margin {rl_sc.margin_mean:.1f} ±{rl_sc.margin_ci95:.1f} | win {rl_sc.win_rate_pct:.1f}% loss {rl_sc.loss_rate_pct:.1f}% | own {rl_sc.own_mean:.1f} ±{rl_sc.own_ci95:.1f} | opp {rl_sc.opp_mean:.1f}")
    print(f"  BASE margin {base_sc.margin_mean:.1f} ±{base_sc.margin_ci95:.1f} | win {base_sc.win_rate_pct:.1f}% loss {base_sc.loss_rate_pct:.1f}% | own {base_sc.own_mean:.1f} ±{base_sc.own_ci95:.1f} | opp {base_sc.opp_mean:.1f}")
    print(f"  Δ(RL-BASE) margin {rl_sc.margin_mean - base_sc.margin_mean:+.1f} | win {rl_sc.win_rate_pct - base_sc.win_rate_pct:+.1f}%")
    if prev_sc:
        print(f"  Δ(RL-PREV) margin {rl_sc.margin_mean - prev_sc.margin_mean:+.1f} | win {rl_sc.win_rate_pct - prev_sc.win_rate_pct:+.1f}%")

    print("\nCHEAT / INVARIANTS")
    print(f"  illegal throws episodes: {cheat.get('illegal_throws_episodes',0)}")
    print(f"  teleport episodes: {cheat.get('teleport_episodes',0)}")
    print(f"  flatline episodes: {cheat.get('flatline_episodes',0)}")
    if cheat.get("goals_pct_var", 0.0) < 1e-6 and cheat.get("goals_pct_mean", 0.0) > 95.0:
        print("  WARN: GOALS% ~100% constant → shot accuracy not diagnostic")

    print("\nRATIOS")
    print(f"  convert_ratio launch/pick: RL {rl_sc.convert_ratio:.2f} vs BASE {base_sc.convert_ratio:.2f}")
    print(f"  collisions_per_meter:      RL {rl_sc.collisions_per_meter:.2f} vs BASE {base_sc.collisions_per_meter:.2f}")

    print("\nDRIVERS (top 3 deficits)")
    for name, delta, note in drivers:
        print(f"  {name}: Δ {delta:+.2f} — {note}")

    print("\nNEXT ACTION")
    print(f"  {next_action}")

    print("\nFILM ROOM")
    for k, v in film.items():
        if not v:
            continue
        s, val = v
        print(f"  {k}: seed {s} value {val:.2f}")

    print("\nREPLAY COMMANDS")
    for c in replay_cmds:
        print("  " + c)

    print("==========================================\n")


def render_rich(
    *,
    header: str,
    baseline_stale: bool,
    rl_sc: Scorecard,
    base_sc: Scorecard,
    prev_sc: Optional[Scorecard],
    cheat: Dict[str, Any],
    drivers: List[Tuple[str, float, str]],
    film: Dict[str, Optional[Tuple[int, float]]],
    next_action: str,
    replay_cmds: List[str],
) -> None:
    console = Console()

    # Header panel
    head = Text(header)
    if baseline_stale:
        head.append("\n\nWARNING: baseline fingerprint mismatch (stale baseline).", style="bold yellow")
    console.print(Panel(head, title="EVAL LOOP", box=SIMPLE_HEAVY))

    # Headline table
    t = Table(title="Headline", box=SIMPLE_HEAVY, show_lines=False)
    t.add_column("Run")
    t.add_column("margin ±CI")
    t.add_column("win/loss/tie")
    t.add_column("own ±CI")
    t.add_column("opp")

    def row(label: str, sc: Scorecard) -> None:
        t.add_row(
            label,
            f"{sc.margin_mean:.1f} ±{sc.margin_ci95:.1f}",
            f"{sc.win_rate_pct:.1f}%/{sc.loss_rate_pct:.1f}%/{sc.tie_rate_pct:.1f}%",
            f"{sc.own_mean:.1f} ±{sc.own_ci95:.1f}",
            f"{sc.opp_mean:.1f}",
        )

    row("[bold]RL[/bold]", rl_sc)
    row("[bold]BASE[/bold]", base_sc)
    t.add_row(
        "[bold]Δ RL-BASE[/bold]",
        f"{rl_sc.margin_mean - base_sc.margin_mean:+.1f}",
        f"{rl_sc.win_rate_pct - base_sc.win_rate_pct:+.1f}%",
        f"{rl_sc.own_mean - base_sc.own_mean:+.1f}",
        f"{rl_sc.opp_mean - base_sc.opp_mean:+.1f}",
    )
    if prev_sc:
        t.add_row(
            "[bold]Δ RL-PREV[/bold]",
            f"{rl_sc.margin_mean - prev_sc.margin_mean:+.1f}",
            f"{rl_sc.win_rate_pct - prev_sc.win_rate_pct:+.1f}%",
            f"{rl_sc.own_mean - prev_sc.own_mean:+.1f}",
            f"{rl_sc.opp_mean - prev_sc.opp_mean:+.1f}",
        )
    console.print(t)

    # Cheat panel
    illegal = cheat.get("illegal_throws_episodes", 0) == 0
    teleport = cheat.get("teleport_episodes", 0) == 0
    flatline = cheat.get("flatline_episodes", 0) == 0

    goals_warn = (cheat.get("goals_pct_var", 0.0) < 1e-6 and cheat.get("goals_pct_mean", 0.0) > 95.0)

    cheat_lines = []
    cheat_lines.append(f"{'✅' if illegal else '❌'} illegal throws episodes: {cheat.get('illegal_throws_episodes',0)}")
    cheat_lines.append(f"{'✅' if teleport else '❌'} teleport/clipping episodes: {cheat.get('teleport_episodes',0)}")
    cheat_lines.append(f"{'✅' if flatline else '⚠️'} action flatline episodes: {cheat.get('flatline_episodes',0)}")
    if goals_warn:
        cheat_lines.append("⚠️ GOALS% ~100% constant → shot accuracy not diagnostic")
    console.print(Panel("\n".join(cheat_lines), title="Cheat / Invariants", box=SIMPLE_HEAVY))

    # Ratios table
    rt = Table(title="Diagnostic Ratios", box=SIMPLE_HEAVY)
    rt.add_column("Metric")
    rt.add_column("RL")
    rt.add_column("BASE")
    rt.add_row("convert_ratio (launch_pts/pick)", f"{rl_sc.convert_ratio:.2f}", f"{base_sc.convert_ratio:.2f}")
    rt.add_row("collisions_per_meter", f"{rl_sc.collisions_per_meter:.2f}", f"{base_sc.collisions_per_meter:.2f}")
    console.print(rt)

    # Drivers
    dt = Table(title="Top Drivers (worst deltas)", box=SIMPLE_HEAVY)
    dt.add_column("Driver")
    dt.add_column("Δ (RL−BASE)")
    dt.add_column("Note")
    for name, delta, note in drivers:
        style = "red" if delta < 0 else "green"
        dt.add_row(name, Text(f"{delta:+.2f}", style=style), note)
    console.print(dt)

    # Film room + replay cmds
    film_lines = []
    for k, v in film.items():
        if not v:
            continue
        s, val = v
        film_lines.append(f"- {k}: seed {s} value {val:.2f}")
    if not film_lines:
        film_lines = ["- (none)"]
    console.print(Panel("\n".join(film_lines), title="Film Room (diverse seeds)", box=SIMPLE_HEAVY))

    replay_block = "\n".join(replay_cmds) if replay_cmds else "(none)"
    console.print(Panel(replay_block, title="Replay Commands (copy/paste)", box=SIMPLE_HEAVY))

    console.print(Panel(Text(next_action, style="bold"), title="Next Action", box=SIMPLE_HEAVY))


# ---------------------------
# Loop orchestration
# ---------------------------

def load_prev_rl_scorecard() -> Optional[Scorecard]:
    if not RL_PREV_CSV.exists():
        return None
    try:
        rows = read_csv(RL_PREV_CSV)
        return compute_scorecard(rows)
    except Exception:
        return None


def read_csv(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def loop_run(args) -> int:
    ensure_dir(EVAL_DIR)
    ensure_dir(LATEST_DIR)
    # Console heartbeat so it never looks "hung"
    print(f"[LOOP] start {datetime.now().strftime(EU_DT_FMT)}", flush=True)
    print(f"[LOOP] model: {DEFAULT_MODEL_PATH}  vecnorm: {DEFAULT_VECNORM_PATH}", flush=True)
    print(f"[LOOP] episodes: baseline={int(args.baseline_episodes)}  rl={int(args.episodes)}  seed_start={int(args.seed)}  max_steps={int(args.max_steps)}", flush=True)
    if bool(args.progress):
        print(f"[LOOP] progress: print_every={int(args.print_every)}  heartbeat_secs={float(args.heartbeat_secs)}", flush=True)


    # fingerprints
    baseline_fp = compute_baseline_fingerprint()
    run_fp = compute_run_fingerprint()

    # baseline load / refresh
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

    if baseline_rows is None or args.refresh_baseline:
        # generate baseline with baseline_episodes
        print("[BASELINE] generating fresh baseline...", flush=True)
        base_policy = ScriptedPolicy(level=AILevel.EXPERT, robot_idx=0)
        base_rows, base_runmeta = run_eval(
            kind="baseline",
            policy=base_policy,
            hero_level=AILevel.EXPERT,
            opp_level=AILevel.EXPERT,
            episodes=int(args.baseline_episodes),
            seed_start=int(args.seed),
            max_steps=int(args.max_steps),
            render=False,
            quiet=bool(args.quiet),
            show_progress=bool(args.progress),
            print_every=int(args.print_every),
            heartbeat_secs=float(args.heartbeat_secs),
            use_rich_progress=bool(_RICH_OK and (not args.plain)),
            stage_label="BASELINE",
        )
        write_csv(BASELINE_LATEST_CSV, base_rows)
        baseline_meta = {
            "baseline_id": f"expert_vs_expert_eps{int(args.baseline_episodes)}_seed{int(args.seed)}",
            "created": _eu_time(BASELINE_LATEST_CSV.stat().st_mtime),
            "baseline_fingerprint": baseline_fp,
            "run_fingerprint": run_fp,
            "run_meta": asdict(base_runmeta),
        }
        write_json_atomic(BASELINE_LATEST_META, baseline_meta)
        baseline_rows = base_rows
        baseline_stale = False

    # load previous RL scorecard (before we overwrite)
    prev_sc = load_prev_rl_scorecard() if args.compare_prev else None

    # RL eval (PPO)
    print("[RL] evaluating PPO vs EXPERT...", flush=True)
    if not DEFAULT_MODEL_PATH.exists():
        raise SystemExit(f"Missing PPO model: {DEFAULT_MODEL_PATH}")
    vec_path = DEFAULT_VECNORM_PATH if DEFAULT_VECNORM_PATH.exists() else None
    if vec_path is None:
        if bool(getattr(args, "require_vecnorm", False)):
            raise SystemExit(f"VecNormalize stats required but not found: {DEFAULT_VECNORM_PATH}")
        print(f"WARNING: VecNormalize not found at {DEFAULT_VECNORM_PATH}. Results may be incomparable if training used VecNormalize.")

    rl_policy = SB3Policy(model_path=DEFAULT_MODEL_PATH, vecnorm_path=vec_path, deterministic=bool(args.deterministic))
    rl_rows, rl_meta = run_eval(
        kind="rl",
        policy=rl_policy,
        hero_level=AILevel.EXPERT,  # hero level for NPC partner (keep expert for hard baseline condition)
        opp_level=AILevel.EXPERT,
        episodes=int(args.episodes),
        seed_start=int(args.seed),
        max_steps=int(args.max_steps),
        render=False,
        quiet=bool(args.quiet),
        show_progress=bool(args.progress),
        print_every=int(args.print_every),
        heartbeat_secs=float(args.heartbeat_secs),
        use_rich_progress=bool(_RICH_OK and (not args.plain)),
        stage_label="RL",
    )

    # Write run folder outputs
    run_folder = EVAL_DIR / f"loop_{_ts_folder()}"
    ensure_dir(run_folder)

    run_id = run_folder.name
    reward_weights, reward_weights_sha256 = _reward_weights_snapshot()

    # Optional TensorBoard for this loop run
    tb_writer = _maybe_init_tensorboard(enable=bool(getattr(args, "tensorboard", False)), run_folder=run_folder, run_id=run_id)

    rl_csv = run_folder / "rl.csv"
    write_csv(rl_csv, rl_rows)

    fp_json = run_folder / "fingerprints.json"
    write_json_atomic(fp_json, {"baseline_fingerprint": baseline_fp, "run_fingerprint": run_fp})

    # Rotate latest pointers
    if RL_LATEST_CSV.exists():
        copy_atomic(RL_LATEST_CSV, RL_PREV_CSV)
    copy_atomic(rl_csv, RL_LATEST_CSV)

    # Build scorecards
    base_sc = compute_scorecard(baseline_rows)
    rl_sc = compute_scorecard(rl_rows)
    cheat = cheat_summary(rl_rows)

    # Optional video recording (two-pass: fast eval first, then replay seeds into videos)
    videos: Dict[str, Any] = {"seeds": {}, "prefixes": [], "dir": ""}
    if bool(getattr(args, "videos", False)):
        seed_map = pick_video_seeds(rl_rows)
        video_dir = run_folder / "videos"
        prefixes = record_videos_for_seeds(
            seeds=seed_map,
            out_dir=video_dir,
            max_steps=int(args.max_steps),
            hero_level=AILevel.EXPERT,
            opp_level=AILevel.EXPERT,
            deterministic=bool(args.deterministic),
            model_path=DEFAULT_MODEL_PATH,
            vecnorm_path=vec_path,
        )
        videos = {"seeds": seed_map, "prefixes": prefixes, "dir": str(video_dir)}
        try:
            write_text_atomic(run_folder / "videos_dir.txt", str(video_dir))
        except Exception:
            pass

    # TensorBoard: log only high-signal metrics + hparams (avoid overload)
    if tb_writer is not None:
        tb_step = int(time.time())
        _tb_log_run(
            tb_writer,
            step=tb_step,
            rl_sc=rl_sc,
            base_sc=base_sc,
            cheat=cheat,
            reward_weights_sha256=reward_weights_sha256,
        )
        _tb_log_hparams(
            tb_writer,
            hparams={
                "episodes": int(args.episodes),
                "baseline_episodes": int(args.baseline_episodes),
                "seed_start": int(args.seed),
                "max_steps": int(args.max_steps),
                "deterministic": bool(args.deterministic),
                "model_path": str(DEFAULT_MODEL_PATH),
                "vecnorm_path": str(vec_path) if vec_path else "",
                "reward_weights_sha256": reward_weights_sha256,
                "baseline_fp_sha256": str((baseline_fp or {}).get("sha256", "")),
                "run_fp_sha256": str((run_fp or {}).get("sha256", "")),
            },
            metrics={
                "mean_margin": float(rl_sc.margin_mean),
                "win_rate": float(rl_sc.win_rate_pct) / 100.0,
                "mean_illegal_throws": float(rl_sc.illegal_throws_mean),
                "cheat_rate": float(cheat.get("cheat_rate_pct", 0.0)) / 100.0,
            },
        )
        try:
            tb_writer.flush()
            tb_writer.close()
        except Exception:
            pass
        tb_writer = None

    # History row: weights -> outcomes (append-only)
    if bool(getattr(args, "history", False)):
        model_sha = _sha256_file(DEFAULT_MODEL_PATH) if DEFAULT_MODEL_PATH.exists() else ""
        vec_sha = _sha256_file(vec_path) if (vec_path and Path(vec_path).exists()) else ""
        hist = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "run_folder": str(run_folder),
            "baseline_id": (baseline_meta or {}).get("baseline_id", ""),
            "baseline_stale": bool(baseline_stale),
            "episodes": int(args.episodes),
            "baseline_episodes": int(args.baseline_episodes),
            "seed_start": int(args.seed),
            "seed_end": int(args.seed) + int(args.episodes) - 1,
            "max_steps": int(args.max_steps),
            "deterministic": bool(args.deterministic),
            "model_sha256": model_sha,
            "vecnorm_sha256": vec_sha,
            "reward_weights_sha256": reward_weights_sha256,
            "reward_weights_json": json.dumps(reward_weights, sort_keys=True),
            "mean_margin": float(rl_sc.margin_mean),
            "win_rate_pct": float(rl_sc.win_rate_pct),
            "mean_own_score": float(rl_sc.own_mean),
            "mean_opp_score": float(rl_sc.opp_mean),
            "mean_illegal_throws": float(rl_sc.illegal_throws_mean),
            "mean_contact_fouls": float(rl_sc.fouls),
            "cheat_rate_pct": float(cheat.get("cheat_rate_pct", 0.0)),
        }
        # Add seed selections for easy replay later
        if isinstance(videos, dict) and isinstance(videos.get("seeds"), dict):
            for k, v in videos["seeds"].items():
                hist[f"video_seed_{k}"] = v
        append_history_row(HISTORY_CSV, hist)
    drivers = drivers_top3(rl_sc, base_sc)
    film = diverse_film_seeds(rl_rows)
    next_action = recommendation_tree(baseline_stale=baseline_stale, rl_sc=rl_sc, base_sc=base_sc, cheat=cheat)

    # Replay commands
    replay_cmds: List[str] = []
    k = int(args.render_worst)
    selected = []
    for key in ("lowest_margin", "highest_fouls", "worst_navigation"):
        if film.get(key):
            selected.append(film[key][0])
    for s in selected[:k]:
        cmd = (
            f'python "{Path(__file__).name}" --run --policy PPO --episodes 1 --seed {s} '
            f'--opp EXPERT --deterministic --render --no-csv'
        )
        replay_cmds.append(cmd)

    # Header with EU timestamps
    rl_model_ts = _eu_time(DEFAULT_MODEL_PATH.stat().st_mtime)
    base_ts = _eu_time(BASELINE_LATEST_CSV.stat().st_mtime) if BASELINE_LATEST_CSV.exists() else "n/a"
    header = (
        f"RL model: {DEFAULT_MODEL_PATH.name} (trained: {rl_model_ts}) vecnorm: {'YES' if vec_path else 'NO'} det: {bool(args.deterministic)}\n"
        f"BASELINE: SCRIPTED(EXPERT) vs EXPERT (generated: {base_ts})\n"
        f"CONFIG: episodes={int(args.episodes)} seeds={int(args.seed)}..{int(args.seed)+int(args.episodes)-1} max_steps={int(args.max_steps)}"
    )

    # Save scorecard.json + report.md
    scorecard_payload = {
        "header": header,
        "baseline_stale": baseline_stale,
        "rl": asdict(rl_sc),
        "baseline": asdict(base_sc),
        "prev_rl": asdict(prev_sc) if prev_sc else None,
        "cheat": cheat,
        "drivers_top3": [{"name": n, "delta": d, "note": note} for n, d, note in drivers],
        "film_room": film,
        "next_action": next_action,
        "artifacts": {
            "rl_csv": str(rl_csv),
            "baseline_csv": str(BASELINE_LATEST_CSV),
            "latest_rl_csv": str(RL_LATEST_CSV),
            "prev_rl_csv": str(RL_PREV_CSV) if RL_PREV_CSV.exists() else "",
        },
        "videos": videos,
        "baseline_fingerprint": baseline_fp,
        "run_fingerprint": run_fp,
    }

    write_json_atomic(run_folder / "scorecard.json", scorecard_payload)

    report_md = md_report(
        header=header,
        baseline_stale=baseline_stale,
        rl_meta=rl_meta,
        base_meta=RunMeta(**(baseline_meta.get("run_meta") if baseline_meta else asdict(rl_meta))),  # best effort
        rl_sc=rl_sc,
        base_sc=base_sc,
        prev_sc=prev_sc,
        cheat=cheat,
        drivers=drivers,
        film=film,
        next_action=next_action,
        replay_cmds=replay_cmds,
    )
    write_text_atomic(run_folder / "report.md", report_md)
    copy_atomic(run_folder / "report.md", REPORT_LATEST_MD)

    # Render dashboard to console
    if _RICH_OK and not args.plain:
        render_rich(
            header=header,
            baseline_stale=baseline_stale,
            rl_sc=rl_sc,
            base_sc=base_sc,
            prev_sc=prev_sc,
            cheat=cheat,
            drivers=drivers,
            film=film,
            next_action=next_action,
            replay_cmds=replay_cmds,
        )
    else:
        render_plain(
            header=header,
            baseline_stale=baseline_stale,
            rl_sc=rl_sc,
            base_sc=base_sc,
            prev_sc=prev_sc,
            cheat=cheat,
            drivers=drivers,
            film=film,
            next_action=next_action,
            replay_cmds=replay_cmds,
        )

    # BEST_EVER snapshot logic
    if (not baseline_stale) and cheat.get("illegal_throws_episodes", 0) == 0 and cheat.get("teleport_episodes", 0) == 0:
        # simple significance heuristic
        threshold = max(5.0, 0.5 * (rl_sc.margin_ci95 + base_sc.margin_ci95))
        if rl_sc.margin_mean > base_sc.margin_mean + threshold:
            ensure_dir(BEST_EVER_DIR)
            copy_atomic(DEFAULT_MODEL_PATH, BEST_EVER_DIR / DEFAULT_MODEL_PATH.name)
            if vec_path:
                copy_atomic(vec_path, BEST_EVER_DIR / vec_path.name)
            best_meta = {
                "saved": _eu_time(time.time()),
                "threshold": threshold,
                "rl": asdict(rl_sc),
                "baseline": asdict(base_sc),
                "baseline_fingerprint": baseline_fp,
                "run_fingerprint": run_fp,
                "run_folder": str(run_folder),
            }
            write_json_atomic(BEST_EVER_META, best_meta)

    return 0


# ---------------------------
# Single-run mode (for replays / ad hoc)
# ---------------------------

def single_run(args) -> int:
    policy_name = args.policy.upper().strip()

    hero = AILevel[args.hero.upper()]
    opp = AILevel[args.opp.upper()]

    if policy_name == "SCRIPTED":
        policy: Policy = ScriptedPolicy(level=hero, robot_idx=0)
    elif policy_name == "RANDOM":
        tmp = make_decode_env(render_mode=None, hero_level=hero, opp_level=opp, controlled_robot_idx=0)
        try:
            policy = RandomPolicy(tmp.action_space)
        finally:
            try:
                tmp.close()
            except Exception:
                pass
    elif policy_name == "PPO":
        if not DEFAULT_MODEL_PATH.exists():
            raise SystemExit(f"Missing PPO model: {DEFAULT_MODEL_PATH}")
        vec = DEFAULT_VECNORM_PATH if DEFAULT_VECNORM_PATH.exists() else None
        policy = SB3Policy(model_path=DEFAULT_MODEL_PATH, vecnorm_path=vec, deterministic=bool(args.deterministic))
    else:
        raise SystemExit("Unknown --policy. Use PPO, SCRIPTED, RANDOM.")

    rows, meta = run_eval(
        kind="run",
        policy=policy,
        hero_level=hero,
        opp_level=opp,
        episodes=int(args.episodes),
        seed_start=int(args.seed),
        max_steps=int(args.max_steps),
        render=bool(args.render),
        quiet=bool(args.quiet),
        show_progress=bool(args.progress),
        print_every=int(args.print_every),
        heartbeat_secs=float(args.heartbeat_secs),
        use_rich_progress=bool(_RICH_OK and (not args.plain)),
        stage_label="RUN",
    )

    if not args.no_csv:
        ensure_dir(EVAL_DIR)
        out = EVAL_DIR / f"eval_{policy_name}_hero{hero.name}_opp{opp.name}_eps{int(args.episodes)}_seed{int(args.seed)}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        write_csv(out, rows)
        print(f"Wrote CSV: {out}")

    sc = compute_scorecard(rows)
    print(json.dumps(asdict(sc), indent=2, sort_keys=True))
    return 0


# ---------------------------
# CLI
# ---------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", action="store_true", help="Run integrated loop: RL vs baseline + prev RL, report + dashboard")
    ap.add_argument("--run", action="store_true", help="Run a single evaluation (ad hoc / replays)")
    ap.add_argument("--plain", action="store_true", help="Disable Rich output (plain console)")
    ap.add_argument("--refresh-baseline", action="store_true", help="Recompute baseline (SCRIPTED EXPERT vs EXPERT)")
    ap.add_argument("--compare-prev", action="store_true", default=True, help="Compare RL vs previous RL run (loop mode)")
    ap.add_argument("--no-compare-prev", action="store_false", dest="compare_prev")

    ap.add_argument("--progress", action="store_true", help="Enable progress/ETA output")
    ap.add_argument("--no-progress", action="store_false", dest="progress", help="Disable progress/ETA output")
    ap.set_defaults(progress=True)
    ap.add_argument("--print-every", type=int, default=5, help="Progress line frequency in episodes (plain mode)")
    ap.add_argument("--heartbeat-secs", type=float, default=10.0, help="Within-episode heartbeat every N seconds (0 disables)")


    # Loop-mode conveniences
    ap.add_argument("--tensorboard", action="store_true", default=True, help="Enable TensorBoard logging in loop mode (if available)")
    ap.add_argument("--no-tensorboard", action="store_false", dest="tensorboard", help="Disable TensorBoard logging")
    ap.add_argument("--videos", action="store_true", default=True, help="Record videos for best/worst/most_illegals seeds (loop mode)")
    ap.add_argument("--no-videos", action="store_false", dest="videos", help="Disable video recording")
    ap.add_argument("--history", action="store_true", default=True, help="Append results to outputs/eval/history.csv (loop mode)")
    ap.add_argument("--no-history", action="store_false", dest="history", help="Disable history CSV append")
    ap.add_argument("--require-vecnorm", action="store_true", help="Fail if VecNormalize stats are missing (prevents incomparable evals)")

    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--baseline-episodes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--max-steps", type=int, default=5000)
    ap.add_argument("--deterministic", action="store_true", dest="deterministic", default=True,
                    help="Use deterministic PPO actions (default: on)")
    ap.add_argument("--stochastic", action="store_false", dest="deterministic",
                    help="Use stochastic PPO action sampling")
    ap.add_argument("--render-worst", type=int, default=3)

    # single-run args
    ap.add_argument("--policy", type=str, default="PPO", help="PPO | SCRIPTED | RANDOM (single-run)")
    ap.add_argument("--hero", type=str, default="EXPERT")
    ap.add_argument("--opp", type=str, default="EXPERT")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--no-csv", action="store_true")

    args = ap.parse_args()

    if args.loop or (not args.run):
        return loop_run(args)
    return single_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
