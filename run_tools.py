"""Run Dojo/tools scripts from a single menu (Cursor-friendly).

- Open this file in Cursor and click Run.
- Works with Plan-B imports (no sys.path hacks) by running tools as modules: python -m tools.<name>.

Optional quality-of-life:
- Presets: numbered menu items that pre-fill common args for your workflows.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List


DOJO_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class ToolItem:
    label: str
    module: str
    desc: str


@dataclass(frozen=True)
class PresetItem:
    label: str
    module: str
    desc: str
    args: List[str]


TOOLS: List[ToolItem] = [
    ToolItem("DEMO (visual)", "tools.demo", "Run the interactive demo/visualization."),
    ToolItem("PLAY RL", "tools.play_rl", "Load a trained model and play an episode (if configured)."),
    ToolItem("EVAL MATRIX", "tools.eval_matrix", "Evaluate policies across a matrix of settings and output results."),
    ToolItem("EVAL SCRIPTED MATRIX", "tools.eval_scripted_matrix", "Evaluate scripted baselines across settings."),
    ToolItem("TRAIN PPO", "tools.train_ppo", "Train PPO (SB3), save model + vecnorm stats, log to TensorBoard."),
]

# ---------------------------------------------------------------------
# Presets: add your own common “one-click” runs here.
#
# IMPORTANT: I did not assume your exact CLI flags.
# These presets are intentionally conservative:
#   - they either run with no args
#   - or use very common flags if the tool supports them
#
# After you run a tool once, copy the exact args you used from the console
# and paste them into a PresetItem below.
# ---------------------------------------------------------------------
PRESETS: List[PresetItem] = [
    PresetItem(
        label="PLAY RL (no args)",
        module="tools.play_rl",
        desc="Runs play_rl with no args (uses its internal defaults).",
        args=[],
    ),
    PresetItem(
        label="EVAL MATRIX (no args)",
        module="tools.eval_matrix",
        desc="Runs eval_matrix with no args (uses its internal defaults).",
        args=[],
    ),
    PresetItem(
        label="EVAL SCRIPTED MATRIX (no args)",
        module="tools.eval_scripted_matrix",
        desc="Runs eval_scripted_matrix with no args (uses its internal defaults).",
        args=[],
    ),
    PresetItem(
        label="TRAIN PPO (no args)",
        module="tools.train_ppo",
        desc="Runs train_ppo with no args (uses its internal defaults).",
        args=[],
    ),
    # Example template (uncomment and fill in after you confirm supported flags):
    # PresetItem(
    #     label="PLAY RL (model + vecnorm)",
    #     module="tools.play_rl",
    #     desc="Example: explicit model + vecnormalize paths.",
    #     args=["--model", "outputs/models/decode_ppo.zip", "--vecnorm", "outputs/models/vec_normalize.pkl"],
    # ),
]


def _run_module(module_name: str, extra_args: List[str]) -> int:
    # Ensure cwd is Dojo root so relative paths behave consistently
    os.chdir(DOJO_ROOT)

    cmd = [sys.executable, "-m", module_name, *extra_args]
    print("\n============================================================")
    print("Running:", " ".join(shlex.quote(c) for c in cmd))
    print("Working dir:", str(DOJO_ROOT))
    print("============================================================\n")

    completed = subprocess.run(cmd, check=False)
    return int(completed.returncode)


def _print_menu() -> None:
    print("\n==================== DOJO TOOLS MENU ====================")
    n = 1
    for t in TOOLS:
        print(f"{n}) {t.label:22} ({t.module})")
        print(f"   - {t.desc}")
        n += 1

    if PRESETS:
        print("\n-------------------- PRESETS -----------------------------")
        for p in PRESETS:
            print(f"{n}) {p.label:22} ({p.module})")
            print(f"   - {p.desc}")
            if p.args:
                print("   - args:", " ".join(shlex.quote(a) for a in p.args))
            n += 1

    print("\nQ) Quit")
    print("=========================================================\n")


def _resolve_choice(choice: int) -> tuple[str, List[str], str]:
    """Return (module, args, label)."""
    if choice < 1:
        raise ValueError("Choice out of range")

    if choice <= len(TOOLS):
        t = TOOLS[choice - 1]
        return t.module, [], t.label

    preset_idx = choice - len(TOOLS) - 1
    if 0 <= preset_idx < len(PRESETS):
        p = PRESETS[preset_idx]
        return p.module, list(p.args), p.label

    raise ValueError("Choice out of range")


def main() -> None:
    while True:
        _print_menu()
        raw = input("Pick a number (or Q): ").strip().lower()

        if raw in ("q", "quit", "exit"):
            return

        if not raw.isdigit():
            print("Invalid choice. Enter a number or Q.")
            continue

        idx = int(raw)

        try:
            module_name, preset_args, label = _resolve_choice(idx)
        except ValueError:
            print("Out of range.")
            continue

        if preset_args:
            print("Preset args:", " ".join(shlex.quote(a) for a in preset_args))

        arg_line = input(f"Optional extra args for {label} (press Enter for none): ").strip()
        extra_args = shlex.split(arg_line) if arg_line else []

        code = _run_module(module_name, preset_args + extra_args)
        print(f"\n[{label}] finished with exit code: {code}\n")


if __name__ == "__main__":
    main()
