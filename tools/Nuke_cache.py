#!/usr/bin/env python3
"""
Dojo cleanup tool (Cursor/terminal friendly)

Deletes ONLY:
  1) All __pycache__ directories under the Dojo root (recursively)
  2) Any *.pyc files under the Dojo root (recursively)
  3) ALL contents inside outputs\\models (folder stays)

It prompts before deleting and then verifies that the targets are gone.

Run (from Dojo root):
  python .\\tools\\Nuke_pycache.py

Optional:
  python .\\tools\\Nuke_pycache.py --yes
  python .\\tools\\Nuke_pycache.py --dry-run
"""

from __future__ import annotations

import argparse
import os
import shutil
import stat
import sys
from pathlib import Path
from typing import List, Tuple


# Auto-detect: script lives at <dojo_root>/tools/Nuke_cache.py
_SCRIPT_DIR = Path(__file__).resolve().parent          # .../tools
_AUTO_ROOT  = _SCRIPT_DIR.parent                       # .../Dojo
DEFAULT_DOJO_ROOT   = str(_AUTO_ROOT)
DEFAULT_MODELS_DIR  = str(_AUTO_ROOT / "outputs" / "models")


def _norm_abs(p: Path) -> str:
    # Works for local + UNC paths on Windows
    return os.path.normcase(os.path.abspath(str(p)))


def _ensure_under(root: Path, target: Path) -> None:
    r = _norm_abs(root)
    t = _norm_abs(target)
    if t == r:
        return
    if not t.startswith(r + os.sep):
        raise RuntimeError(
            "SAFETY CHECK FAILED: refusing to delete outside root.\n"
            f"  root:   {root}\n"
            f"  target: {target}\n"
        )


def _chmod_writable(p: str) -> None:
    try:
        os.chmod(p, stat.S_IWRITE)
    except Exception:
        # Best-effort; if it fails we'll surface the original delete error
        pass


def _rmtree(path: Path) -> None:
    def onerror(func, p, exc_info):
        _chmod_writable(p)
        func(p)

    shutil.rmtree(path, onerror=onerror)


def _unlink(path: Path) -> None:
    try:
        path.unlink()
    except PermissionError:
        _chmod_writable(str(path))
        path.unlink()


def collect_targets(dojo_root: Path, models_dir: Path) -> Tuple[List[Path], List[Path], List[Path]]:
    pycache_dirs: List[Path] = []
    pyc_files: List[Path] = []

    # Faster and safer than Path.rglob on big network shares
    for dirpath, dirnames, filenames in os.walk(str(dojo_root), topdown=True):
        # Don't descend into __pycache__ (we'll delete it as a directory)
        if "__pycache__" in dirnames:
            pycache_dirs.append(Path(dirpath) / "__pycache__")
            dirnames[:] = [d for d in dirnames if d != "__pycache__"]

        # Only collect .pyc files outside __pycache__ (since those will vanish with the dir anyway)
        for fn in filenames:
            if fn.lower().endswith(".pyc"):
                pyc_files.append(Path(dirpath) / fn)

    models_items: List[Path] = []
    if models_dir.exists():
        try:
            models_items = list(models_dir.iterdir())
        except Exception:
            # If it's inaccessible, we want to fail loudly
            raise

    return pycache_dirs, pyc_files, models_items


def delete_targets(dojo_root: Path, models_dir: Path,
                   pycache_dirs: List[Path], pyc_files: List[Path], models_items: List[Path]) -> dict:
    deleted = {"pycache_dirs": 0, "pyc_files": 0, "models_items": 0, "failures": []}

    # 1) Delete __pycache__ folders (removes the .pyc inside them)
    for d in pycache_dirs:
        try:
            _ensure_under(dojo_root, d)
            if d.exists():
                _rmtree(d)
            deleted["pycache_dirs"] += 1
        except Exception as e:
            deleted["failures"].append(("__pycache__", str(d), str(e)))

    # 2) Delete any remaining *.pyc files (outside __pycache__)
    for f in pyc_files:
        try:
            _ensure_under(dojo_root, f)
            if f.exists() and f.is_file():
                _unlink(f)
                deleted["pyc_files"] += 1
        except Exception as e:
            deleted["failures"].append((".pyc", str(f), str(e)))

    # 3) Clear outputs\\models contents (folder stays)
    for item in models_items:
        try:
            _ensure_under(models_dir, item)
            if item.is_dir():
                _rmtree(item)
            else:
                _unlink(item)
            deleted["models_items"] += 1
        except Exception as e:
            deleted["failures"].append(("models_item", str(item), str(e)))

    return deleted


def main() -> int:
    ap = argparse.ArgumentParser(description="Delete Dojo pycache/pyc and clear outputs/models (contents only).")
    ap.add_argument("--dojo-root", default=DEFAULT_DOJO_ROOT, help="Dojo root path (default: your UNC path)")
    ap.add_argument("--models-dir", default=DEFAULT_MODELS_DIR, help="models dir to clear (default: Dojo/outputs/models)")
    ap.add_argument("--yes", action="store_true", help="Skip confirmation prompt.")
    ap.add_argument("--dry-run", action="store_true", help="Only print what would be deleted.")
    args = ap.parse_args()

    dojo_root = Path(args.dojo_root)
    models_dir = Path(args.models_dir)

    if not dojo_root.exists():
        print(f"ERROR: Dojo root not found: {dojo_root}", file=sys.stderr)
        return 2
    if not models_dir.exists():
        print(f"ERROR: Models directory not found: {models_dir}", file=sys.stderr)
        return 2

    # Safety: models_dir must be inside dojo_root
    _ensure_under(dojo_root, models_dir)

    pycache_dirs, pyc_files, models_items = collect_targets(dojo_root, models_dir)

    print("")
    print("=" * 60)
    print("DELETE PREVIEW")
    print("=" * 60)
    print(f"Dojo root:     {dojo_root}")
    print(f"Models folder: {models_dir}   (contents only; folder stays)")
    print("")
    print(f"__pycache__ folders to delete: {len(pycache_dirs)}")
    print(f"*.pyc files to delete:         {len(pyc_files)}")
    print(f"Items inside outputs\\models:    {len(models_items)}")

    if args.dry_run:
        print("\nDRY RUN: no deletions performed.")
        return 0

    if not args.yes:
        ans = input("\nDo you want to delete ALL of the above? (y/N): ").strip().lower()
        if ans not in ("y", "yes"):
            print("Skipped. No deletions performed.")
            return 0

    print("\nDeleting...")
    result = delete_targets(dojo_root, models_dir, pycache_dirs, pyc_files, models_items)

    # Verify
    rem_pycache, rem_pyc, rem_models = collect_targets(dojo_root, models_dir)

    print("\n" + "=" * 60)
    print("DELETE RESULTS (verified)")
    print("=" * 60)
    print(f"Deleted __pycache__ folders: {result['pycache_dirs']}")
    print(f"Deleted *.pyc files:         {result['pyc_files']}")
    print(f"Deleted models items:        {result['models_items']}")
    print("")
    print(f"Remaining __pycache__ folders: {len(rem_pycache)}")
    print(f"Remaining *.pyc files:         {len(rem_pyc)}")
    print(f"Remaining models items:        {len(rem_models)}")

    if result["failures"]:
        print("\nSome deletions FAILED (often due to locked files). First 20:")
        for kind, path, err in result["failures"][:20]:
            print(f"- {kind}: {path}\n  {err}")

    if len(rem_pycache) == 0 and len(rem_pyc) == 0 and len(rem_models) == 0:
        print("\nOK: caches removed and outputs\\models is empty.")
        return 0

    print("\nNOTE: If items remain, the usual causes are:")
    print("- A running Python process / Cursor / type-checker holding files open")
    print("- New caches being regenerated immediately by an active process")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
