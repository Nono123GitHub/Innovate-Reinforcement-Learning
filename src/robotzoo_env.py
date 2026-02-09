"""
src.robotzoo_env

Compatibility façade used by tools/* and any legacy scripts.

- Keeps historical behavior of re-exporting engine symbols.
- Also exposes helpers expected by tools (scripted policy + AILevel)
  and stable env factory constructors.
"""

from src.engines.robotzoo_3_7 import *  # legacy re-exports

# Stable constructors (do not rely on engine re-exporting wrappers)
from src.env_factory import make_decode_env, make_decode_vec_env

# Scripted AI helpers used by demo/eval/play scripts
from src.scripted_ai import simple_scripted_policy
from src.decode_types import AILevel
