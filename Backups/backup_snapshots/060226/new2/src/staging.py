"""
staging.py - Artifact staging + robot spawn setup for the DECODE environment.

Goal:
- Keep DecodeEnv.reset() small and readable.
- Keep all staging/spawn randomness driven by the caller-provided RNG.

This module is intentionally "construction focused":
- It builds initial artifacts and chooses spawn positions.
- It does NOT touch scoring, physics, or rewards.
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Tuple

from src.decode_types import Alliance, Artifact, ArtifactColor, FieldConfig, Robot


def group_positions(cx: float, cy: float, spacing: float) -> List[Tuple[float, float]]:
    """Return the 3-tuple positions for a staged group centered on (cx, cy)."""
    return [(cx - spacing, cy), (cx, cy), (cx + spacing, cy)]


def build_artifact_staging(field: FieldConfig, rng: random.Random) -> List[Artifact]:
    """
    Build the initial staged artifacts exactly as the engine previously did.

    Notes:
    - Spike marks are staged with fixed patterns based on the y-level (36/60/84).
    - Loading zones each get 1 group of 3 ("PGP").
    - Alliance areas (off-field) get 6 artifacts per side, shuffled colors (4P,2G).
    """
    f = field
    s = f.GROUP_SPACING
    artifacts: List[Artifact] = []

    spike_patterns = {36.0: "GPP", 60.0: "PGP", 84.0: "PPG"}

    # Spike marks
    for (cx, cy) in f.SPIKE_MARK_GROUP_CENTERS:
        pattern = spike_patterns[cy]
        positions = group_positions(cx, cy, s)
        for j, (x, y) in enumerate(positions):
            color = ArtifactColor.PURPLE if pattern[j] == "P" else ArtifactColor.GREEN
            art = Artifact(color, float(x), float(y))
            art.pre_staged = True
            art.side = Alliance.BLUE if x < f.MIDLINE_X else Alliance.RED
            artifacts.append(art)

    # Loading zones
    red_load_pos = group_positions(12.0, 12.0, s)
    for j, (x, y) in enumerate(red_load_pos):
        color = ArtifactColor.PURPLE if "PGP"[j] == "P" else ArtifactColor.GREEN
        art = Artifact(color, float(x), float(y))
        art.pre_staged = True
        art.side = Alliance.BLUE
        artifacts.append(art)

    blue_load_pos = group_positions(132.0, 12.0, s)
    for j, (x, y) in enumerate(blue_load_pos):
        color = ArtifactColor.PURPLE if "PGP"[j] == "P" else ArtifactColor.GREEN
        art = Artifact(color, float(x), float(y))
        art.pre_staged = True
        art.side = Alliance.RED
        artifacts.append(art)

    # Alliance areas (off-field)
    alliance_y_levels = [12.0, 24.0]

    red_cx = -f.ALLIANCE_AREA_WIDTH / 2.0
    red_colors = ["P", "P", "P", "P", "G", "G"]
    rng.shuffle(red_colors)
    idx = 0
    for cy in alliance_y_levels:
        positions = group_positions(red_cx, cy, s)
        for (x, y) in positions:
            if idx < len(red_colors):
                color = ArtifactColor.PURPLE if red_colors[idx] == "P" else ArtifactColor.GREEN
                art = Artifact(color, float(x), float(y))
                art.pre_staged = True
                art.side = Alliance.RED
                artifacts.append(art)
                idx += 1

    blue_cx = 144.0 + f.ALLIANCE_AREA_WIDTH / 2.0
    blue_colors = ["P", "P", "P", "P", "G", "G"]
    rng.shuffle(blue_colors)
    idx = 0
    for cy in alliance_y_levels:
        positions = group_positions(blue_cx, cy, s)
        for (x, y) in positions:
            if idx < len(blue_colors):
                color = ArtifactColor.PURPLE if blue_colors[idx] == "P" else ArtifactColor.GREEN
                art = Artifact(color, float(x), float(y))
                art.pre_staged = True
                art.side = Alliance.BLUE
                artifacts.append(art)
                idx += 1

    return artifacts


def choose_spawns(field: FieldConfig, rng: random.Random) -> Dict[str, Tuple[float, float, float]]:
    """
    Choose spawn positions for:
      - hero (RED)
      - team (RED)
      - enemy0 (BLUE)
      - enemy1 (BLUE)

    Exactly matches the engine's previous spawn logic:
    - Hero: random from red_positions
    - Team: random from remaining red_positions (not the hero slot)
    - Enemies: 2 random distinct from blue_positions
    """
    f = field
    half = f.ROBOT_SIDE / 2.0

    blue_positions = [
        (half + 24, 130.0, -math.pi/2),
        (half + 48, 130.0, -math.pi/2),
        (36.0, half, math.pi/2),
        (48.0, half, math.pi/2),
        (60.0, half, math.pi/2),
    ]
    red_positions = [
        (144.0 - half - 24, 130.0, -math.pi/2),
        (144.0 - half - 48, 130.0, -math.pi/2),
        (84.0, half, math.pi/2),
        (96.0, half, math.pi/2),
        (108.0, half, math.pi/2),
    ]

    hero_pos_idx = rng.randrange(0, len(red_positions))
    hx, hy, ha = red_positions[hero_pos_idx]

    available_red = [i for i in range(len(red_positions)) if i != hero_pos_idx]
    tx, ty, ta = red_positions[rng.choice(available_red)]

    blue_indices = rng.sample(range(len(blue_positions)), 2)
    e0x, e0y, e0a = blue_positions[blue_indices[0]]
    e1x, e1y, e1a = blue_positions[blue_indices[1]]

    return {
        "hero": (float(hx), float(hy), float(ha)),
        "team": (float(tx), float(ty), float(ta)),
        "enemy0": (float(e0x), float(e0y), float(e0a)),
        "enemy1": (float(e1x), float(e1y), float(e1a)),
    }


def assign_hero_preloads(artifacts: List[Artifact], hero: Robot, rng: random.Random) -> None:
    """
    Randomly preload 0..3 artifacts from the RED alliance off-field stash (x<0)
    into the hero robot, exactly matching previous behavior.

    This mutates:
      - artifacts list (removes preloaded items)
      - hero.artifacts_held (appends preloaded items)
      - art.pre_staged flag (set False)
    """
    alliance_artifacts = [a for a in artifacts if a.side == Alliance.RED and a.x < 0]
    num_preload = rng.randint(0, min(3, len(alliance_artifacts)))

    for _ in range(num_preload):
        if alliance_artifacts:
            art = alliance_artifacts.pop(0)
            art.pre_staged = False
            hero.artifacts_held.append(art)
            artifacts.remove(art)
