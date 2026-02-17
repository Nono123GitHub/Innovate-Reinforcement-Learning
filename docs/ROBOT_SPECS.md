# Physical Robot Specifications for DECODE RL Model

This document defines the physical capabilities a real robot must have to match the simulation model that the RL agent was trained on.

## Robot Dimensions

| Parameter | Value | Notes |
|-----------|-------|-------|
| Footprint | 18" x 18" square | `ROBOT_SIDE = 18.0` |
| Collision radius | 9" | Half of side length |

## Motion

| Parameter | Value | Notes |
|-----------|-------|-------|
| Max forward/reverse speed | 48 in/sec | `MOVE_SPEED = 48.0` |
| Max turn rate | 4.0 rad/sec (~229 deg/sec) | `TURN_SPEED = 4.0` |
| Momentum factor | 0.2 | 80% of desired velocity applied per 0.1s tick |
| Control rate | 10 Hz | `DT = 0.1` sec |

**Velocity model**: differential drive, tank-style. Velocity smoothed each tick:
```
actual_v = 0.8 * desired_v + 0.2 * previous_v
actual_w = 0.8 * desired_w + 0.2 * previous_w
```

## Manipulator / Intake

| Parameter | Value | Notes |
|-----------|-------|-------|
| Pickup range | 8" from robot center | `PICKUP_RANGE = 8.0` |
| Max artifacts held | 3 | `MAX_ARTIFACTS_HELD = 3` |
| Artifact size | 5" diameter | `ARTIFACT_DIAMETER = 5.0` |
| Artifact types | Purple, Green (two colors) | Distinguishable by color |

The robot must be able to pick up game pieces (5" diameter objects) within 8" of its center and hold up to 3 simultaneously.

## Launcher

| Parameter | Value | Notes |
|-----------|-------|-------|
| Launch range | 60" max | `LAUNCH_RANGE = 60.0` |
| Aim tolerance | +/- 0.4 rad (+/- 23 deg) | `LAUNCH_ANGLE_TOLERANCE = 0.4` |
| Launch zone required | Yes | Must be inside legal zone geometry |

The robot must be able to shoot a held artifact toward the goal (ramp) from up to 60" away, with angular accuracy within 23 degrees of the goal center.

## Sensors / Observations Required

The RL policy expects these 28 inputs at 10 Hz:

### Position & Heading (indices 0-2)
- Own X, Y position on field (inches)
- Own heading angle (radians)

### Game Objects (indices 3-8)
- Number of artifacts currently held (0-3)
- Nearest field artifact position (X, Y)
- Goal/ramp position (X, Y) - fixed per alliance

### Game State (indices 8-10)
- Number of artifacts on own ramp (0-9)
- Match time elapsed (seconds)
- Current period (0=AUTO, 1=TRANSITION, 2=TELEOP, 3=ENDED)

### Other Robots (indices 11-16)
- Relative position (dx, dy) to 3 nearest other robots, sorted by distance

### Held Inventory (indices 17-19)
- Color of each held artifact (0=empty, 1=purple, 2=green), 3 slots

### Strategy (index 20)
- Number of pattern matches on own ramp vs motif

### Zone Awareness (indices 21-23)
- **Is in legal launch zone** (binary 0/1) - critical for knowing when to shoot
- **Distance to goal** (euclidean, inches)
- **Angle error to goal** (signed radians between heading and goal direction)

### Color Awareness (indices 24-25)
- **Nearest artifact color** (0=none nearby, 1=purple, 2=green)
- **Next color needed** by motif pattern (1=purple, 2=green)

### Score Awareness (indices 26-27)
- Own alliance score
- Opponent alliance score

## Actions (5 channels, continuous [-1, 1])

| Channel | Control | Threshold | Physical Equivalent |
|---------|---------|-----------|-------------------|
| 0 | Move speed | none (continuous) | Forward/reverse drive, scaled to +/-48 in/sec |
| 1 | Turn rate | none (continuous) | Rotation, scaled to +/-4 rad/sec |
| 2 | Pickup | > 0.0 triggers | Intake actuator |
| 3 | Launch | > 0.5 triggers | Launcher actuator (masked to -1 when empty) |
| 4 | Gate push | > 0.0 triggers | Gate push mechanism |

## Field Layout (144" x 144")

```
  0,144 ─────────────────────────────── 144,144
   │  BLUE         TOP LAUNCH            RED  │
   │  DEPOT      TRIANGLE ZONE          DEPOT │
   │  (tri)   (24,144)──(120,144)       (tri) │
   │             \        /                    │
   │              \      /                     │
   │  BLUE         \    /          RED         │
   │  RAMP    (72,72) ─ center     RAMP       │
   │  (wall)   LAUNCH LINE y=72   (wall)      │
   │              /    \                       │
   │             /      \                      │
   │           (48,0)──(96,0)                  │
   │          BOTTOM LAUNCH                    │
   │  BLUE      TRIANGLE          RED          │
   │  LOAD                        LOAD         │
  0,0 ──────────────────────────────── 144,0
```

### Key Positions
- **RED Goal**: (132, 132)
- **BLUE Goal**: (12, 132)
- **Midline**: x = 72
- **Launch line**: y = 72 (1" tape width)

### Legal Launch Zones
A launch is legal if the robot overlaps:
1. **Top triangle**: vertices (24,144), (120,144), (72,72) - upper field
2. **Bottom triangle**: vertices (48,0), (96,0), (72,24) - lower field
3. **Launch line**: horizontal at y=72, tape half-width 0.5"

## Game Timing

| Period | Duration | Cumulative | RL Training |
|--------|----------|------------|-------------|
| AUTO | 30 sec (300 steps) | 0-30s | Yes |
| TRANSITION | 8 sec (80 steps) | 30-38s | Yes |
| TELEOP | 120 sec (1200 steps) | 38-158s | No (rl_auto_only=True) |

The RL agent is trained only on AUTO + TRANSITION (~380 steps at 10 Hz).

## Scoring

| Event | Points |
|-------|--------|
| Artifact scored in ramp | ~20 per artifact (with load bonus) |
| Pattern match (3-in-a-row on ramp matching motif) | 2 per match |
| Classified (artifact on own ramp) | 3 per artifact |
| Overflow (9+ artifacts, sent to opponent via tunnel) | 1 per artifact |
| Leave (robot exits starting zone in AUTO) | 3 per robot |
| Depot (artifact in depot at match end) | 1 per artifact |
| Base (robot in base zone at end) | 5-10 per robot |
| Opponent minor foul | +5 to your score |
| Opponent major foul | +15 to your score |

**Ramp capacity**: 9 artifacts max. Pattern motif is random each match: "GPP", "PGP", or "PPG".

## Evaluation Metrics (Current)

For RL tuning, use hero-only funnel metrics (do not mix alliance launch points with hero pickups):

- `hero_pick_success`
- `hero_shot_attempts`
- `hero_shot_scored`
- `hero_launch_points`

Derived hero-only efficiency metrics:

- `hero_attempts_per_pick = hero_shot_attempts / max(1, hero_pick_success)`
- `hero_score_per_attempt = hero_shot_scored / max(1, hero_shot_attempts)`
- `hero_points_per_score = hero_launch_points / max(1, hero_shot_scored)`
- `convert_ratio_launchpts_per_pick = hero_launch_points / max(1, hero_pick_success)`

Foul reporting is split and then aggregated:

- `hero_minor_fouls`
- `hero_major_fouls`
- `hero_foul_points = 5*minor + 15*major`

Flatline integrity check is evaluated in `AUTO` only (transition handover idle is excluded).
