# Noah's Dojo Project Notes

A module-by-module reference for the DECODE FTC robotics RL environment.
Updated: 2026-02-18.

---

## Project Overview

The Dojo trains a PPO agent (via Stable-Baselines3) to play the DECODE FTC 2025-26 game.
The field has two alliances (RED vs BLUE), each with two robots, artifacts to collect, ramps to fill, launch zones, gates, and a depot area.
The RL "hero" robot is RED robot 0; the other three robots are controlled by `simple_scripted_policy`.

**Entry points:**
| Script | What it does |
|--------|-------------|
| `python main.py` | Interactive launcher menu |
| `python tools/train_ppo.py` | Train PPO agent |
| `python evaluate.py` | Evaluate RL vs scripted baseline, generate report |
| `python tools/demo.py` | Watch a scripted match |
| `python tools/play_rl.py` | Watch a trained RL agent play |
| `tensorboard --logdir outputs/logs/tensorboard` | Training dashboard |

---

## Architecture Map

```
main.py  (launcher)
├── tools/train_ppo.py         ← primary training script
│   ├── src/env_factory.py     ← builds vectorised envs
│   │   └── src/engines/robotzoo_3_7.py  ← DecodeEnv (the Gym env)
│   │       ├── src/decode_types.py      ← all data types
│   │       ├── src/staging.py           ← reset / spawn logic
│   │       ├── src/physics_step.py      ← movement / collisions
│   │       ├── src/interactions.py      ← pickup / launch / gate
│   │       ├── src/fouls.py             ← foul detection
│   │       ├── src/robot_interaction.py ← TELEOP robot-robot rules
│   │       ├── src/match_flow.py        ← AUTO→TELEOP clock
│   │       ├── src/scoring.py           ← score computation
│   │       ├── src/diagnostics.py       ← stuck/spin detection
│   │       ├── src/reward_fn.py         ← reward calculation
│   │       ├── src/reward_shaping.py    ← RewardWeights dataclass
│   │       ├── src/rl_interface.py      ← obs vector + info dict
│   │       └── src/geometry.py          ← pure maths helpers
│   └── src/action_mask_wrapper.py       ← optional hard constraint
│
├── tools/eval_decode.py             ← evaluation engine
│   └── tools/eval_common.py         ← re-exports eval_decode for evaluate.py
│       └── evaluate.py        ← full evaluation report
│
src/pygame_renderer.py         ← all visual rendering (lazy-imported)
src/scripted_ai.py             ← rule-based AI policy (4 difficulty levels)
src/theme.py                   ← COLORS dict (single source of truth)
src/robotzoo_env.py            ← compatibility facade
src/train_decode.py            ← DEPRECATED, redirects to train_ppo.py
```

---

## Source Modules (`src/`)

### `src/action_mask_wrapper.py`
**Purpose:** Hard constraints that block illegal actions before they reach the env.

Wraps any Gymnasium env and overrides `step()`.
Enforces two masks every step:

1. **Launch mask** — if action[3] > 0.5 and the robot is not shot-ready, launch is hard-blocked (`action[3] = -1`). Shot-ready requires all four checks: ammo (`obs[3] > 0`), legal zone (`obs[21]`), in range (`obs[22] <= LAUNCH_RANGE`), and aim tolerance (`|obs[23]| <= LAUNCH_ANGLE_TOLERANCE`).
2. **Push mask** — if action[4] > 0.5 and obs[28] (`is_in_own_gate_zone`) is 0, the push component is set to −1. Prevents G417 wrong-gate fouls.

Both masks share the same threshold (> 0.5) as the env's own action checks, so no action can slip through the gap.

Counters: `masked_launches` and `masked_pushes` accumulate and reset on each episode.

Use case: optional training guard rail when you want the agent to never learn from illegal-action penalties at all.

---

### `src/callbacks.py`
**Purpose:** Live training dashboard (printed to terminal) + TensorBoard logging.

One class:
- **`DojoMetricsCallback`** — called every step and prints a rolling dashboard every `print_freq` episodes.

Dashboard sections:
- **OUTCOME** : win rate, margin, own/opp score
- **PIPELINE** : picks, avg load, fire rate, shot accuracy, hero points, pattern matches, push attempts, push success %, ave balls per push
- **DISCIPLINE** : minor/major fouls, foul points, stuck %, spin %; foul forensics (G419 launch into opp goal / G418 throw onto ramp / G417 push opp gate / G416 illegal scored)
- **PPO** : policy gradient loss, value loss, entropy, KL, explained variance, steps/sec

TensorBoard groups: `1_outcome / 2_pipeline / 3_discipline / 4_gate`.

The callback reads hero stats from `info["hero_*"]` keys that `rl_interface.py` populates on every step.

---

### `src/decode_types.py`
**Purpose:** Complete data model for the simulation — every type lives here.

Key classes:
| Class | Contents |
|-------|---------|
| `FieldConfig` | All field geometry constants (field size, spike marks, launch zones, ramps, gate positions, alliance areas). Stored as frozen tuples for immutability. |
| `PhysicsConfig` | DT, max speeds, momentum decay, robot side length, launch range. |
| `ScoringConfig` | Points per action (classified, overflow, pattern match, leave, base full/partial, depot, fouls). |
| `Config` | Composes all three above configs + `validate()`. |
| `Alliance` | Enum: RED / BLUE |
| `AILevel` | Enum: RANDOM(0), BASIC(1), SMART(2), EXPERT(3) |
| `ArtifactColor` | Enum: GREEN / PURPLE |
| `GamePeriod` | Enum: AUTONOMOUS, TRANSITION, TELEOP, ENDED |
| `Artifact` | Dataclass: x, y, color, pre_staged flag, side |
| `Robot` | Dataclass: alliance, robot_id, x, y, angle, velocity, artifacts_held, leave_earned, etc. |
| `Gate` | Dataclass: position, is_closed flag |
| `Ramp` | Dataclass: position, contents list, `count()`, `count_pattern_matches()` |
| `GameState` | Top-level state: robots, artifacts, gates, ramps, scores, period, motif |

Why tuples instead of lists for constants: tuples are immutable — accidental mutations in one episode can't bleed into another. Frozen dataclasses + tuple constants guarantee the field geometry never drifts.

---

### `src/diagnostics.py`
**Purpose:** Detect stuck, spinning, and collision-prone robots using sliding-window position history.

Each robot gets a `deque(maxlen=20)` — a double-ended queue that automatically discards entries older than 20 steps.

Functions:
- **`init_diag_pos_hist(robots, maxlen)`** — initialise one deque per robot.
- **`update_diag_pos_hist(hist, robots)`** — push current (x, y) onto each robot's deque.
- **`compute_diagnostics(hist, robots, cfg)`** — for each robot, measure:
  - *Stuck*: displacement over the last 20 steps < threshold (robot hasn't moved)
  - *Spinning*: angle variance over last 20 steps is high but displacement is low (rotating in place)
  - Returns per-robot flags that feed into the reward function (penalty for stuck/spin steps) and the info dict.

---

### `src/env_factory.py`
**Purpose:** Single, authoritative place to build training environments.

Two functions:
- **`make_decode_env(...)`** — creates one `DecodeEnv` instance with NPC policy attached.
- **`make_decode_vec_env(n_envs, ..., vecnormalize)`** — builds `n` envs, wraps in `SubprocVecEnv` (true multiprocess parallelism bypassing the GIL) when n > 1, or `DummyVecEnv` for n = 1. Optionally adds `VecNormalize` for observation normalisation.

Important: `vecnormalize=False` is used during training because `train_ppo.py` adds `VecNormalize` itself. Passing `vecnormalize=True` here would wrap twice, corrupting training.

---

### `src/fouls.py`
**Purpose:** Detect and count rule violations each physics step.

Foul rules implemented:
| Rule | Description |
|------|-------------|
| G402.A | Contact with opponent robot during AUTO → minor contact foul |
| G402.B | Opponent pre-staged pickup in AUTO is hard-masked (pickup blocked; diagnostic counter increments) |
| G416 | Launching from outside a legal zone → illegal throw (not a game foul, but tracked) |
| G418 | Contacting opponent's ramp → major foul |
| G419 | Placing artifact in opponent's goal → major foul |

Foul counts accumulate on `GameState` (e.g., `state.red_minor_fouls`) and translate into opponent score bonuses via `scoring.update_scores()`.

---

### `src/geometry.py`
**Purpose:** Pure mathematics library. No game state, no imports from the rest of the project.

Key functions:
- **`robot_rect(x, y, side)`** — returns (x0, y0, x1, y1) for a robot's bounding box
- **`point_in_triangle(pt, tri)`** — winding-number or sign test
- **`rect_intersects_triangle(rect, tri)`** — used for depot scoring (robot holding artifacts while overlapping depot zone)
- **`robot_overlaps_launch_line(rect, segments, half_width)`** — checks if robot footprint crosses any launch tape line
- **`launch_is_legal(rect, triangles, segments, half_width)`** — robot is in a legal launch zone (inside a launch triangle OR overlapping the launch line)
- **`launch_is_legal_at(x, y, side, ...)`** — same check but for a hypothetical position (used by scripted AI)
- **`segment_intersection(...)`** — 2D line-segment crossing test

---

### `src/interactions.py`
**Purpose:** Execute pickup, launch, and gate interactions each step. Returns an `inc` counter dict that the engine accumulates onto `EpisodeState`.

Key functions:
- **`try_pickup(robot, state, cfg, rng)`** — if action[2] pressed and robot is near a loose artifact, pick it up into `robot.artifacts_held`. Opponent pre-staged pickup during AUTO is blocked by rule mask. Increments `hero_pick_success`.
- **`try_launch(robot, state, cfg, launch_legal_fn)`** — if action[3] pressed, fire the selected held artifact slot (chosen by `action[5]`, clamped to valid index). Checks legality; G416 (illegal throw that scored) triggers `hero_major_fouls` + `hero_major_foul_g416`. G419 (landed in opponent goal) triggers `hero_major_fouls` + `hero_major_foul_g419`. G418 (landed on opponent ramp) triggers `hero_major_fouls` + `hero_major_foul_g418`. Increments `hero_shot_attempts`, `hero_shot_scored`, `hero_launch_points`.
- **`try_gate(robot, state, cfg)`** — if action[4] pressed and robot is near a gate:
  - If near **own gate**: legal push, counts `hero_push_legal_success`. Captures `hero_ramp_cleared_balls` (number of artifacts cleared off the robot's own ramp when its gate opens). Also increments `hero_push_attempts`.
  - If near **opponent gate**: G417 foul, counts `hero_major_fouls` + `hero_major_foul_g417` + `hero_push_wrong_gate_fouls`. Also increments `hero_push_attempts`.
- **`move_artifact_to_tunnel(state, cfg, rng, artifact, alliance)`** — relocate an artifact to the tunnel + loading zone area (used after overflow or gate push).

Foul identity: `hero_major_foul_g419 + hero_major_foul_g418 + hero_major_foul_g417 + hero_major_foul_g416 == hero_major_fouls` (G416 is masked by ActionMaskWrapper so should always be 0 in practice).

---

### `src/match_flow.py`
**Purpose:** Match clock and period state machine.

Functions:
- **`tick(state, cfg, dt)`** — advance match clock by `dt` seconds. Handles transitions:
  - `t < AUTO_DURATION` → AUTONOMOUS
  - AUTO_DURATION ≤ t < TRANSITION_END → TRANSITION
  - t ≥ TRANSITION_END → TELEOP
  - t ≥ MATCH_DURATION → ENDED
- **`assess_leave(state, cfg, launch_line_fn)`** — called at AUTO end; awards LEAVE points to robots that started on a launch line and moved off it.
- **`freeze_diagnostics(state)`** — snapshot all AUTO-period diagnostic counters into the info dict at period end (used for TensorBoard AUTO-phase metrics).

The RL episode ends when `match_flow` reaches ENDED (or earlier if `rl_auto_only=True`, which ends at TRANSITION end).

---

### `src/physics_step.py`
**Purpose:** Apply robot movement each tick (momentum, walls, robot-robot collisions).

Functions:
- **`apply_action(robot, action, cfg)`** — translate action[0] (forward/back) and action[1] (turn) into velocity deltas with momentum smoothing (exponential blend towards target velocity).
- **`integrate_pose(robot, cfg)`** — update x, y, angle from velocity; clamp to field boundaries.
- **`resolve_robot_collisions(robots, cfg)`** — push apart any overlapping robot pairs using a simple separation impulse (centre-to-centre push with `ROBOT_SIDE` as the collision radius).
- **`enforce_ramp_block(robots, state, cfg)`** — prevent robots from driving through ramps.

---

### `src/reward_fn.py`
**Purpose:** Compute the reward signal each step. The single most important file for training.

The `compute_reward(env, weights)` function returns a scalar reward built from deltas on counters since the previous step:

| Component | Signal | Notes |
|-----------|--------|-------|
| Navigation shaping | +small for reducing distance to nearest artifact | Decays with carry urgency multiplier |
| Pick success | +weight per successful pickup | |
| Shot scored | +weight × load_bonus | load_bonus scales with ramp fill (incentivises full loads) |
| Dry fire | −weight per shot attempt when `had_ammo=False` | Penalises pressing launch with empty hands |
| Illegal throw | −weight per illegal throw | Penalises launching from outside a legal zone |
| Shot attempt (legal) | ±small per legal shot attempt | |
| Stuck steps | −weight per step detected as stuck | |
| Spin steps | −weight per step detected as spinning | |
| Collisions | −weight per collision | |
| Contact foul | −weight per foul event (derived from hero_minor_fouls + hero_major_fouls) | |
| Leave earned | +weight once at AUTO end | |
| Score delta | +weight per point scored (on top of shot_scored) | |

The `had_ammo` dry-fire test:
```
had_ammo = prev_held > 0 OR d_held < 0 OR d_shot_scored > 0 OR d_illegal > 0
dry_fire_count = d_shot_attempts if not had_ammo else 0
```

Set env var `DECODE_REWARD_DEBUG=1` to print a breakdown every step.

---

### `src/reward_shaping.py`
**Purpose:** Defines `RewardWeights` dataclass (VERSION 11 / V11) and `DEFAULT_REWARD_WEIGHTS`.

All reward multipliers live here. Key values (V11):
- `shot_scored = 20.0` — scaled by ramp-fill load bonus at scoring time
- `held_gain = 12.0` — milestone reward when artifact count increases
- `enter_launch_legal = 4.0` — first entry into legal zone while carrying
- `enter_shot_ready = 6.0` — proper aim achieved in launch zone
- `carry_step = 0.20` — time pressure while carrying (net-negative camping at all carry counts)
- `minor_foul = 3.0`, `major_foul = 9.0` — split foul penalties (replaces single `contact_foul`)
- `correct_color_pickup = 4.0` — bonus when artifact color matches next motif position
- `pattern_match_scored = 5.0` — reward when ramp pattern match count increases after scoring
- Navigation, stuck, spin terms in the 0.05–0.5 range.

This is the first file to edit when tuning reward incentives.

---

### `src/rl_interface.py`
**Purpose:** Build the 29-element observation vector and the `info` dict.

**Observation vector** (all in field coordinates, float32):
```
[0]  hero_x                    [1]  hero_y              [2]  hero_angle
[3]  artifacts_held            [4]  nearest_artifact_x  [5]  nearest_artifact_y
[6]  goal_x                    [7]  goal_y              [8]  ramp_count
[9]  time_elapsed              [10] period_flag (0–3)
[11..16] other_robots 3×(dx, dy) sorted by distance
[17..19] held_artifact_colors (0=empty, 1=purple, 2=green per slot)
[20] pattern_matches           (count_pattern_matches for own ramp)
[21] is_in_legal_zone          (0/1 — can hero shoot legally?)
[22] dist_to_goal              (euclidean distance to goal)
[23] angle_error_to_goal       (signed heading error, radians)
[24] nearest_artifact_color    (0=none, 1=purple, 2=green)
[25] next_color_needed         (1=purple, 2=green — next motif slot)
[26] own_score                 [27] opp_score
[28] is_in_own_gate_zone       (0/1 — used by ActionMaskWrapper push mask)
```

**`get_info(env)`** returns a flat dict of all hero counters, scores, period, motif, and derived ratios — used by callbacks and evaluation scripts.

Key `info` keys added this session:
`hero_push_attempts`, `hero_push_legal_success`, `hero_push_wrong_gate_fouls`,
`hero_ramp_cleared_balls`, `hero_push_success_rate`,
`hero_major_foul_g419`, `hero_major_foul_g418`, `hero_major_foul_g417`, `hero_major_foul_g416`.

---

### `src/robot_interaction.py`
**Purpose:** TELEOP-only robot-robot interaction rules (G424–G427).

Rules:
- **G424 Protected zone** — robot cannot push opponent robot that is in its own base zone
- **G425 Pinning** — track if a robot is being blocked for > N seconds; emit a foul if sustained
- **G426 Herding** — detect systematic lateral pushing
- **G427 Entanglement** — detect robots that are touching for many consecutive steps

These are soft fouls accumulated on `GameState` and converted to opponent points in `scoring.py`.

---

### `src/robotzoo_env.py`
**Purpose:** Backwards-compatibility facade.

Re-exports `DecodeEnv`, `make_decode_env`, `simple_scripted_policy`, and `AILevel` from their canonical locations so that old code that `from src.robotzoo_env import ...` still works without changes.

---

### `src/scoring.py`
**Purpose:** Score computation — both running score and final match score.

Functions:
- **`assess_auto_pattern_end_of_auto(state)`** — snapshot pattern match count at AUTO end.
- **`assess_teleop_pattern_end_of_match(state)`** — snapshot at match end.
- **`check_base_zones(state, cfg)`** — update per-robot `in_base_full`/`in_base_partial` flags.
- **`update_scores(state, cfg)`** — recalculate running scores from classified count, overflow count, pattern matches, and fouls. Called every step.
- **`final_scoring(state, cfg)`** — add endgame bonuses (base, depot, total pattern) and lock scores.

Score items: classified artifacts (landed on ramp), overflow (pushed off ramp into overflow zone), pattern match bonus, LEAVE, BASE full/partial + both-robot bonus, depot (artifacts in depot triangle at match end), fouls awarded to you by opponent mistakes.

---

### `src/staging.py`
**Purpose:** Artifact placement and robot spawn positions at reset.

Functions:
- **`build_artifact_staging(field, rng)`** — place all artifacts at their pre-match spike mark and loading zone positions. Alliance area off-field stash also placed here. All driven by the caller-supplied `rng` (no global random calls).
- **`choose_spawns(field, rng)`** — pick random spawn positions for hero, team, enemy0, enemy1 from their legal spawn location sets.
- **`assign_hero_preloads(artifacts, hero, rng)`** — randomly preload 0–3 artifacts from the RED stash into the hero robot's hands at match start.

---

### `src/theme.py`
**Purpose:** Single source of truth for all display colours used by the renderer.

A single `COLORS` dict mapping string keys (e.g., `"robot_red"`, `"artifact_purple"`, `"field_bg"`) to RGB tuples. Both `pygame_renderer.py` and `DecodeEnv` import from here — means colour changes only need one edit.

---

### `src/train_decode.py`
**Purpose:** DEPRECATED legacy entry point.

Was the original training script. Now contains only a thin wrapper that delegates to `tools/train_ppo.train_ppo()`. Emits a `DeprecationWarning` when called. Kept for backwards compatibility with any scripts that call `train_decode()` directly.

**Do not use this.** Use `python tools/train_ppo.py` instead.

---

### `src/pygame_renderer.py`
**Purpose:** All pygame visual rendering, extracted from the original monolithic engine file.

Lazy-imported by `DecodeEnv.render()` — only loaded when `render_mode="human"` or `"rgb_array"`, so headless training has zero pygame overhead.

Key class `PygameRenderer`:
- **`__init__(env)`** — set up window dimensions, scale (5px per field unit), offsets, font caches, static background surface cache. Delegates unknown attribute access to `env` via `__getattr__`.
- **`_to_screen(x, y)`** — field coords → pixel coords (field Y is up, screen Y is down).
- **`_draw_score_panel(...)`** — renders the score HUD box with optional +/− delta flash.
- **`render()`** — full frame draw: static field background (cached, only redrawn when dirty), all robots (with angle indicator and inventory dots), all artifacts (coloured circles), ramp contents, gate status, match clock, score panel, AI level sliders.
- **`Slider`** — interactive pygame slider widget for adjusting AI difficulty levels live during a demo/play session.
- **Static background cache** — field lines, zones, and grid are drawn once to a surface and blitted each frame, saving significant CPU.

---

### `src/scripted_ai.py`
**Purpose:** Rule-based robot controller used for all non-hero robots during training and evaluation.

Single function **`simple_scripted_policy(robot, state, cfg, ..., level)`** that returns a 6-element action array `[move, turn, pickup, launch, gate, ball_sel]`.

Four difficulty levels:

| Level | Behaviour |
|-------|-----------|
| `RANDOM` | Uniformly random actions |
| `BASIC` | Greedy: pick nearest artifact, drive to launch zone, shoot immediately |
| `SMART` | Pattern-aware: try to collect 3 artifacts of the right colour for the motif, respect AUTO side boundaries, avoid obstacles |
| `EXPERT` | Full strategy: score management, gate priority when ramp is full, time-aware urgency (shoot anything with <20s left), cross-midline when safe, endgame BASE priority |

Internal helpers:
- **`_obstacle_penalty(spot)`** — cost function for candidate shooting positions based on robot density near the shooting line.
- **`_is_legal_candidate(xy)`** — geometry + AUTO boundary check for a candidate shooting position.
- **Candidate shot point cache** — on first call, precomputes a grid of legal shooting positions inside each launch triangle. Cached per field config, reused across all steps and all robots.
- **Stuck detection** — each robot gets a per-env `stuck` state dict (inside `debug_out["__mem__"]`). If the robot stops making progress toward its navigation target for N steps, it triggers a random escape manoeuvre.
- **`py_rng`** — scripted AI uses the per-env RNG passed through `debug_out["__py_rng"]` to avoid coupling vec-env instances through `random.random()`.

---

### `src/engines/robotzoo_3_7.py` — `DecodeEnv`
**Purpose:** The main Gymnasium environment. Orchestrates all subsystems.

This is the engine that SB3's PPO trains against.

#### EpisodeState dataclass
All per-episode counters and HUD state are grouped in one `EpisodeState` object.
`DecodeEnv.__getattr__` / `__setattr__` transparently forward reads and writes for these names to `self._episode`, so existing code using `env.hero_shot_attempts` still works unchanged.

Core counters: `hero_steps`, `hero_shot_attempts`, `hero_shot_scored`, `hero_illegal_throws`, `hero_stuck_steps`, `hero_spin_steps`, `hero_collisions`, `hero_minor_fouls`, `hero_major_fouls`, `hero_launch_points`, `hero_load_sum`.

Push telemetry: `hero_push_attempts`, `hero_push_legal_success`, `hero_push_wrong_gate_fouls`, `hero_ramp_cleared_balls`.

Foul-cause forensics: `hero_major_foul_g419` (launch into opp goal), `hero_major_foul_g418` (throw onto opp ramp), `hero_major_foul_g417` (push opp gate), `hero_major_foul_g416` (illegal throw that scored — masked, should stay 0).

#### `DecodeEnv.__init__`
- Creates observation space: Box(29,) in range [−200, 200]
- Creates action space: Box(6,) in range [−1, 1]
  - `[0]` move, `[1]` turn, `[2]` pickup, `[3]` launch, `[4]` push_gate, `[5]` ball_sel
  - `ball_sel` maps to held-ball slot: [-1,-0.33)=slot 0, [-0.33,+0.33]=slot 1, (+0.33,+1]=slot 2
- Sets AI levels list `[HERO, TEAM, OPP1, OPP2]`
- Does NOT create state or renderer yet

#### `DecodeEnv.reset(seed)`
1. Seed per-env `_py_rng` (does NOT touch global `random`)
2. Build fresh `GameState`
3. Choose random motif (GPP / PGP / PPG)
4. Stage artifacts via `staging.build_artifact_staging()`
5. Choose spawns via `staging.choose_spawns()`
6. Create 4 robots, preload hero via `staging.assign_hero_preloads()`
7. Init diagnostics position history deques
8. Return obs, info

#### `DecodeEnv.step(action)`
1. Apply action to hero robot via `physics_step.apply_action()`
2. Run scripted policy for all other robots
3. Integrate all robot poses via `physics_step.integrate_pose()`
4. Resolve robot-robot collisions
5. Try pickup/launch/gate for each robot via `interactions`
6. Detect fouls via `fouls`
7. TELEOP robot-robot rules via `robot_interaction`
8. Update match clock via `match_flow.tick()`
9. Update diagnostics
10. Compute reward via `reward_fn.compute_reward()`
11. Build obs via `rl_interface.build_obs()`
12. Build info via `rl_interface.get_info()`
13. Return obs, reward, terminated, truncated, info

#### Geometry wrappers
`_launch_is_legal(robot)` and `_launch_is_legal_at(x, y)` combine robot state with field config and delegate to `geometry.py`. These are passed as callbacks into `interactions.py` and `scripted_ai.py`.

---

## Tools (`tools/`)

### `tools/train_ppo.py`
**Purpose:** Primary training script. The only correct way to start or resume training.

Key parameters (edit at top of file):
- `TOTAL_TIMESTEPS` — default 2,000,000
- `N_ENVS` — number of parallel environments (set to CPU core count for max throughput)
- `MODEL_SAVE_PATH` — where the .zip model is saved
- `VECNORM_SAVE_PATH` — where VecNormalize stats .pkl is saved

Training setup:
1. Build `n_envs` environments via `env_factory.make_decode_vec_env(vecnormalize=False)`
2. Wrap in `VecNormalize(norm_obs=True, norm_reward=False)` — obs normalised, raw reward kept
3. Wrap in `VecCheckNan` for debugging
4. Create or resume `PPO("MlpPolicy", env, device="cuda")`
5. Attach `DojoMetricsCallback`
6. Call `model.learn(total_timesteps)`
7. Save model and VecNormalize stats

Important fixed bugs (from our session):
- `vecnormalize=False` in `make_decode_vec_env` call (was `True`, causing double-wrapping)
- `device="cuda"` on resume (was `"auto"`, defaulted to CPU)
- `torch.set_float32_matmul_precision("high")` added (free ~15–30% speed on Ampere+ GPUs)
- `torch.compile` removed (crashes on Windows — Triton not available)

---

### `tools/demo.py`
**Purpose:** Watch a full scripted match in a pygame window (or headless).

```
python tools/demo.py                  # visual
python tools/demo.py --headless       # no window, just prints stats
python tools/demo.py --seed 7         # fixed seed
python tools/demo.py --max_steps 300  # shorter episode
```

Both hero and teammate run SMART; opponents run BASIC by default.

---

### `tools/play_rl.py`
**Purpose:** Load a trained PPO model and watch it play episodes live.

Loads `decode_ppo.zip` and the matching `vec_normalize.pkl`, creates a visual env, and runs the policy deterministically. Prints per-step reward and info.

---

### `tools/eval_scripted_matrix.py`
**Purpose:** Run a matrix of scripted-only matches across all AILevel combinations and print averaged statistics.

Runs every combination of `hero_level × opp_level × teammate_level` across multiple seeds.
Outputs a table of: score difference, hero shot accuracy, hero stuck ratio, fouls, and illegal throws.
Useful for calibrating scripted AI difficulty before RL training.

---

### `tools/eval_matrix.py`
**Note:** This file currently contains the same content as `tools/demo.py`. It appears to have been overwritten accidentally. The intended RL-evaluation matrix version does not exist here; use `evaluate.py` instead.

---

### `tools/debug_reward.py`
**Purpose:** Interactive reward debugging with step-by-step reward breakdown.

Sets `DECODE_REWARD_DEBUG=1` before importing, which causes `reward_fn.py` to print a full component breakdown each step.

Two tests:
1. **`test_reward_in_env()`** — real env, 5 no-action steps + 5 launch steps with no ammo → verify dry fire penalty is applied.
2. **`check_hero_shot_attempts_tracking()`** — press launch 10× with no ammo, verify `hero_shot_attempts` increments each time.

---

### `tools/test_dry_fire.py`
**Purpose:** Pre-training sanity check — verify the dry fire penalty is correctly wired up.

Runs 4 tests:
1. Reward weights have the correct values
2. `reward_fn.py` contains the dry fire detection code
3. Dry fire logic simulation (unit tests with known inputs/outputs)
4. `train_ppo.py` has `npc_policy_fn=simple_scripted_policy` (not `None`)

Returns exit code 0 if all pass, 1 if any fail. Run this before training.

---

### `tools/illegal throws.py`
**Purpose:** Diagnostic for the illegal throw penalty — verifies weights, reward function code, logic, reward balance, and action-penalty timing.

Runs 6 checks:
1. Illegal throw penalty weight is negative and larger than 50% of shot_scored
2. `reward_fn.py` has the penalty code
3. Logic simulation for legal vs illegal vs mixed throws
4. Reward balance analysis (risk/reward ratio)
5. Environment counter delta simulation
6. Timing analysis — explains the one-step lag between action and penalty (by design in RL)

---

### `tools/Nuke_cache.py`
**Purpose:** Cleanup tool — deletes `__pycache__` dirs, `.pyc` files, and clears `outputs/models/` contents.

Safe: path-containment check prevents deleting outside the Dojo root.
Supports `--dry-run` (list only, no delete) and `--yes` (skip confirmation).

```
python tools/Nuke_cache.py --dry-run
python tools/Nuke_cache.py --yes
```

Use this before committing or when switching branches to ensure Python doesn't use stale bytecode.

---

## Root-Level Scripts

### `main.py`
**Purpose:** Interactive launcher — single entry point for the whole project.

Presents a numbered menu: train / resume / evaluate / demo / play RL / tools.
Reads user input and calls the corresponding script/function.
Fixed bugs: `envs_str` → `env_input` (NameError), duplicate resume prompt removed.

---

### `evaluate.py`
**Purpose:** Comprehensive RL evaluation report (the recommended evaluation entry point).

Depends on `tools/eval_common.py` which re-exports everything from `tools/eval_decode.py`.

Sections generated:
- **A. Summary** — headline scores, illegal behaviour count, top/bottom metrics
- **B. Performance** — side-by-side metrics vs baseline and vs previous RL run; categories: Navigation, Pickup & Carry, Shooting, Scoring, Discipline, Gate
- **C. Cheating & Integrity** — illegal throws, fouls (inc. G419/G418/G417/G416 forensics), teleport/clipping check, action flatlining (AUTO-only)
- **D. Suggested Changes** — priority actions ranked by intensity
- **E. Film Room** — video recordings of best/worst/most-illegal episodes
- **F. Technical Details** — run config, artifact hashes, confidence intervals

```
python evaluate.py
python evaluate.py --quick          # 20 RL episodes for a fast check
python evaluate.py --no-videos      # skip video recording
python evaluate.py --tensorboard    # log results to TensorBoard
```

---

### `tools/eval_decode.py`
**Purpose:** The evaluation engine — runs episodes, collects stats, fingerprints, writes CSV/JSON/Markdown output.

Core capabilities:
- **Canonical baseline** — runs EXPERT scripted vs EXPERT and caches result (re-used across runs so you compare to a fixed reference)
- **RL evaluation** — loads PPO .zip + VecNormalize .pkl, runs N episodes vs EXPERT opponents
- **Fingerprinting** — SHA-256 hashes of reward weights + key source files; detects if code changed between runs
- **Cheat detection** — teleport check (displacement > physics maximum per step), action flatlining during AUTO only (same action window + no movement + no score)
- **Film room** — picks 3 diverse seeds (worst margin, worst discipline, worst navigation) and records mp4 videos
- **Auto-versioning** — copies model to `outputs/models/BEST_EVER/` if RL beats baseline and passes integrity checks
- **Rich dashboard** — pretty terminal output using the `rich` library (falls back to plain text if not installed)

---

### `tools/eval_common.py`
**Purpose:** Thin re-export facade.

Re-exports all public names from `tools/eval_decode.py` under a stable interface so `evaluate.py` only needs to `from tools.eval_common import ...`. Allows `evaluate.py` to be independent of `tools/eval_decode.py`'s internal structure.

---

### `run_tools.py`
**Purpose:** Interactive terminal menu that lists and launches all `tools/` scripts.

Alternative to `main.py` — focused on the diagnostic and evaluation tools.

---

### `determinism_rng_smoke.py`
**Purpose:** Smoke test for environment determinism and RNG hygiene.

Runs the same seed twice and checks that:
- Identical observations are produced
- Rewards are identical
- The global `random` module state is not polluted by the environment (verifies per-env `_py_rng` isolation works correctly across vectorised environments)

Run this whenever a structural change is made to reset or the environment.

---

### `tools/diagnostic_check.py`
**Purpose:** Pre-training sanity checks for 6 fundamental correctness properties.

1. Observation shape and range
2. Action space launch threshold (action[3] > 0.5 triggers launch)
3. Dry fire detection (5 launches with empty hands → verify penalty applied)
4. Illegal throw detection (launch from illegal position → verify `hero_illegal_throws` > 0)
5. VecNormalize reward passthrough (verify normalised rewards are not all near zero)
6. Reward function logic (manual counter manipulation + `compute_reward()` call)

---

### `test_shot_counter.py`
**Purpose:** Verify that `hero_shot_attempts` increments exactly once per step (not multiple times).

Background: the agent was observed producing 1,500 shot attempts in 380 steps (~3.9/step), which should be impossible. This script isolates the counter and verifies:
- Alternating launch/no-launch over 10 steps → expect 5 attempts
- Spamming launch for 50 steps → expect ~50 attempts and ~−5000 reward
- Confirms physics DT is 0.05s (1 step = 1 physics tick, multiple launches per step impossible)

---

### `evaluate_old.py`
**Purpose:** Previous version of the evaluation script (1546 lines). Kept as a reference/backup.

Not the primary evaluation tool — use `evaluate.py` instead. Structurally similar to `evaluate.py` but predates the `tools/eval_common.py` refactoring.

---

## Key Bugs Fixed

| Bug | File | Fix |
|-----|------|-----|
| `NameError: envs_str` | `main.py:136` | Renamed to `env_input` to match assignment |
| Double VecNormalize | `train_ppo.py` | Changed `vecnormalize=True` → `False` in factory call |
| Duplicate resume prompt | `main.py:123-125` | Removed dead code (overwritten by line 138) |
| Wrong device on resume | `train_ppo.py` | `device="auto"` → `device="cuda"` |
| TritonMissing crash | `train_ppo.py` | Removed all `torch.compile` code (Triton unavailable on Windows) |
| Git mass M-files | `.gitattributes` | Created with `eol=lf` to fix `core.autocrlf=true` on NAS |
| Push mask bypass (High) | `robotzoo_3_7.py` | Push threshold `> 0.0` → `> 0.5` to match ActionMaskWrapper |
| Incomplete foul forensics | `interactions.py` | Added `hero_major_foul_g416` counter to complete G4xx identity |
| evaluate.py missing metrics | `eval_decode.py`, `evaluate.py` | Added push telemetry + foul forensics to all 3 snapshot lists and metric categories |
| Obs space mismatch | `robotzoo_3_7.py` | Obs space expanded 28→29 (obs[28] = is_in_own_gate_zone); existing checkpoints incompatible |

---

## Performance Optimisations Applied

| Change | Effect |
|--------|--------|
| `torch.set_float32_matmul_precision("high")` | ~15–30% speed on Ampere+ GPU (RTX 30/40 series) |
| `SubprocVecEnv` when `n_envs > 1` | True parallelism (bypasses Python GIL) |
| `device="cuda"` on both new and resumed models | Ensures GPU training even on resume |
| Static background cache in renderer | Avoids redrawing field lines every frame |

---

## TensorBoard

```
tensorboard --logdir "outputs/logs/tensorboard"
```

Then open [http://localhost:6006](http://localhost:6006) in a browser.

---

## Quick Reference: Reward Tuning

All reward weights are in `src/reward_shaping.py` → `DEFAULT_REWARD_WEIGHTS`.

The most impactful knobs:
- `shot_scored` — the main positive signal; too low = agent won't bother scoring
- `dry_fire` — must be strongly negative to stop launch spamming
- `illegal_throw` — must be more negative than `shot_scored` to make illegal throws unviable
- `pick_success` — motivates artifact collection
- Navigation terms (`nav_to_artifact`, `carry_urgency`) — shape early-episode movement


