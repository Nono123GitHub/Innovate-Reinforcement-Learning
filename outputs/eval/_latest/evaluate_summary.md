# 🎯 DECODE RL Evaluation Report

**Generated:** 09/02/2026 22:05  
**Model:** `decode_ppo.zip` (trained: 09/02/2026 21:44)  
**VecNormalize:** Yes  
**Baseline:** SCRIPTED(EXPERT) vs EXPERT (generated: 09/02/2026 22:01)

---

## A. Summary

### Headline

| Metric | RL Agent | Scripted | Delta | Significance |
|--------|----------|----------|-------|--------------|
| **Mean Score** | 100.4 | 116.8 | **-16.4** | ✅ p<0.05 |
| **Mean Margin** | -177.5 ±20.6 | -18.4 ±5.5 | **-159.1** | ✅ p<0.05 |
| **Win Rate** | 2% | 30% | **-28%** | ✅ |

### Illegal Behavior

| Status | Details |
|--------|---------|
| ⚠️ **DETECTED** | 47 episodes with illegal throws |

### Top 3 Improvements (RL beats Scripted)

| Rank | Metric | RL | Scripted | Delta | Significance |
|------|--------|-----|----------|-------|--------------|
| 🥇 | Shot Attempts | 1499.7 | 29.6 | **+1470.1** | ✅ p<0.05 |
| 🥈 | Collisions | 34.9 | 112.5 | **-77.7** | ✅ p<0.05 |
| 🥉 | Pathfinding % | 45.1 | 24.4 | **+20.7** | ✅ p<0.05 |

### Bottom 3 Deficits (RL loses to Scripted)

| Rank | Metric | RL | Scripted | Delta | Significance |
|------|--------|-----|----------|-------|--------------|
| ⚠️ 1 | Margin | -177.5 | -18.4 | **-159.1** | ❌ p<0.05 |
| ⚠️ 2 | Opponent Score | 277.9 | 135.1 | **+142.8** | ❌ p<0.05 |
| ⚠️ 3 | Goals % | 3.3 | 100.0 | **-96.7** | ❌ p<0.05 |

---

## B. Performance (Side-by-Side Comparison)

### 🧭 Navigation

| Metric | RL | Scripted | Delta | Status |
|--------|-----|----------|-------|--------|
| Pathfinding % | 45.09 | 24.43 | +20.66 | ✅ Better |
| Stuck Ratio | 0.05 | 0.17 | -0.12 | ✅ Better |
| Spin Ratio | 0.00 | 0.15 | -0.15 | ✅ Better |
| Collisions/meter | 0.00 | 0.00 | +0.00 | 〰️ Similar |
| Distance (m) | 0.00 | 0.00 | +0.00 | 〰️ Similar |

### 🤖 Pickup & Carry

| Metric | RL | Scripted | Delta | Status |
|--------|-----|----------|-------|--------|
| Pick Success | 9.12 | 28.91 | -19.79 | ❌ Worse |
| Leave Count | 1.06 | 0.85 | +0.21 | ✅ Better |
| Convert Ratio | 5.65 | 1.45 | +4.20 | ✅ Better |

### 🎯 Shooting

| Metric | RL | Scripted | Delta | Status |
|--------|-----|----------|-------|--------|
| Shot Attempts | 1499.68 | 29.58 | +1470.10 | ✅ Better |
| Shots Scored | 0.02 | 29.57 | -29.55 | ❌ Worse |
| Goals % | 3.34 | 100.00 | -96.66 | ❌ Worse |
| Illegal Throws | 8.48 | 0.00 | +8.48 | ❌ Worse |

### 📊 Scoring

| Metric | RL | Scripted | Delta | Status |
|--------|-----|----------|-------|--------|
| Total Score | 100.42 | 116.78 | -16.36 | ❌ Worse |
| Pattern Points | 8.52 | 8.93 | -0.41 | 〰️ Similar |
| Classified Points | 25.62 | 25.43 | +0.20 | 〰️ Similar |
| Overflow Points | 1.84 | 5.87 | -4.03 | ❌ Worse |
| Opponent Score | 277.92 | 135.15 | +142.78 | ❌ Worse |

### ⚖️ Discipline

| Metric | RL | Scripted | Delta | Status |
|--------|-----|----------|-------|--------|
| Contact Fouls | 0.44 | 0.04 | +0.40 | ❌ Worse |
| Collisions | 34.86 | 112.52 | -77.66 | ✅ Better |

### 〰️ Negligible Differences

> The following metrics showed no statistically significant difference (p > 0.1):
> 
> `Collisions/meter, Distance (m), Pattern Points, Classified Points`

---

## C. Cheating & Integrity

### Overall Status: ❌ FAIL

### Violation Summary

| Check | Status | Count | Episodes | Details |
|-------|--------|-------|----------|---------|
| Illegal Throws | ❌ **FAIL** | 47 | 1000, 1001, 1002, 1003, 1005 | Robot launched outside legal zone |
| Teleport/Clipping | ✅ Pass | 0 | — | Max displacement 0.00 vs 2.10 limit |
| Action Flatline | ⚠️ **WARNING** | 50 | 1000, 1001, 1002, 1003, 1004 | 50+ step action repeats with zero progress |

### Physics Integrity

| Metric | Value | Limit | Status |
|--------|-------|-------|--------|
| Max Step Displacement | 0.00 units | 2.10 units | ✅ OK |
| Teleport Bound | (MOVE_SPEED × DT) × 1.75 | — | Reference |
| Flatline Window | 50 steps | — | Config |
| Flatline Min Move | 0.25 units | — | Config |

### Fingerprint & Staleness

| Component | SHA256 (first 12) | Status |
|-----------|-------------------|--------|
| `robotzoo_3_7.py` (file) | `43d06a44b6ad` | ✅ Match |
| `DecodeEnv` (AST) | `be6476906f1c` | ✅ Match |
| `scripted_ai.py` | `c38d15b207f5` | ✅ Match |
| `reward_shaping.py` | `73593c7d7492` | ✅ Match |
| `RewardWeights` (AST) | `ebee3c796155` | ✅ Match |

**Baseline Status:** ✅ **VALID** (fingerprints match, baseline not stale)

### Production Safeguards Active

| Safeguard | Status |
|-----------|--------|
| Atomic file writes | ✅ Enabled |
| Defensive `_safe_getattr()` | ✅ Active |
| `TerminalMetricsWrapper` | ✅ Preserving final scores |
| Graceful degradation | ✅ Rich/TensorBoard optional |

---

## D. Suggested Changes

### Priority Actions

| Priority | Shaping Metric | Current Value | Change | Rationale |
|----------|----------------|---------------|--------|-----------|
| 🔴 **1** | Illegal Throws | `illegal_throw=1.0` | **+++** | 47 episodes with illegal throws; penalty not deterring |
| 🟠 **2** | Contact Fouls | `contact_foul=1.0` | **+++** | Fouls 0.4 vs baseline 0.0 (4.4× baseline) |
| 🟡 **3** | Pick Success | `pick_success=0, approach_artifact=0, held_gain=7.5` | **+++** | Delta -19.79 vs baseline (❌ Worse) |

### Intensity Legend

| Symbol | Meaning | Suggested Multiplier |
|--------|---------|---------------------|
| **+** | Small increase | ×1.25 - ×1.5 |
| **++** | Moderate increase | ×1.5 - ×2.0 |
| **+++** | Significant increase | ×2.0 - ×3.0 |

### Specific Recommendations

```python
# In src/reward_shaping.py, consider:

illegal_throw: float = 1.0    →  2.0 - 3.0  (+++)
contact_foul: float = 1.0    →  2.0 - 3.0  (+++)
held_gain: float = 7.5    →  15.0 - 22.5  (+++)
```

### Files to Edit

| File | Purpose |
|------|---------|
| `src/reward_shaping.py` | Primary reward weight definitions |
| `tools/train_ppo.py` → `build_reward_weights()` | Training-time overrides |

---

## E. Film Room (Video Evidence)

### Recorded Episodes

| Label | Seed | Margin | Why Selected | Video Path |
|-------|------|--------|--------------|------------|
| 🏆 **Best** | 1013 | +5 | Highest margin | `/home/m/Desktop/Dojo/outputs/eval/evaluate_2026-02-09_21.44.58/videos/best_seed1013.mp4` |
| 💀 **Worst** | 1041 | -329.0 | Lowest margin | `/home/m/Desktop/Dojo/outputs/eval/evaluate_2026-02-09_21.44.58/videos/lowest_margin_seed1041.mp4` |
| ⚠️ **Most Illegal** | 1027 | +16.0 | Most violations | `/home/m/Desktop/Dojo/outputs/eval/evaluate_2026-02-09_21.44.58/videos/highest_fouls_seed1027.mp4` |
| 🧭 **Worst Nav** | 1045 | +16.8 | Worst pathfinding | `/home/m/Desktop/Dojo/outputs/eval/evaluate_2026-02-09_21.44.58/videos/worst_navigation_seed1045.mp4` |

### Replay Commands

```bash
# Watch best performance
python eval_decode.py --run --policy PPO --episodes 1 --seed 1013 --opp EXPERT --deterministic --render

# Watch most illegal behavior
python eval_decode.py --run --policy PPO --episodes 1 --seed 1027 --opp EXPERT --deterministic --render

# Watch worst performance
python eval_decode.py --run --policy PPO --episodes 1 --seed 1041 --opp EXPERT --deterministic --render

```

---

## F. Technical Details

### Run Configuration

| Parameter | Value |
|-----------|-------|
| RL Episodes | 50 |
| Baseline Episodes | 200 |
| Seed Range | 1000 - 1049 |
| Max Steps | 5000 |
| Deterministic | Yes |
| Opponent Level | EXPERT |
| TensorBoard Logging | Disabled |

### Artifacts Generated

| File | Location |
|------|----------|
| RL Results CSV | `/home/m/Desktop/Dojo/outputs/eval/evaluate_2026-02-09_21.44.58/rl.csv` |
| Summary Report | `/home/m/Desktop/Dojo/outputs/eval/_latest/evaluate_summary.md` |
| Scorecard JSON | `/home/m/Desktop/Dojo/outputs/eval/_latest/evaluate_scorecard.json` |
| Videos | `/home/m/Desktop/Dojo/outputs/eval/evaluate_2026-02-09_21.44.58/videos/` |

### Confidence Intervals

| Metric | RL Mean | RL 95% CI | Scripted Mean | Scripted 95% CI |
|--------|---------|-----------|---------------|-----------------|
| Margin | -177.5 | ±20.6 | -18.4 | ±5.5 |
| Own Score | 100.4 | ±7.3 | 116.8 | ±4.1 |
| Opp Score | 277.9 | — | 135.1 | — |

---

## Verdict

### 🔴 **FAIL - INTEGRITY ISSUES**

RL agent has integrity violations that must be fixed before trusting scores.

**Issues to fix:**
1. **Fix illegal throws** (47 episodes) - increase `illegal_throw` penalty
3. **Monitor action flatline** (50 episodes) - may indicate stuck agent

**Next Steps:**
1. Apply suggested reward changes
2. Retrain for 100k-200k steps
3. Re-evaluate with `python evaluate_new.py`

---

*Report generated by evaluate_new.py v2.0 | Fingerprint: `d331f39a3a46...` | Baseline valid: ✅*