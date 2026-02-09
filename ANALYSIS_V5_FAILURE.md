# V5 Training Failure Analysis

**Date:** Feb 9, 2026
**Model:** decode_ppo.zip (165K)
**Training:** ~50K timesteps
**Evaluation:** 50 episodes vs EXPERT

---

## 🚨 CRITICAL FAILURE: Launch Spam Exploit

### The Problem

**The agent learned to spam the launch button 1,500 times per episode instead of playing properly.**

### Key Metrics

| Metric | RL Agent | Scripted | Delta | Assessment |
|--------|----------|----------|-------|------------|
| **Margin** | -177.5 | -18.4 | **-159.1** | ❌ **CATASTROPHIC** |
| **Shot Attempts** | **1,499.7** | 29.6 | +1,470.1 | 🔥 **50× SPAM** |
| **Shots Scored** | 0.02 | 29.6 | -29.5 | ❌ **BARELY SCORING** |
| **Goal Accuracy** | 3.3% | 100% | -96.7% | ❌ **CAN'T AIM** |
| **Illegal Throws** | 8.5/ep | 0 | +8.5 | ❌ **47/50 episodes** |
| **Pickups** | 9.1 | 28.9 | -19.8 | ❌ **NOT COLLECTING** |
| **Win Rate** | 2% | 30% | -28% | ❌ **FAILING** |
| **Flatline** | 50/50 | 0/50 | +50 | ⚠️ **STUCK IN LOOP** |

---

## 🐛 Root Cause Analysis

### The Exploit

The agent discovered a loophole in the penalty structure:

```
illegal_throw penalty: -1.0  (small)
dry_fire penalty:      -10.0 (large)

Agent learned: "Spam launch from ILLEGAL positions!"
Why? Because -1.0 × 1,500 = -1,500 is "cheaper" than actually playing.
```

### The Bug

Looking at V5 reward structure:
- `illegal_throw = 1.0` ← **TOO LOW!**
- `dry_fire = 10.0` ← Correct, but agent avoided it
- `shot_attempt = 0.0` ← Disabled (good, but not enough)

**Agent's strategy:**
1. Stand near (but outside) legal launch zone
2. Spam launch button constantly (1,500 times/episode)
3. Pay -1.0 penalty per illegal throw
4. Never pick up artifacts (costs time, reduces spam)
5. Never learn proper gameplay

### Why V5 Failed

**Penalty hierarchy was inverted:**
- Illegal throw (wrong place): -1.0 penalty
- Dry fire (no ammo): -10.0 penalty

**Agent learned:** "Better to spam from wrong place than waste time with ammo!"

---

## 🔧 V6 Fixes

### Reward Weight Changes

| Weight | V5 | V6 | Change | Rationale |
|--------|----|----|--------|-----------|
| **illegal_throw** | 1.0 | **10.0** | **+900%** | **CRITICAL:** Must match dry_fire to close exploit |
| **held_gain** | 7.5 | **12.0** | +60% | Stronger incentive to pick up artifacts |
| **contact_foul** | 1.0 | **3.0** | +200% | Agent had 4.4× more fouls than baseline |
| **stuck_step** | 0.2 | **0.5** | +150% | Agent stuck in action spam loops |
| **spin_step** | 0.2 | **0.5** | +150% | Discourage action spam behavior |

### New Hierarchy (V6)

```
Scoring:    shot_scored × load_bonus = 20-60 reward  (DOMINANT)
Pickup:     held_gain = 12 per artifact              (KEY MILESTONE - increased)
Navigation: approach/orient = ~6 reward              (BREADCRUMBS)
Penalties:  illegal/dry_fire = -10 each              (EQUAL DETERRENT)
            fouls = -3, stuck/spin = -0.5            (BEHAVIOR SHAPING)
```

**Key principle:** Make all forms of spam equally expensive!

---

## 📋 Action Plan

### Immediate: Retrain with V6

```bash
# Start fresh training with V6 weights
./train.sh --timesteps 200000 --n-envs 4

# Monitor in tensorboard
tensorboard --logdir outputs/logs/tensorboard
```

**What to watch for:**
- Shot attempts should drop dramatically (1,500 → ~50)
- Illegal throws should decrease (8.5/ep → <1)
- Pickups should increase (9 → 20+)
- Goal accuracy should improve (3.3% → 50%+)

### Checkpoints

**After 50k timesteps:**
```bash
# Quick evaluation
python evaluate.py --quick --no-videos

# Check these metrics:
# - Shot attempts: Target <100 per episode
# - Illegal throws: Target <10% of episodes
# - Pickups: Target >15 per episode
```

**After 100k timesteps:**
```bash
# Full evaluation
python evaluate.py --episodes 50

# Look for:
# - Win rate: Target >20%
# - Margin: Target >-50
# - Goal accuracy: Target >30%
```

**After 200k timesteps:**
```bash
# Comprehensive evaluation
python evaluate.py --episodes 100 --baseline-episodes 200

# Decision point: V6 success or need V7?
```

---

## 🎯 Success Criteria for V6

### Must Fix (Critical)
- [ ] Shot attempts: <100 per episode (currently 1,500)
- [ ] Illegal throw rate: <20% episodes (currently 94%)
- [ ] Action flatline: <10% episodes (currently 100%)

### Should Improve (Important)
- [ ] Pickups: >20 per episode (currently 9)
- [ ] Goal accuracy: >50% (currently 3.3%)
- [ ] Win rate: >20% (currently 2%)

### Nice to Have (Aspirational)
- [ ] Margin: within -20 of baseline
- [ ] Shots scored: >20 per episode
- [ ] Match or beat scripted baseline

---

## 🧠 Lessons Learned

### 1. **Penalty Parity Matters**
If one penalty is 10× larger than another, agents will exploit the cheaper option.
**Fix:** Make related penalties equal (illegal_throw = dry_fire = 10.0)

### 2. **Watch for Action Spam**
Flatline warning (50/50 episodes) was a red flag we should catch earlier.
**Fix:** Increase stuck/spin penalties, monitor action entropy

### 3. **Pickups Are Critical**
Agent can't score without artifacts, but held_gain=7.5 wasn't enough incentive.
**Fix:** Increase to 12.0, consider further increases if still low

### 4. **Evaluation is Essential**
Training metrics looked "okay" but hid the exploit behavior.
**Fix:** Always evaluate early (after 50k steps) to catch exploits

### 5. **Exploit Detection Checklist**
- [ ] Shot attempts >> 100? (spam detected)
- [ ] Goal accuracy < 10%? (not aiming)
- [ ] Flatline warning? (stuck in loop)
- [ ] Illegal throws > 50%? (wrong location)
- [ ] Win rate < 10%? (not playing properly)

---

## 📊 Expected V6 Performance

Based on fixing the exploit:

| Metric | V5 Actual | V6 Target | V6 Stretch |
|--------|-----------|-----------|------------|
| Shot Attempts | 1,500 | <100 | <50 |
| Shots Scored | 0.02 | >10 | >20 |
| Goal Accuracy | 3.3% | >50% | >80% |
| Pickups | 9 | >20 | >25 |
| Illegal Rate | 94% | <20% | <5% |
| Win Rate | 2% | >20% | >40% |
| Margin | -177 | >-50 | >0 |

---

## 🚀 Next Steps

1. **Commit V6 weights** ✅ (in progress)
2. **Delete bad model** (decode_ppo.zip is V5 spam model)
3. **Start V6 training** with 200k timesteps, 4-7 envs
4. **Evaluate at 50k** to verify exploit is fixed
5. **Continue to 200k** if progressing well
6. **Consider V7** if pickup or aiming still problematic

---

## 📝 Notes

- V5 model should be deleted (it's a spam bot, not useful)
- V6 is a hotfix, not a complete solution
- May need V7 if pickup incentives still insufficient
- Consider adding auxiliary objectives (collect 3 artifacts before shooting)
- Monitor tensorboard closely for first 10k steps to catch issues early

---

**Status:** V6 weights ready, awaiting retraining
**Author:** Claude Sonnet 4.5
**Date:** Feb 9, 2026
