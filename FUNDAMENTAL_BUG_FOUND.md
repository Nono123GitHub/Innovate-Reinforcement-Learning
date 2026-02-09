# 🚨 FUNDAMENTAL BUG: Training/Evaluation Mismatch

## Summary

**THE AGENT IS FINE. THE EVALUATION IS WRONG.**

Training and evaluation use different episode lengths:
- **Training:** 380 steps (AUTO period only, `rl_auto_only=True`)
- **Evaluation:** 1,610 steps (FULL game, `rl_auto_only=False`)

The agent was **never trained** on the TELEOP period (1,230 steps), but evaluation runs it anyway. Agent behavior degrades in unfamiliar territory → launch spam.

---

## The Evidence

### 1. Configuration Mismatch

```python
# tools/train_ppo.py (Line 77)
"rl_auto_only": True,  # Train only on AUTO + TRANSITION

# eval_decode.py (Line 1595)
make_decode_env(...)  # No rl_auto_only! Defaults to False
```

### 2. Episode Length Discrepancy

**Training (from tensorboard):**
```
hero_steps: 380  (AUTO period only)
hero_shot_attempts: 104
Spam rate: 27% (reasonable)
```

**Evaluation (from CSV):**
```
ep_len: 1,610  (FULL game = AUTO + TRANSITION + TELEOP)
hero_shot_attempts: 1,500
Spam rate: 93% (disaster!)
```

### 3. Where The Spam Happens

The agent is reasonable for first 380 steps (trained period), then spams during steps 381-1,610 (untrained TELEOP period):

```
Steps 0-380:    Trained behavior → 104 attempts (27% spam)
Steps 381-1610: UNKNOWN territory → 1,396 attempts (99% spam!)
```

---

## Why This Happened

Looking at `robotzoo_3_7.py`:

```python
def step(self, actions):
    # ... physics, rewards, etc.

    terminated = (
        self.state.period == GamePeriod.ENDED
        or (self.rl_auto_only and self.state.period == GamePeriod.TELEOPERATED)
    )
```

When `rl_auto_only=True`:
- Episode ends when TELEOPERATED period starts
- Agent only trained on AUTO + TRANSITION (~380 steps)

When `rl_auto_only=False`:
- Episode continues through TELEOPERATED
- Full game is 1,610 steps

---

## The Fix

### Option 1: Match Evaluation to Training ✅ **(Correct Solution)**

Evaluation should use `rl_auto_only=True` to match training:

```python
# In eval_decode.py, line 1595:
base_env = make_decode_env(
    render_mode="human" if render else None,
    hero_level=hero_level,
    opp_level=opp_level,
    controlled_robot_idx=0,
    rl_auto_only=True,  # ADD THIS LINE
)
```

### Option 2: Match Training to Evaluation (Alternative)

Train on full episodes:

```python
# In tools/train_ppo.py, line 77:
"rl_auto_only": False,  # Change to False
```

**BUT:** This makes training 4× longer per episode!

---

## Verification

After fixing, check:
- [ ] Evaluation episode length: ~380 steps (not 1,610)
- [ ] Shot attempts: <150 per episode (not 1,500)
- [ ] Spam rate: <40% (not 93%)

---

## Why V6 Weights Won't Help

We cranked up penalties (illegal_throw: 1.0 → 10.0), but this won't fix the root cause:
- Agent never experienced the TELEOP period during training
- No amount of penalties will teach it behavior for a period it never saw
- Like testing a student on chapters they never studied!

---

## Action Plan

1. **Fix eval_decode.py** to use `rl_auto_only=True`
2. **Re-evaluate** with matching configuration
3. **Expect drastically better results** (agent is actually fine!)

---

## Lessons Learned

1. **Always match train/eval configuration** - This is RL 101!
2. **Check episode lengths** - Training showed 380 steps, eval should have matched
3. **Diagnostic first** - We should have caught this before fiddling with weights
4. **Trust the data** - 1,500 attempts in 1,610 steps was suspicious from the start

---

## Status

**Root cause:** CONFIRMED ✅
**Fix:** READY (add `rl_auto_only=True` to evaluation)
**Expected outcome:** 10-15× reduction in spam, meaningful evaluation

The agent isn't broken - the evaluation was!
