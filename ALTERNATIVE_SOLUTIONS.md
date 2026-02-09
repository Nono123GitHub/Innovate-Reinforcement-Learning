# Alternative Solutions to Launch Spam (Beyond Penalties)

**Problem:** V5 agent spams launch 1,500 times/episode instead of playing properly.
**Previous Approach:** Increase penalties (didn't work for you with Claude Desktop)
**New Approach:** Address root causes

---

## 🔍 Root Cause Analysis

### What We Know

**Agent CAN see:**
- ✅ Artifacts held count (obs[3])
- ✅ Nearest artifact location
- ✅ Goal location
- ✅ All game state

**Agent IS learning:**
- ✅ Pickups: 9/episode (some learning happening)
- ✅ Navigation: 45% pathfinding (better than baseline 24%)
- ❌ Shooting: 1,500 attempts, 0.02 scored

**Diagnostic:** Action flatline 50/50 episodes → **Entropy collapsed!**

### Probable Root Cause

**Entropy Collapse + Local Minimum:**
1. Agent starts with random policy (high entropy)
2. Happens to spam launch during early exploration
3. Gets small rewards for being near goal
4. `ent_coef=0.001` is too low → entropy collapses
5. Agent gets stuck in "always launch" behavior
6. Never explores long enough to learn correct sequence

---

## 🔧 Solution Options

### **Option 1: Increase Entropy** ⚡ **(Fastest, Try This First)**

**Changes:**
```python
# train_ppo.py
ent_coef: 0.001 → 0.01 (10× increase)
```

**Why It Might Work:**
- Forces agent to explore diverse actions
- Prevents premature convergence
- Agent might discover pickup→shoot sequence naturally

**Risk:**
- Training might take longer
- May increase randomness in policy

**Timeline:** Test for 50k steps (~15 min with n_envs=4)

**Status:** ✅ **APPLIED** (ready to test)

---

### **Option 2: Action Masking** 🛡️ **(Strongest Solution)**

**Changes:**
```python
# Physically prevent invalid actions
if artifacts_held == 0:
    action[3] = -1.0  # Can't launch without ammo
```

**Why It Works:**
- Agent literally CAN'T spam when empty
- Removes bad action from action space
- Forces agent to explore pickup behavior

**Implementation:**
- Created `src/action_mask_wrapper.py`
- Wraps environment to mask invalid actions
- Zero risk, pure benefit

**Timeline:** Test immediately

**Status:** ✅ **CREATED** (needs integration in train_ppo.py)

**How to Enable:**
```python
# In train_ppo.py, after creating env:
from src.action_mask_wrapper import ActionMaskWrapper
vec_env = ActionMaskWrapper(vec_env)  # Add before VecNormalize
```

---

### **Option 3: Curriculum Learning** 📚 **(Most Robust)**

**Idea:** Train in stages, teach skills incrementally

**Stage 1: Pickup Only (50k steps)**
```python
# Disable launch action entirely (mask to -1.0)
# Reward: Only held_gain + navigation
# Goal: Learn to pick up 20+ artifacts
```

**Stage 2: Carry to Goal (50k steps)**
```python
# Launch still disabled
# Reward: held_gain + bonus for being in launch zone WITH artifacts
# Goal: Learn to navigate while holding
```

**Stage 3: Full Game (100k steps)**
```python
# Enable launch
# Start from Stage 2 checkpoint
# Goal: Learn WHEN to shoot
```

**Why It Works:**
- Agent learns sub-tasks in order
- Each stage builds on previous
- Can't skip to spam without learning pickups first

**Risk:**
- More complex training pipeline
- Takes 3× longer total time

**Timeline:** 200k steps total (~2 hours with n_envs=4)

**Status:** ⏸️ **PROPOSED** (requires training script changes)

---

### **Option 4: Reward Restructuring** 🎯 **(Radical Change)**

**Idea:** Remove ALL penalties, only reward good behavior

```python
# OLD (V6): Penalty-based
illegal_throw = -10.0
dry_fire = -10.0
shot_scored = +20.0

# NEW: Pure positive rewards
illegal_throw = 0.0   # No penalty
dry_fire = 0.0        # No penalty
shot_scored = 100.0   # HUGE reward

# Opportunity cost: spam gives 0, good shot gives 100!
```

**Why It Might Work:**
- Agent learns "spam is waste of time" naturally
- Focuses on maximizing positive rewards
- Less prone to penalty-based exploits

**Risk:**
- Might be TOO sparse
- Agent might give up if no early successes

**Timeline:** 100k steps test

**Status:** ⏸️ **PROPOSED** (experimental)

---

### **Option 5: Imitation Learning** 🎓 **(Advanced)**

**Idea:** Pre-train by watching scripted AI, then fine-tune

**Steps:**
1. Collect expert demonstrations (scripted AI plays 1000 games)
2. Behavior cloning (supervised learning to mimic expert)
3. Fine-tune with RL from warm start

**Why It Works:**
- Agent starts with "good" policy baseline
- Knows what proper play looks like
- RL refines rather than discovers from scratch

**Risk:**
- Complex implementation
- Requires behavior cloning library

**Timeline:** 2-3 days setup + training

**Status:** ⏸️ **PROPOSED** (requires significant work)

---

### **Option 6: Auxiliary Rewards** 🎁 **(Moderate Complexity)**

**Idea:** Add intermediate objectives to guide learning

```python
# NEW rewards:
near_artifact_when_empty = 0.5   # Guide to pickup
near_goal_when_full = 0.5        # Guide to shooting zone
facing_goal_with_artifacts = 1.0 # Guide to aim

# These create "breadcrumbs" to correct behavior
```

**Why It Might Work:**
- Shapes policy toward correct states
- Rewards "being in the right place at the right time"
- Bridges gap between pickup and shooting

**Risk:**
- Might dominate sparse rewards
- Could create new exploits (hover near goal)

**Timeline:** 50k steps test

**Status:** ⏸️ **PROPOSED**

---

## 🎯 **Recommended Action Plan**

### **Phase 1: Quick Test (Today)**

1. **Try Option 1 (Entropy)** ✅ Already applied
   ```bash
   ./train.sh --timesteps 50000 --n-envs 4
   ```

2. **Try Option 2 (Action Masking)** - Enable in train_ppo.py
   ```bash
   # Revert V6 penalties, just use masking
   ./train.sh --timesteps 50000 --n-envs 4
   ```

**Decision point:** If either works, continue. If not, try Phase 2.

### **Phase 2: Structured Approach (Tomorrow)**

3. **Implement Option 3 (Curriculum)**
   - Break training into 3 stages
   - Each stage focuses on one skill

### **Phase 3: Advanced (If Needed)**

4. **Try Option 4 (Reward Restructuring)** - Remove all penalties
5. **Consider Option 5 (Imitation)** - If still struggling

---

## 📊 **How to Evaluate Success**

After 50k steps, run quick eval:

```bash
python evaluate.py --quick --no-videos
```

**Success metrics:**
- [ ] Shot attempts: <100/episode (was 1,500)
- [ ] Pickups: >15/episode (was 9)
- [ ] Goal accuracy: >20% (was 3.3%)
- [ ] No action flatline warning

**If still spamming:**
- Option 1 didn't work → Try Option 2 (masking)
- Both failed → Try Option 3 (curriculum)

---

## 💡 **Key Insights**

1. **Penalties alone won't fix this** - You were right!
2. **Root cause is entropy collapse** - Agent got stuck early
3. **Action masking is strongest** - Physically prevent bad actions
4. **Curriculum might be necessary** - Task is too hard to learn end-to-end

---

## 🚀 **Next Steps**

**Immediate:**
1. Test Option 1 (entropy) - Already applied, just train
2. Integrate Option 2 (masking) if Option 1 fails

**Short-term:**
3. Implement Option 3 (curriculum) if needed

**Which do you want to try first?**
- A: Train with increased entropy (fastest)
- B: Add action masking (strongest)
- C: Implement curriculum (most robust)
- D: Try something else?
