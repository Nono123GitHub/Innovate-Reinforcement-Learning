# Training & Evaluation Performance Guide

## 🚀 Immediate Wins (No Code Changes)

### 1. **Parallel Environments (4-8× speedup!)**
**BIGGEST IMPACT** - Your training is currently using **only 1 parallel environment**.

```bash
# BEFORE (current - SLOW):
python tools/train_ppo.py --timesteps 200000

# AFTER (4× faster on 4-core CPU):
python tools/train_ppo.py --timesteps 200000 --n-envs 4

# AFTER (8× faster on 8-core CPU):
python tools/train_ppo.py --timesteps 200000 --n-envs 8
```

**How many cores do you have?**
```bash
# Check your CPU cores:
nproc

# Recommended: n_envs = num_cores - 1 (leave 1 core for system)
# Example: 8 cores → use --n-envs 7
```

**Why it works:** PPO collects experience from multiple environments in parallel, then trains on the combined batch. More envs = more data collected per training step.

---

### 2. **Quick Evaluation Mode (2.5× faster)**
```bash
# BEFORE (50 episodes, ~10-15 min):
python evaluate.py

# AFTER (20 episodes, ~4-6 min):
python evaluate.py --quick

# OR manually specify:
python evaluate.py --episodes 20 --no-videos
```

Use `--quick` for iterative testing, full evaluation only when validating major changes.

---

### 3. **Skip Videos During Iteration (saves 1-2 min)**
```bash
# During training iterations (faster):
python evaluate.py --episodes 30 --no-videos

# Only record videos when you want to analyze behavior:
python evaluate.py --episodes 50  # videos enabled by default
```

Video recording adds overhead and disk I/O.

---

## ⚙️ Configuration Changes (Edit Files)

### 4. **Reduce Logging Frequency**
**Current:** Logs every rollout (log_interval=1)
**Change:** Log every 4-10 rollouts

Edit `tools/train_ppo.py` line 198:
```python
# BEFORE:
log_interval=1,

# AFTER:
log_interval=4,  # 4× less tensorboard overhead
```

**Speedup:** 2-5% (small but free)

---

### 5. **Increase Batch Size (if you have RAM)**
**Current:** batch_size=256
**Change:** batch_size=512 or 1024

Edit `tools/train_ppo.py` line 76:
```python
# BEFORE:
"batch_size": 256,

# AFTER:
"batch_size": 512,  # Better GPU/CPU utilization
```

**Speedup:** 10-20% (diminishing returns after 512)
**Cost:** More RAM usage (~2× for batch_size=512)

---

### 6. **Shorter Episodes for Early Training**
**Current:** max_steps=5000
**Change:** Start with 3000, increase later

```bash
# Early training (faster iteration):
python tools/train_ppo.py --timesteps 100000 --n-envs 4

# Then edit tools/train_ppo.py or pass custom max_steps if you add that arg
```

Real FTC matches are ~150 seconds = ~3000 steps at 20 FPS.

---

## 🔥 GPU Training (10-50× speedup if available)

**Current:** CPU-only PyTorch (you installed CPU version to save disk space)

### Check if you have a GPU:
```bash
nvidia-smi  # If this works, you have a GPU!
```

### If you have GPU + disk space:
```bash
# Uninstall CPU torch:
pip uninstall torch

# Install CUDA torch (requires ~915 MB):
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

**Speedup:** 10-50× faster training (GPU is designed for this!)
**Cost:** ~730 MB additional disk space (915 MB - 188 MB)

---

## 📊 Speedup Summary

| Optimization | Speedup | Effort | Status |
|--------------|---------|--------|--------|
| **Parallel Envs (--n-envs 4)** | **4-8×** | None (use flag) | ✅ Already available |
| **Quick Eval (--quick)** | **2.5×** | None (use flag) | ✅ Already available |
| **Skip Videos (--no-videos)** | 1.2× | None (use flag) | ✅ Already available |
| Increase batch_size to 512 | 1.1-1.2× | Edit 1 line | Needs edit |
| Reduce log_interval to 4 | 1.02-1.05× | Edit 1 line | Needs edit |
| GPU Training | **10-50×** | Reinstall torch | Needs GPU + disk |

---

## 🎯 Recommended Workflow

### Phase 1: Fast Iteration (testing reward changes)
```bash
# Train fast (4 cores, short run):
python tools/train_ppo.py --timesteps 100000 --n-envs 4 --resume

# Evaluate fast (no videos):
python evaluate.py --quick --no-videos
```
**Time:** ~15-20 min total (vs 40-60 min currently)

### Phase 2: Validation (before committing changes)
```bash
# Train longer:
python tools/train_ppo.py --timesteps 300000 --n-envs 4 --resume

# Full evaluation with videos:
python evaluate.py --episodes 50
```
**Time:** ~40-50 min total (vs 90-120 min currently)

### Phase 3: Production (final model)
```bash
# Long training with more envs:
python tools/train_ppo.py --timesteps 500000 --n-envs 8 --resume

# Comprehensive evaluation:
python evaluate.py --episodes 100 --baseline-episodes 200
```

---

## ⚡ Example: Your First Fast Training

```bash
# 1. Check CPU cores
nproc  # Example output: 8

# 2. Train with parallel envs (use 7 of 8 cores)
python tools/train_ppo.py --timesteps 200000 --n-envs 7 --resume

# 3. Quick evaluation
python evaluate.py --quick --no-videos

# 4. If results look good, full eval with videos
python evaluate.py --episodes 50
```

**Expected speedup:** 6-7× faster training, 2.5× faster eval = **~4-5× overall speedup**

---

## 🧠 Why These Work

### Parallel Environments
- PPO collects 2048 steps of experience before each training update
- With 1 env: collect 2048 steps sequentially (slow)
- With 8 envs: collect 256 steps from each in parallel (8× faster)

### Vectorized Environments
- SB3's `VecEnv` runs environments in parallel processes
- Each process uses a separate CPU core
- Nearly linear speedup up to num_cores

### Batch Size
- Larger batches = better CPU/GPU utilization
- Diminishing returns after 512 (memory bandwidth limits)
- Trade-off: larger batch = less frequent updates

### GPU vs CPU
- Neural networks are matrix operations (GPU specialty)
- CPUs: 4-8 cores, sequential processing
- GPUs: 1000s of cores, parallel processing
- 10-50× speedup for forward/backward passes

---

## 📝 Next Steps

1. **Try parallel envs NOW** (biggest win, no code changes):
   ```bash
   python tools/train_ppo.py --timesteps 200000 --n-envs 4
   ```

2. **Use quick eval for testing:**
   ```bash
   python evaluate.py --quick --no-videos
   ```

3. **Optional: Edit batch_size and log_interval** (see sections 4-5)

4. **If you have GPU: Install CUDA torch** (see section on GPU training)

---

## ❓ Questions?

- "How do I know if my GPU is being used?" → Run `nvidia-smi` during training
- "Should I use n_envs=16?" → Only if you have 16+ CPU cores
- "Will parallel envs change results?" → No, PPO results are equivalent (just faster)
- "Can I resume with different n_envs?" → Yes! Model is independent of n_envs

**Pro tip:** Start with `--n-envs 4` and `--quick` for fast iteration cycles!
