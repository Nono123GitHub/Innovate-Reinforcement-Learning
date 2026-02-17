# DECODE Dojo — Setup & Run Guide

## Requirements

| Requirement | Version used | Notes |
|---|---|---|
| Python | 3.13 or 3.14 | Do NOT use 3.12 or earlier |
| CUDA | 12.6 | Check with `nvidia-smi` |
| Git | Any | For version control |

---

## 1. First-time Setup

### 1a. Create virtual environment
Open a terminal in the Dojo folder:
```bash
python -m venv .venv
```

### 1b. Activate the virtual environment

**Windows (PowerShell):**
```powershell
.venv\Scripts\Activate.ps1
```
**Windows (CMD):**
```cmd
.venv\Scripts\activate.bat
```
**Windows (Git Bash / bash):**
```bash
source .venv/Scripts/activate
```

You should see `(.venv)` at the start of your prompt.

### 1c. Install PyTorch with CUDA

Do this **before** requirements.txt — torch must be the CUDA build:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
```

Verify CUDA is working:
```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
Expected output: `True  <your GPU name>`

### 1d. Install remaining dependencies
```bash
pip install -r requirements.txt
```

### 1e. Verify the install
```bash
python -c "import gymnasium, stable_baselines3, pygame; print('All good')"
```

---

## 2. Running the Project

### Option A — Interactive launcher (recommended)
```bash
python main.py
```
Then follow the prompts to choose Demo or Train mode.

### Option B — Train directly
```bash
python tools/train_ppo.py --timesteps 200000 --n-envs 7
```

Key flags:
| Flag | Default | Description |
|---|---|---|
| `--timesteps` | 200000 | Total training steps |
| `--n-envs` | 1 | Parallel environments (use CPU cores − 1) |
| `--resume` | off | Continue from last checkpoint |
| `--opp` | SMART | Opponent level: BASIC / SMART / EXPERT |
| `--seed` | random | Fix random seed for reproducibility |

**Recommended for 8-core CPU:**
```bash
python tools/train_ppo.py --timesteps 500000 --n-envs 7 --resume
```

### Option C — Run evaluation
```bash
python evaluate.py
```
Quick eval (fewer episodes, no videos):
```bash
python evaluate.py --quick --no-videos
```

---

## 3. Monitor Training (TensorBoard)

Open a **second terminal** (with venv active) and run:
```bash
tensorboard --logdir "outputs/logs/tensorboard"
```
Then open `http://localhost:6006` in your browser.

Key metrics to watch:
- `dojo/margin` — score margin (positive = winning)
- `dojo/hero_pick_success` — pickups per episode
- `dojo/hero_launch_points` — hero-only launch points (classified + overflow)
- `dojo/hero_minor_fouls` / `dojo/hero_major_fouls` — foul split used by current eval
- `dojo/hero_illegal_throws` — should decrease over time
- `train/explained_variance` — should approach 1.0

---

## 4. Resuming on a New Machine (File Transfer)

After copying the project to a new computer:

1. Create and activate the venv (steps 1a–1b above)
2. Install torch + CUDA (step 1c)
3. Install requirements (step 1d)
4. Register the git repo as safe (NAS ownership issue):
```bash
git config --global --add safe.directory "$(pwd)"
```
5. Training resumes automatically — your model is in `outputs/models/`:
```bash
python tools/train_ppo.py --timesteps 200000 --n-envs 7 --resume
```

> **Note:** The `.venv/` folder does NOT transfer — always recreate it fresh on the new machine.

---

## 5. Project Structure

```
Dojo/
├── main.py                  # Interactive launcher (Demo / Train)
├── evaluate.py              # Evaluate a trained model
├── tools/eval_decode.py           # Full evaluation framework
├── requirements.txt         # Dependencies (see torch note)
│
├── src/                     # Core environment code
│   ├── engines/
│   │   └── robotzoo_3_7.py  # Main game engine
│   ├── env_factory.py       # VecEnv factory (SubprocVecEnv)
│   ├── reward_fn.py         # Reward computation
│   ├── reward_shaping.py    # Reward weights (edit here to tune)
│   ├── scripted_ai.py       # NPC / opponent AI
│   └── pygame_renderer.py   # Visual renderer
│
├── tools/
│   ├── train_ppo.py         # PPO training script
│   └── ...                  # Other utilities
│
└── outputs/
    ├── models/              # Saved model checkpoints
    │   ├── decode_ppo.zip
    │   └── vec_normalize.pkl
    ├── logs/tensorboard/    # TensorBoard logs
    └── eval/                # Evaluation results & videos
```

---

## 6. Common Issues

| Problem | Cause | Fix |
|---|---|---|
| `CUDA not available` | Wrong torch build | Reinstall with `--index-url https://download.pytorch.org/whl/cu126` |
| `TritonMissing` error | `torch.compile` not supported on Windows | Already removed from code |
| `dubious ownership` git error | NAS file ownership mismatch | Run `git config --global --add safe.directory "$(pwd)"` |
| All files show as `M` in git | CRLF/LF mismatch | Fixed by `.gitattributes` — run `git add --renormalize .` |
| Slow training | Only 1 env, no GPU | Use `--n-envs 7` and verify CUDA with step 1c |
| `SubprocVecEnv` pickle error | Env not serialisable | Fall back: set `n_envs=1` and report the error |
