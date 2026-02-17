# Git Quick Reference for Dojo Project

## Daily Workflow (Copy/Paste These!)

### 1. After Making Changes
```bash
# See what you changed
git status

# See the actual changes
git diff

# Add files you want to save
git add src/reward_shaping.py src/reward_fn.py   # Specific files
# OR
git add .                                          # Everything

# Save with a message
git commit -m "Describe what you changed"
```

### 2. View History
```bash
# See all your saves (commits)
git log --oneline

# See last 5 commits with details
git log -5

# See what changed in a specific file
git log -p src/reward_shaping.py
```

### 3. Compare Versions
```bash
# See all changes since last commit
git diff

# See changes in a specific file
git diff src/reward_fn.py

# Compare two commits
git diff abc123 def456
```

### 4. Undo Mistakes
```bash
# Undo changes to a file (CAREFUL - loses unsaved work!)
git restore src/reward_fn.py

# Go back to previous commit (keep files, undo commit)
git reset --soft HEAD~1

# See what a file looked like before
git show HEAD~1:src/reward_shaping.py
```

---

## Common Scenarios

### Scenario 1: "I want to save my V5 reward changes"
```bash
git add src/reward_shaping.py src/reward_fn.py tools/train_ppo.py
git commit -m "Update reward weights to V5"
```

### Scenario 2: "I want to try something risky"
```bash
# Create a branch (safe playground)
git branch experiment-v6
git checkout experiment-v6

# Make changes...
# If it works:
git checkout master
git merge experiment-v6

# If it fails:
git checkout master
git branch -D experiment-v6  # Delete the experiment
```

### Scenario 3: "I broke something, go back!"
```bash
# See your history
git log --oneline

# Example output:
# 745715f (HEAD) Initial commit - RewardWeights V5
# abc1234 Working V4 system
# def5678 First working version

# Go back to working version
git checkout abc1234

# If you want to stay there:
git checkout -b recovery
git checkout master
git reset --hard abc1234
```

### Scenario 4: "What changed between working and broken?"
```bash
git diff abc1234 745715f
```

---

## Pro Tips

### 1. Commit Often (Every Small Change)
✅ GOOD:
```bash
git commit -m "Increase shot_scored from 1.5 to 20.0"
git commit -m "Fix norm_reward comment in train_ppo.py"
git commit -m "Add dry fire detection logic"
```

❌ BAD:
```bash
git commit -m "Changed lots of stuff"  # Can't undo specific changes!
```

### 2. Write Good Commit Messages
```bash
# Good pattern:
git commit -m "Change X from Y to Z because reason"

# Examples:
git commit -m "Reduce approach_target from 0.3 to 0.08 - was dominating reward signal"
git commit -m "Add angle gating to prevent circle exploitation"
```

### 3. Check Before Committing
```bash
git status    # What files changed?
git diff      # What exactly changed?
git add ...   # Stage the changes
git status    # Double-check what you're committing
git commit    # Save it
```

---

## Replacing Your Old Backups

Now that you have git, you don't need `Backups/` directory anymore!

### Option 1: Archive Old Backups
```bash
# Move backups out of git
mv Backups/ ~/Desktop/Dojo_Old_Backups/
git add .
git commit -m "Remove old manual backups (replaced by git)"
```

### Option 2: Delete Backups (After Confirming Git Works)
```bash
# Test git first - make sure it works!
git log --oneline  # Should show your history

# If comfortable, delete backups
rm -rf Backups/
git add .
git commit -m "Clean up old backups (using git now)"
```

---

## Emergency: "I Really Messed Up!"

### If you deleted a file by accident:
```bash
git restore filename.py
```

### If you committed something bad:
```bash
git log --oneline           # Find the good commit
git reset --hard abc1234    # Go back to it
```

### If you're totally lost:
```bash
git reflog  # Shows EVERYTHING you did
# Even if you deleted a commit, it's in here!
```

---

## Aliases (Make Git Easier)

Add these to make git commands shorter:

```bash
git config alias.st status
git config alias.co checkout
git config alias.br branch
git config alias.cm commit
git config alias.last 'log -1 HEAD'

# Now you can type:
git st      # Instead of git status
git co      # Instead of git checkout
```

---

## Remember

1. **Commit early, commit often** - Small saves are better
2. **Always check `git status` and `git diff`** before committing
3. **Write clear commit messages** - Future you will thank you
4. **Git never loses anything** - Even "deleted" commits are in reflog
5. **When in doubt, create a branch** - Experiment safely

---

## Need Help?

- Show history: `git log --oneline`
- Show what changed: `git diff`
- Undo last change: `git restore <file>`
- Go back in time: `git checkout <commit-hash>`
- See everything you did: `git reflog`

Git is your time machine! 🚀
