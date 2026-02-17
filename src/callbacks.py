import time

from stable_baselines3.common.callbacks import BaseCallback


class DojoMetricsCallback(BaseCallback):
    """
    Logs hero metrics to console and TensorBoard during training.

    Prints a dashboard every `print_freq` episodes showing:
    - Hero gameplay metrics (pickups, shots, illegal throws, stuck %, minor/major fouls)
    - Score summary (own, opponent, margin)
    - Training stats (timesteps, elapsed time, throughput)
    """

    def __init__(self, prefix: str = "dojo", print_freq: int = 10, verbose: int = 0):
        super().__init__(verbose)
        self.prefix = prefix
        self.print_freq = print_freq
        self.ep_count = 0
        self.ep_data: list = []
        self._start_time: float = 0.0

    def _on_training_start(self) -> None:
        self._start_time = time.time()
        self._start_timesteps = self.num_timesteps  # for accurate ETA on resume

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", None)
        dones = self.locals.get("dones", None)
        if infos is None or dones is None:
            return True

        for info, done in zip(infos, dones):
            if not done or info is None:
                continue

            # --- TensorBoard logging (all diag + hero keys) ---
            for k, v in info.items():
                if k.startswith("auto_diag_") or k.startswith("hero_"):
                    try:
                        self.logger.record(f"{self.prefix}/{k}", float(v))
                    except Exception:
                        pass

            red = float(info.get("red_score", 0))
            blue = float(info.get("blue_score", 0))
            self.logger.record(f"{self.prefix}/score_red", red)
            self.logger.record(f"{self.prefix}/score_blue", blue)
            self.logger.record(f"{self.prefix}/margin", red - blue)

            # --- Track episode data for console output ---
            self.ep_count += 1
            self.ep_data.append({
                "pickups":   float(info.get("hero_pick_success", 0)),
                "shots":     float(info.get("hero_shot_attempts", 0)),
                "scored":    float(info.get("hero_shot_scored", 0)),
                "launch_pts": float(info.get("hero_launch_points", 0)),
                "illegal":   float(info.get("hero_illegal_throws", 0)),
                "stuck_pct": float(info.get("hero_stuck_ratio", 0)) * 100,
                "spin_pct":  float(info.get("hero_spin_ratio", 0)) * 100,
                "minor_fouls": float(info.get("hero_minor_fouls", 0)),
                "major_fouls": float(info.get("hero_major_fouls", 0)),
                "pattern_matches": float(info.get("hero_pattern_matches", 0)),
                "ramp_count":  float(info.get("hero_ramp_count", 0)),
                "own_score": red,
                "opp_score": blue,
                "margin":    red - blue,
            })

            if self.ep_count % self.print_freq == 0:
                self._print_dashboard()

        return True

    # ------------------------------------------------------------------
    def _avg(self, key: str, n: int) -> float:
        recent = self.ep_data[-n:]
        return sum(e[key] for e in recent) / len(recent) if recent else 0.0

    def _avg_all(self, key: str) -> float:
        d = self.ep_data
        return sum(e[key] for e in d) / len(d) if d else 0.0

    def _best(self, key: str) -> float:
        return max(e[key] for e in self.ep_data) if self.ep_data else 0.0

    def _prev_avg(self, key: str, n: int) -> float:
        """Average of the window BEFORE the current one (for trend comparison)."""
        prev = self.ep_data[-(2 * n):-n]
        return sum(e[key] for e in prev) / len(prev) if prev else None

    def _trend(self, key: str, n: int, higher_is_better: bool = True) -> str:
        """Return a trend arrow comparing current vs previous window."""
        prev = self._prev_avg(key, n)
        if prev is None:
            return " "
        cur = self._avg(key, n)
        diff = cur - prev
        if abs(diff) < 0.05:  # dead band
            return "─"
        improving = (diff > 0) == higher_is_better
        return "▲" if improving else "▼"

    def _win_rate(self, n: int) -> float:
        """Win rate over last n episodes (margin > 0 = win)."""
        recent = self.ep_data[-n:]
        if not recent:
            return 0.0
        return sum(1 for e in recent if e["margin"] > 0) / len(recent) * 100

    def _get_train_metrics(self) -> dict:
        """Pull latest training metrics from SB3's internal logger."""
        metrics = {}
        if self.model is None:
            return metrics
        logger = getattr(self.model, "logger", None)
        if logger is None:
            return metrics
        name_to_value = getattr(logger, "name_to_value", {})
        keys = {
            "train/policy_gradient_loss": "pg_loss",
            "train/value_loss": "val_loss",
            "train/entropy_loss": "entropy",
            "train/approx_kl": "approx_kl",
            "train/explained_variance": "expl_var",
            "train/clip_fraction": "clip_frac",
            "rollout/ep_rew_mean": "ep_rew",
        }
        for sb3_key, short in keys.items():
            if sb3_key in name_to_value:
                metrics[short] = name_to_value[sb3_key]
        return metrics

    def _print_dashboard(self) -> None:
        n = min(50, len(self.ep_data))  # rolling window of 50 episodes
        if n == 0:
            return

        elapsed = time.time() - self._start_time if self._start_time else 0
        session_steps = self.num_timesteps - self._start_timesteps
        fps = session_steps / elapsed if elapsed > 0 else 0

        r = lambda k: self._avg(k, n)
        a = lambda k: self._avg_all(k)

        # Shot accuracy (recent)
        r_shots = r("shots")
        r_scored = r("scored")
        r_pickups = r("pickups")
        r_launch_pts = r("launch_pts")
        shot_acc = (r_scored / r_shots * 100) if r_shots > 0 else 0

        # Hero funnel ratios: compute Last/All/Best in the same style as other rows
        recent = self.ep_data[-n:]
        all_eps = self.ep_data

        def _ratio_last(num: str, den: str) -> float:
            nsum = sum(e[num] for e in recent)
            dsum = sum(e[den] for e in recent)
            return (nsum / dsum) if dsum > 0 else 0.0

        def _ratio_all(num: str, den: str) -> float:
            nsum = sum(e[num] for e in all_eps)
            dsum = sum(e[den] for e in all_eps)
            return (nsum / dsum) if dsum > 0 else 0.0

        def _ratio_best(num: str, den: str) -> float:
            vals = [(e[num] / e[den]) for e in all_eps if e[den] > 0]
            return max(vals) if vals else 0.0

        attempts_per_pick_last = _ratio_last("shots", "pickups")
        attempts_per_pick_all = _ratio_all("shots", "pickups")
        attempts_per_pick_best = _ratio_best("shots", "pickups")

        score_per_attempt_last = _ratio_last("scored", "shots")
        score_per_attempt_all = _ratio_all("scored", "shots")
        score_per_attempt_best = _ratio_best("scored", "shots")

        points_per_score_last = _ratio_last("launch_pts", "scored")
        points_per_score_all = _ratio_all("launch_pts", "scored")
        points_per_score_best = _ratio_best("launch_pts", "scored")

        # Illegal rate (recent)
        r_illegal = r("illegal")
        illegal_rate = (r_illegal / r_shots * 100) if r_shots > 0 else 0

        # Best single-episode values
        best_pickups = self._best("pickups")
        best_margin = self._best("margin")

        # Training metrics from SB3
        tm = self._get_train_metrics()

        W = 58
        print(f"\n{'━' * W}")
        print(f"  Ep {self.ep_count:<5} │ Step {self.num_timesteps:>9,} │ "
              f"{elapsed / 60:.1f}min │ {fps:.0f} fps")
        print(f"{'━' * W}")
        t = lambda k, hib=True: self._trend(k, n, hib)
        wr = self._win_rate(n)
        wr_all = self._win_rate(len(self.ep_data))

        print(f"  {'HERO':<18} {'Last ' + str(n):>11} {'All ' + str(self.ep_count):>9} {'Best':>7}")
        print(f"  {'─' * (W - 4)}")
        print(f"  Pickups       {t('pickups')}    {r('pickups'):>9.1f} {a('pickups'):>9.1f} {best_pickups:>7.0f}")
        print(f"  Shot attempts {t('shots')}    {r('shots'):>9.1f} {a('shots'):>9.1f}")
        print(f"  Shots scored  {t('scored')}    {r('scored'):>9.1f} {a('scored'):>9.1f}  {shot_acc:>4.0f}%")
        print(f"  Launch Pts    {t('launch_pts')}    {r('launch_pts'):>9.1f} {a('launch_pts'):>9.1f}")
        print(f"  Pattern Match {t('pattern_matches')}    {r('pattern_matches'):>9.1f} {a('pattern_matches'):>9.1f} {self._best('pattern_matches'):>7.0f}")
        # Pattern match rate: matches / ramp artifacts placed
        r_ramp = r("ramp_count")
        a_ramp = a("ramp_count")
        r_pat_rate = (r("pattern_matches") / r_ramp * 100) if r_ramp > 0 else 0
        a_pat_rate = (a("pattern_matches") / a_ramp * 100) if a_ramp > 0 else 0
        print(f"  Pattern Rate  {' ':>2}   {r_pat_rate:>8.0f}% {a_pat_rate:>8.0f}%")
        print(f"  Attempts/Pick {' ':>2}   {attempts_per_pick_last:>9.2f} {attempts_per_pick_all:>9.2f} {attempts_per_pick_best:>7.2f}")
        print(f"  Score/Attempt {' ':>2}   {score_per_attempt_last:>9.2f} {score_per_attempt_all:>9.2f} {score_per_attempt_best:>7.2f}")
        print(f"  Points/Score  {' ':>2}   {points_per_score_last:>9.2f} {points_per_score_all:>9.2f} {points_per_score_best:>7.2f}")
        print(f"  Illegal       {t('illegal', False)}    {r('illegal'):>9.1f} {a('illegal'):>9.1f}  {illegal_rate:>4.0f}%")
        print(f"  Stuck %       {t('stuck_pct', False)}   {r('stuck_pct'):>8.1f}% {a('stuck_pct'):>8.1f}%")
        print(f"  Minor Fouls   {t('minor_fouls', False)}    {r('minor_fouls'):>9.1f} {a('minor_fouls'):>9.1f}")
        print(f"  Major Fouls   {t('major_fouls', False)}    {r('major_fouls'):>9.1f} {a('major_fouls'):>9.1f}")
        print(f"  Foul Pts      {' ':>2}   {5.0*r('minor_fouls') + 15.0*r('major_fouls'):>9.1f} {5.0*a('minor_fouls') + 15.0*a('major_fouls'):>9.1f}")
        print(f"  {'─' * (W - 4)}")
        print(f"  {'SCORE':<18} {'Last ' + str(n):>11} {'All ' + str(self.ep_count):>9} {'Best':>7}")
        print(f"  {'─' * (W - 4)}")
        print(f"  Own Score     {t('own_score')}    {r('own_score'):>9.1f} {a('own_score'):>9.1f}")
        print(f"  Opponent      {t('opp_score', False)}    {r('opp_score'):>9.1f} {a('opp_score'):>9.1f}")
        print(f"  Margin        {t('margin')}    {r('margin'):>+9.1f} {a('margin'):>+9.1f} {best_margin:>+7.0f}")
        print(f"  Win Rate           {wr:>8.0f}% {wr_all:>8.0f}%")
        if tm:
            print(f"  {'─' * (W - 4)}")
            print(f"  {'PPO':<20}", end="")
            parts = []
            if "ep_rew" in tm:
                parts.append(f"rew={tm['ep_rew']:+.1f}")
            if "pg_loss" in tm:
                parts.append(f"pg={tm['pg_loss']:.4f}")
            if "val_loss" in tm:
                parts.append(f"vl={tm['val_loss']:.3f}")
            if "entropy" in tm:
                parts.append(f"ent={tm['entropy']:.3f}")
            if "approx_kl" in tm:
                parts.append(f"kl={tm['approx_kl']:.4f}")
            if "expl_var" in tm:
                parts.append(f"ev={tm['expl_var']:.2f}")
            print("  ".join(parts))
        # Progress bar (session-relative for accurate ETA)
        total = getattr(self.model, "_total_timesteps", 0) if self.model else 0
        if total > 0:
            session_target = total - self._start_timesteps
            pct = min(session_steps / session_target, 1.0) if session_target > 0 else 1.0
            bar_w = W - 26  # space for labels
            filled = int(bar_w * pct)
            bar = "▓" * filled + "░" * (bar_w - filled)
            # ETA based on this session's throughput
            if elapsed > 0 and session_steps > 0:
                remaining = session_target - session_steps
                eta = elapsed * remaining / session_steps
                eta_str = f"{eta / 60:.0f}min" if eta >= 60 else f"{eta:.0f}s"
            else:
                eta_str = "---"
            step_str = f"{session_steps / 1000:.0f}K/{session_target / 1000:.0f}K"
            print(f"  {bar} {pct:>5.1%} {step_str:>10} ETA {eta_str}")
        print(f"{'━' * W}")
