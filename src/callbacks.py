import time
import urllib.parse

from stable_baselines3.common.callbacks import BaseCallback


class DojoMetricsCallback(BaseCallback):
    """
    Logs hero metrics to console and TensorBoard during training.

    Prints a dashboard every `print_freq` episodes with four sections:
    - OUTCOME    : win rate, margin, scores
    - PIPELINE   : balls picked → avg load → fire rate → shot success → hero pts
                   → pattern matches → push attempts → push success % → ave balls/push
    - DISCIPLINE : minor/major fouls, foul pts, stuck %, spin %;
                   foul forensics (G419/G418/G417/G416)
    - PPO        : optimizer health + progress bar

    TensorBoard groups: 1_outcome / 2_pipeline / 3_discipline / 4_gate
    (4_gate mirrors the push stats from PIPELINE for isolated TB filtering).
    """

    def __init__(self, prefix: str = "dojo", print_freq: int = 50, tb_port: int = 6006, verbose: int = 0):
        super().__init__(verbose)
        self.prefix = prefix
        self.print_freq = print_freq
        self.tb_port = tb_port
        self.ep_count = 0
        self.ep_data: list = []
        self._start_time: float = 0.0

    def _on_training_start(self) -> None:
        self._start_time = time.time()
        self._start_timesteps = self.num_timesteps

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", None)
        dones = self.locals.get("dones", None)
        if infos is None or dones is None:
            return True

        for info, done in zip(infos, dones):
            if not done or info is None:
                continue

            # --- TensorBoard logging ---
            # Generic flat logging (all diag + hero keys) kept for completeness.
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

            # Grouped logging: section prefix forces TensorBoard display order
            # (1_outcome → 2_pipeline → 3_discipline → 4_gate, matching the console dashboard).
            _o = f"{self.prefix}/1_outcome"
            _pi = f"{self.prefix}/2_pipeline"
            _d = f"{self.prefix}/3_discipline"
            self.logger.record(f"{_o}/margin",          red - blue)
            self.logger.record(f"{_o}/score_red",       red)
            self.logger.record(f"{_o}/score_blue",      blue)
            self.logger.record(f"{_pi}/avg_load",          float(info.get("hero_avg_load", 1.0)))
            self.logger.record(f"{_pi}/pick_success",      float(info.get("hero_pick_success", 0)))
            self.logger.record(f"{_pi}/shot_acc",          float(info.get("hero_shot_acc", 0)))
            self.logger.record(f"{_pi}/launch_points",     float(info.get("hero_launch_points", 0)))
            self.logger.record(f"{_pi}/pattern_matches",   float(info.get("hero_pattern_matches", 0)))
            _color_scored = info.get("hero_shot_color_match", 0) + info.get("hero_shot_color_miss", 0)
            self.logger.record(f"{_pi}/shot_color_match",  float(info.get("hero_shot_color_match", 0)))
            self.logger.record(f"{_pi}/shot_color_miss",   float(info.get("hero_shot_color_miss", 0)))
            self.logger.record(f"{_pi}/shot_color_acc",    float(info.get("hero_shot_color_match", 0)) / max(1.0, _color_scored))
            self.logger.record(f"{_d}/foul_points",     float(info.get("hero_foul_points", 0)))
            self.logger.record(f"{_d}/major_fouls",     float(info.get("hero_major_fouls", 0)))
            self.logger.record(f"{_d}/minor_fouls",     float(info.get("hero_minor_fouls", 0)))
            self.logger.record(f"{_d}/spin_ratio",      float(info.get("hero_spin_ratio", 0)))
            self.logger.record(f"{_d}/stuck_ratio",     float(info.get("hero_stuck_ratio", 0)))
            self.logger.record(f"{_d}/major_foul_g419", float(info.get("hero_major_foul_g419", 0)))
            self.logger.record(f"{_d}/major_foul_g418", float(info.get("hero_major_foul_g418", 0)))
            self.logger.record(f"{_d}/major_foul_g417", float(info.get("hero_major_foul_g417", 0)))
            self.logger.record(f"{_d}/major_foul_g416", float(info.get("hero_major_foul_g416", 0)))
            _g = f"{self.prefix}/4_gate"
            self.logger.record(f"{_g}/push_attempts",      float(info.get("hero_push_attempts", 0)))
            self.logger.record(f"{_g}/push_legal_success", float(info.get("hero_push_legal_success", 0)))
            self.logger.record(f"{_g}/push_success_rate",  float(info.get("hero_push_success_rate", 0)))
            self.logger.record(f"{_g}/wrong_gate_fouls",   float(info.get("hero_push_wrong_gate_fouls", 0)))
            self.logger.record(f"{_g}/ramp_cleared_balls", float(info.get("hero_ramp_cleared_balls", 0)))

            # --- Track episode data for console output ---
            self.ep_count += 1
            self.ep_data.append({
                # Pipeline
                "picks":       float(info.get("hero_pick_success", 0)),
                "shots":       float(info.get("hero_shot_attempts", 0)),
                "scored":      float(info.get("hero_shot_scored", 0)),
                "avg_load":    float(info.get("hero_avg_load", 1.0)),
                "hero_pts":    float(info.get("hero_launch_points", 0)),
                "pat_matches":      float(info.get("hero_pattern_matches", 0)),
                "ramp_count":       float(info.get("hero_ramp_count", 0)),
                "color_match":      float(info.get("hero_shot_color_match", 0)),
                "color_miss":       float(info.get("hero_shot_color_miss", 0)),
                # Discipline
                "minor_fouls": float(info.get("hero_minor_fouls", 0)),
                "major_fouls": float(info.get("hero_major_fouls", 0)),
                "foul_pts":    float(info.get("hero_foul_points", 0)),
                "stuck_pct":   float(info.get("hero_stuck_ratio", 0)) * 100,
                "spin_pct":    float(info.get("hero_spin_ratio", 0)) * 100,
                # Score
                "own_score":   red,
                "opp_score":   blue,
                "margin":      red - blue,
                # Gate
                "push_attempts":    float(info.get("hero_push_attempts", 0)),
                "push_success":     float(info.get("hero_push_legal_success", 0)),
                "push_wrong_fouls": float(info.get("hero_push_wrong_gate_fouls", 0)),
                "ramp_cleared":     float(info.get("hero_ramp_cleared_balls", 0)),
                # Foul-cause breakdown
                "foul_g419":        float(info.get("hero_major_foul_g419", 0)),
                "foul_g418":        float(info.get("hero_major_foul_g418", 0)),
                "foul_g417":        float(info.get("hero_major_foul_g417", 0)),
                "foul_g416":        float(info.get("hero_major_foul_g416", 0)),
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

    def _prev_avg(self, key: str, n: int):
        prev = self.ep_data[-(2 * n):-n]
        return sum(e[key] for e in prev) / len(prev) if prev else None

    def _trend(self, key: str, n: int, higher_is_better: bool = True) -> str:
        prev = self._prev_avg(key, n)
        if prev is None:
            return " "
        cur = self._avg(key, n)
        diff = cur - prev
        if abs(diff) < 0.05:
            return "─"
        improving = (diff > 0) == higher_is_better
        return "▲" if improving else "▼"

    def _win_rate(self, n: int) -> float:
        recent = self.ep_data[-n:]
        if not recent:
            return 0.0
        return sum(1 for e in recent if e["margin"] > 0) / len(recent) * 100

    def _ratio_last(self, num: str, den: str, n: int):
        recent = self.ep_data[-n:]
        nsum = sum(e[num] for e in recent)
        dsum = sum(e[den] for e in recent)
        return (nsum / dsum) if dsum > 0 else None

    def _ratio_all(self, num: str, den: str):
        nsum = sum(e[num] for e in self.ep_data)
        dsum = sum(e[den] for e in self.ep_data)
        return (nsum / dsum) if dsum > 0 else None

    def _tb_url(self, regex: str) -> str:
        """Build a TensorBoard scalars URL pre-filtered to the given regex."""
        encoded = urllib.parse.quote(regex, safe="/()|")
        return f"http://localhost:{self.tb_port}/#scalars&regexInput={encoded}"

    def _get_train_metrics(self) -> dict:
        metrics = {}
        if self.model is None:
            return metrics
        logger = getattr(self.model, "logger", None)
        if logger is None:
            return metrics
        name_to_value = getattr(logger, "name_to_value", {})
        keys = {
            "train/policy_gradient_loss": "pg_loss",
            "train/value_loss":           "val_loss",
            "train/entropy_loss":         "entropy",
            "train/approx_kl":            "approx_kl",
            "train/explained_variance":   "expl_var",
            "train/clip_fraction":        "clip_frac",
            "rollout/ep_rew_mean":        "ep_rew",
        }
        for sb3_key, short in keys.items():
            if sb3_key in name_to_value:
                metrics[short] = name_to_value[sb3_key]
        return metrics

    def _print_dashboard(self) -> None:
        n = min(50, len(self.ep_data))
        if n == 0:
            return

        elapsed = time.time() - self._start_time if self._start_time else 0
        session_steps = self.num_timesteps - self._start_timesteps
        fps = session_steps / elapsed if elapsed > 0 else 0

        r  = lambda k: self._avg(k, n)
        a  = lambda k: self._avg_all(k)
        t  = lambda k, hib=True: self._trend(k, n, hib)
        wr     = self._win_rate(n)
        wr_all = self._win_rate(len(self.ep_data))
        tm     = self._get_train_metrics()

        W        = 70
        hdr_last = f"Last {n}"
        hdr_all  = f"All {self.ep_count}"

        def _fmt_pct(val) -> str:
            return f"{val * 100:>6.0f}%" if val is not None else "     —%"

        def row(label, trend, last_s, all_s, best_s="", note=""):
            lbl = f"{label:<14}{trend}"
            b   = f"{best_s:>6}" if best_s else "      "
            nt  = f"  {note}" if note else ""
            return f"  {lbl}  {last_s:>8} {all_s:>8} {b}{nt}"

        def pct_row(label, trend, last_val, all_val, note=""):
            return row(label, trend, _fmt_pct(last_val), _fmt_pct(all_val), note=note)

        sep = f"  {'─' * (W - 2)}"

        p = self.prefix
        _grouped = p + "/"

        print(f"\n{'━' * W}")
        print(f"  Ep {self.ep_count:<5} │ Step {self.num_timesteps:>9,} │ "
              f"{elapsed / 60:.1f}min │ {fps:.0f} fps")

        # ── OUTCOME ──────────────────────────────────────────────────────
        print(f"  {'OUTCOME':<14}  {hdr_last:>8} {hdr_all:>8} {'Best':>6}")
        print(sep)
        print(row("Win Rate",  t("margin"),          f"{wr:.0f}%",              f"{wr_all:.0f}%"))
        print(row("Margin",    t("margin"),           f"{r('margin'):+.1f}",     f"{a('margin'):+.1f}",
                  best_s=f"{self._best('margin'):+.0f}"))
        print(row("Own Score", t("own_score"),        f"{r('own_score'):.1f}",   f"{a('own_score'):.1f}"))
        print(row("Opp Score", t("opp_score", False), f"{r('opp_score'):.1f}",   f"{a('opp_score'):.1f}"))

        # ── PIPELINE ─────────────────────────────────────────────────────
        print(sep)
        print(f"  {'PIPELINE':<14}  {hdr_last:>8} {hdr_all:>8} {'Best':>6}")
        print(sep)

        print(row("Balls Picked", t("picks"), f"{r('picks'):.1f}", f"{a('picks'):.1f}",
                  best_s=f"{self._best('picks'):.0f}", note="balls"))

        print(row("Avg Load", t("avg_load"), f"{r('avg_load'):.2f}", f"{a('avg_load'):.2f}",
                  note="balls/shot (1–3)"))

        print(row("Shots Taken", t("shots"), f"{r('shots'):.1f}", f"{a('shots'):.1f}",
                  best_s=f"{self._best('shots'):.0f}", note="attempts ↑ better"))

        succ_l = self._ratio_last("scored", "shots", n)
        succ_a = self._ratio_all("scored", "shots")
        print(pct_row("Shot Success", t("scored"), succ_l, succ_a, note="goals ÷ shots"))

        print(row("Hero Pts", t("hero_pts"), f"{r('hero_pts'):.1f}", f"{a('hero_pts'):.1f}",
                  best_s=f"{self._best('hero_pts'):.0f}", note="hero launch pts"))

        hpct_l = self._ratio_last("hero_pts", "own_score", n)
        hpct_a = self._ratio_all("hero_pts", "own_score")
        print(pct_row("Hero Pts %", " ", hpct_l, hpct_a, note="of team score"))

        pat_l = self._ratio_last("pat_matches", "ramp_count", n)
        pat_a = self._ratio_all("pat_matches", "ramp_count")
        print(pct_row("Pattern %", t("pat_matches"), pat_l, pat_a, note="motif-matched"))

        push_sr_l = self._ratio_last("push_success", "push_attempts", n)
        push_sr_a = self._ratio_all("push_success", "push_attempts")
        print(row("Push Attempts", t("push_attempts"), f"{r('push_attempts'):.1f}", f"{a('push_attempts'):.1f}"))
        print(pct_row("Push Success",  t("push_success"), push_sr_l, push_sr_a, note="legal pushes ÷ attempts"))

        avg_bpp_l = self._ratio_last("ramp_cleared", "push_success", n)
        avg_bpp_a = self._ratio_all("ramp_cleared", "push_success")
        avg_bpp_ls = f"{avg_bpp_l:.1f}" if avg_bpp_l is not None else "     —"
        avg_bpp_as = f"{avg_bpp_a:.1f}" if avg_bpp_a is not None else "     —"
        print(row("Ave Balls/Push", t("ramp_cleared"), avg_bpp_ls, avg_bpp_as, note="balls cleared per push"))

        # ── DISCIPLINE ───────────────────────────────────────────────────
        print(sep)
        print(f"  {'DISCIPLINE':<14}  {hdr_last:>8} {hdr_all:>8}")
        print(sep)
        print(row("Minor Fouls", t("minor_fouls", False), f"{r('minor_fouls'):.1f}", f"{a('minor_fouls'):.1f}"))
        print(row("Major Fouls", t("major_fouls", False), f"{r('major_fouls'):.1f}", f"{a('major_fouls'):.1f}"))
        print(row("Foul Pts",    t("foul_pts",    False), f"{r('foul_pts'):.1f}",    f"{a('foul_pts'):.1f}"))
        print(row("Stuck %",     t("stuck_pct",   False), f"{r('stuck_pct'):.1f}%",  f"{a('stuck_pct'):.1f}%"))
        print(row("Spin %",      t("spin_pct",    False), f"{r('spin_pct'):.1f}%",   f"{a('spin_pct'):.1f}%"))
        if r("foul_g419") + r("foul_g418") + r("foul_g417") + r("foul_g416") > 0.01:
            print(f"  Foul Forensics: G419={r('foul_g419'):.1f}  G418={r('foul_g418'):.1f}  G417={r('foul_g417'):.1f}  G416={r('foul_g416'):.1f}")

        # ── PPO ──────────────────────────────────────────────────────────
        if tm:
            print(sep)
            parts = []
            if "ep_rew"    in tm: parts.append(f"rew={tm['ep_rew']:+.1f}")
            if "pg_loss"   in tm: parts.append(f"pg={tm['pg_loss']:.4f}")
            if "val_loss"  in tm: parts.append(f"vl={tm['val_loss']:.3f}")
            if "entropy"   in tm: parts.append(f"ent={tm['entropy']:.3f}")
            if "approx_kl" in tm: parts.append(f"kl={tm['approx_kl']:.4f}")
            if "expl_var"  in tm: parts.append(f"ev={tm['expl_var']:.2f}")
            print(f"  PPO  " + "  ".join(parts))

        # ── PROGRESS ─────────────────────────────────────────────────────
        total = getattr(self.model, "_total_timesteps", 0) if self.model else 0
        if total > 0:
            session_target = total - self._start_timesteps
            pct = min(session_steps / session_target, 1.0) if session_target > 0 else 1.0
            bar_w = W - 28
            filled = int(bar_w * pct)
            bar = "▓" * filled + "░" * (bar_w - filled)
            if elapsed > 0 and session_steps > 0:
                remaining = session_target - session_steps
                eta = elapsed * remaining / session_steps
                eta_str = f"{eta / 60:.0f}min" if eta >= 60 else f"{eta:.0f}s"
            else:
                eta_str = "---"
            step_str = f"{session_steps / 1000:.0f}K/{session_target / 1000:.0f}K"
            print(f"  {bar} {pct:>5.1%} {step_str:>10} ETA {eta_str}")
        print(sep)
        print(f"  TB  {self._tb_url(_grouped)}")
        print(f"{'━' * W}")
