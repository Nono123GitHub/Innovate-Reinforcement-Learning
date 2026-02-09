from stable_baselines3.common.callbacks import BaseCallback

class DojoMetricsCallback(BaseCallback):
    """
    Logs env info diagnostics to TensorBoard at episode end.
    Works with VecEnvs (DummyVecEnv etc.).
    """
    def __init__(self, prefix: str = "dojo", verbose: int = 0):
        super().__init__(verbose)
        self.prefix = prefix

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", None)
        dones = self.locals.get("dones", None)
        if infos is None or dones is None:
            return True

        for info, done in zip(infos, dones):
            if not done or info is None:
                continue

            # Log all auto_diag_* and hero_* keys
            for k, v in info.items():
                if k.startswith("auto_diag_") or k.startswith("hero_"):
                    try:
                        self.logger.record(f"{self.prefix}/{k}", float(v))
                    except Exception:
                        pass

            # Log final score + diff if present
            if "red_score" in info and "blue_score" in info:
                try:
                    red = float(info["red_score"])
                    blue = float(info["blue_score"])
                    self.logger.record(f"{self.prefix}/score_red", red)
                    self.logger.record(f"{self.prefix}/score_blue", blue)
                    self.logger.record(f"{self.prefix}/score_diff", red - blue)
                except Exception:
                    pass

        return True

