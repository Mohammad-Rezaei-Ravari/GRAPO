import math
import os

from transformers import TrainerCallback

from stdo.controller.curvature_controller import update_curvature
from stdo.controller.signal_gate import compute_signal


class AdaptiveActuatorCallback(TrainerCallback):
    """Same KL feedback law as GRAPO, but acting on beta or on the clip radius."""

    def __init__(self, trainer, cfg, mode):
        assert mode in ("beta", "clip")
        if os.environ.get("STDO_DISABLE_DIAGNOSTICS", "0") == "1":
            raise RuntimeError(
                "AdaptiveActuatorCallback reads cmp_kl_seq / cmp_adv_std, which are only logged when the "
                "diagnostics are ON. Do not use --disable_diagnostics / DISABLE_DIAG=1 with "
                "grpo_adapt_beta or grpo_adapt_clip (beta/epsilon would silently stay constant)."
            )
        self.trainer, self.cfg, self.mode = trainer, cfg, mode

    def on_step_end(self, args, state, control, **kwargs):
        cfg, tr = self.cfg, self.trainer
        m = tr._metrics["train"]
        kl_hist, std_hist = m.get("cmp_kl_seq", []), m.get("cmp_adv_std", [])
        if not kl_hist or not std_hist:
            return

        kl, adv_std = float(kl_hist[-1]), float(std_hist[-1])
        signal = compute_signal(adv_std, cfg.target_adv_std) if cfg.use_signal_gate else 1.0
        _, cfg.u_c = update_curvature(kl, cfg.u_c, cfg, signal)
        frac = 1.0 / (1.0 + math.exp(-cfg.u_c))

        if self.mode == "beta":
            value = cfg.beta_kl_min + (cfg.beta_kl_max - cfg.beta_kl_min) * frac
            tr.beta = float(value)
            name = "adapt_beta"
        else:
            value = cfg.epsilon_clip_max - (cfg.epsilon_clip_max - cfg.epsilon_clip_min) * frac
            tr.epsilon_low = float(value)
            tr.epsilon_high = float(value)
            name = "adapt_eps"

        tr._log_metrics("train", {name: float(value), "adapt_u": float(cfg.u_c)})  # [adapt-inputs-v1]