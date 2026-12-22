# [stdo-patch:guard-file]
import math

from transformers import TrainerCallback


class StabilityGuardCallback(TrainerCallback):
    """Sets cfg.ctrl_anomaly on loss spikes / grad-norm spikes / entropy drift.

    Metrics are gathered across ranks by STDOTrainer._log_metrics, so the flag is identical on all ranks.
    Needs the 'entropy' and 'stdo_delta_ref_max' metrics (diagnostics ON).
    """

    def __init__(self, trainer, cfg):
        self.trainer, self.cfg = trainer, cfg
        self._base_buf, self._base = [], None
        self._ema, self._hold, self._bad = None, 0, 0

    def _last(self, key):
        h = self.trainer._metrics["train"].get(key, [])
        return float(h[-1]) if h else None

    def on_step_end(self, args, state, control, **kwargs):
        c = self.cfg
        if not getattr(c, "guard_enabled", False):
            return
        ent = self._last("entropy")
        dmax = self._last("stdo_delta_ref_max")
        gn = state.log_history[-1].get("grad_norm") if state.log_history else None

        if ent is not None and math.isfinite(ent):
            self._ema = ent if self._ema is None else 0.9 * self._ema + 0.1 * ent
            if self._base is None:
                self._base_buf.append(ent)
                if state.global_step >= c.guard_baseline_steps and self._base_buf:
                    self._base = sum(self._base_buf) / len(self._base_buf)

        spike = (dmax is not None and dmax > c.guard_delta_max) or (
            gn is not None and gn > c.guard_grad_norm)
        drift = (self._base is not None and self._ema is not None
                 and self._ema > c.guard_entropy_mult * max(self._base, 1e-3))

        if spike:
            self._hold = c.guard_hold
        self._bad = self._bad + 1 if drift else 0
        if self._hold > 0:
            self._hold -= 1
            c.ctrl_anomaly = True
        else:
            c.ctrl_anomaly = bool(drift)

        if c.guard_abort_steps and self._bad >= c.guard_abort_steps:
            if self.trainer.accelerator.is_main_process:
                print(f"[Guard] entropy drift for {self._bad} steps; stopping.", flush=True)
            control.should_training_stop = True
