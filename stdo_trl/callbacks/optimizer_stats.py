"""Global Adam/gradient statistics for FSDP runs, logged as opt_* metrics (STDO_OPT_LOG=1)."""
import math

import torch
from transformers import TrainerCallback

N_SUM = 9
N_MAX = 2


class OptimizerStatsCallback(TrainerCallback):
    def __init__(self, trainer):
        self.trainer = trainer
        self._pre = None
        self._warned = False

    def _opt(self):
        return getattr(self.trainer, "optimizer", None)

    @torch.no_grad()
    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        dev = self.trainer.accelerator.device
        try:
            opt = self._opt()
            gsq = torch.zeros((), dtype=torch.float64, device=dev)
            n = torch.zeros((), dtype=torch.float64, device=dev)
            zero = torch.zeros((), dtype=torch.float64, device=dev)
            gmax = torch.zeros((), dtype=torch.float64, device=dev)
            for group in opt.param_groups:
                for p in group["params"]:
                    g = p.grad
                    if g is None or g.numel() == 0:
                        continue
                    gf = g.float()
                    gsq += gf.pow(2).sum().double()
                    n += float(gf.numel())
                    zero += (gf == 0).sum().double()
                    gmax = torch.maximum(gmax, gf.abs().max().double())
            self._pre = (gsq, n, zero, gmax)
        except Exception as exc:  # noqa: BLE001
            self._pre = None
            if not self._warned:
                print(f"[opt-stats] pre-step failed locally: {exc!r}", flush=True)
                self._warned = True

    @torch.no_grad()
    def on_step_end(self, args, state, control, **kwargs):
        acc = self.trainer.accelerator
        dev = acc.device
        nan = float("nan")
        sums = [nan] * N_SUM
        maxs = [nan] * N_MAX
        adam_step = nan
        try:
            opt = self._opt()
            msq = usq = sqv = nst = psq = 0.0
            umax = 0.0
            for group in opt.param_groups:
                b1, b2 = group.get("betas", (0.9, 0.999))
                eps = group.get("eps", 1e-8)
                for p in group["params"]:
                    st = opt.state.get(p) if hasattr(opt, "state") else None
                    if not st or "exp_avg" not in st or p.numel() == 0:
                        continue
                    t = float(st["step"])
                    adam_step = t
                    m = st["exp_avg"].float()
                    v = st["exp_avg_sq"].float()
                    u = (m / (1.0 - b1 ** t)) / ((v / (1.0 - b2 ** t)).sqrt() + eps)
                    msq += float(m.pow(2).sum())
                    usq += float(u.pow(2).sum())
                    sqv += float(v.sqrt().sum())
                    nst += float(m.numel())
                    psq += float(p.float().pow(2).sum())
                    umax = max(umax, float(u.abs().max()))
            gsq = n = zero = gmax = 0.0
            has_pre = 0.0
            if self._pre is not None:
                gsq, n, zero, gmax = (float(x) for x in self._pre)
                has_pre = 1.0
            sums = [gsq, n, zero, msq, usq, sqv, nst, psq, has_pre]
            maxs = [gmax, umax]
        except Exception as exc:  # noqa: BLE001
            if not self._warned:
                print(f"[opt-stats] state read failed locally: {exc!r}", flush=True)
                self._warned = True
        self._pre = None
        vec = torch.tensor(sums + maxs, dtype=torch.float64, device=dev)
        allv = acc.gather(vec).reshape(-1, N_SUM + N_MAX)
        tot = allv[:, :N_SUM].sum(0)
        mx = allv[:, N_SUM:].max(0).values
        if not bool(torch.isfinite(tot).all()):
            return
        gsq, n, zero, msq, usq, sqv, nst, psq, has_pre = (float(x) for x in tot)
        values = {
            "opt_has_pre": min(1.0, has_pre),
            "opt_g_postclip_norm": math.sqrt(gsq),
            "opt_g_zero_frac": zero / n if n > 0 else nan,
            "opt_g_absmax": float(mx[0]),
            "opt_m_norm": math.sqrt(msq),
            "opt_update_unit_norm": math.sqrt(usq),
            "opt_update_unit_rms": math.sqrt(usq / nst) if nst > 0 else nan,
            "opt_update_unit_absmax": float(mx[1]),
            "opt_sqrt_v_mean": sqv / nst if nst > 0 else nan,
            "opt_param_norm": math.sqrt(psq),
            "opt_update_over_param_unit": math.sqrt(usq) / math.sqrt(psq) if psq > 0 else nan,
            "opt_adam_step": adam_step,
        }
        log = getattr(self.trainer, "_log_metrics", None)
        if log is not None:
            log("train", values)
