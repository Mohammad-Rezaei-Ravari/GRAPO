import re

import torch
from transformers import TrainerCallback

from stdo.ref_update import soft_ema_reference_update

_WRAP = re.compile(r"(_fsdp_wrapped_module\.|_checkpoint_wrapped_module\.|_orig_mod\.)")


class _ParamView:
    """state_dict() را از پارامترهای محلی (shard-local در FSDP) می‌سازد."""

    def __init__(self, tensors):
        self._tensors = tensors

    def state_dict(self):
        return self._tensors


def _named_local_params(model):
    return {
        _WRAP.sub("", name): param.data
        for name, param in model.named_parameters()
    }


class SoftRefEMACallback(TrainerCallback):
    def __init__(self, trainer, stdo_config):
        self.trainer = trainer
        self.cfg = stdo_config
        self._disabled = False
        self._warned = False

    def _any_rank(self, flag):
        """True on EVERY rank if the flag is set on at least one rank."""
        tensor = torch.tensor(
            1.0 if flag else 0.0,
            dtype=torch.float32,
            device=self.trainer.accelerator.device,
        )
        reduced = self.trainer.accelerator.reduce(tensor, reduction="sum")
        return bool(reduced.item() > 0.0)

    def on_step_end(self, args, state, control, **kwargs):
        cfg = self.cfg
        cfg.step_idx = int(state.global_step)

        # Both conditions are identical on every rank (they only change
        # through the synchronized path below).
        if self._disabled or not cfg.use_soft_ref_ema:
            return

        ref_model = getattr(self.trainer, "ref_model", None)
        policy = getattr(self.trainer, "model_wrapped", None) or self.trainer.model

        local_error = None
        info = None

        if ref_model is None:
            local_error = "ref_model is None"
        else:
            try:
                policy_params = _named_local_params(policy)
                ref_params = _named_local_params(ref_model)
                common = {
                    name for name in ref_params
                    if name in policy_params
                    and policy_params[name].shape == ref_params[name].shape
                    and ref_params[name].numel() > 0
                }
                if not common:
                    raise RuntimeError("no matching parameters between policy and ref")

                metrics = self.trainer._metrics["train"]
                reward_hist = metrics.get("reward", [])
                reward_mean = float(reward_hist[-1]) if reward_hist else 0.0

                kl_hist = metrics.get("stdo_kl", [])
                kl_gate_value = (
                    float(cfg.kl_ema) if cfg.use_ema_kl
                    else (float(kl_hist[-1]) if kl_hist else float("inf"))
                )
                step_log = {
                    "kl_ema": kl_gate_value,
                    "reward_mean": reward_mean,
                    "curvature_c_t": float(cfg.c_bar),
                }

                info = soft_ema_reference_update(
                    _ParamView({n: policy_params[n] for n in common}),
                    _ParamView({n: ref_params[n] for n in common}),
                    cfg,
                    step_log,
                )
            except Exception as exc:
                local_error = repr(exc)

        # Synchronize the failure decision: if ANY rank failed, ALL ranks
        # disable together, so no rank waits alone in a collective below.
        if self._any_rank(local_error is not None):
            self._disabled = True
            if local_error is not None:
                print(
                    f"[SoftRef] rank={self.trainer.accelerator.process_index} "
                    f"error: {local_error}",
                    flush=True,
                )
            if self.trainer.accelerator.is_main_process:
                print(
                    "[SoftRef] disabled on all ranks. Note: the reference "
                    "model may be partially updated on ranks that did not fail.",
                    flush=True,
                )
            return

        self.trainer._log_metrics(
            "train",
            {
                "ref_ema_active": float(info["ref_ema_active"]),
                "ref_ema_param_delta": info["ref_ema_param_delta"],
            },
        )

        if (
            self.trainer.accelerator.is_main_process
            and state.global_step % 10 == 0
            and info["ref_ema_blocked_reason"]
        ):
            print(f"[SoftRef] step={state.global_step} blocked: {info['ref_ema_blocked_reason']}")