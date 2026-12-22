#!/usr/bin/env python3
import functools
import inspect
import math
import os
import runpy

import torch

from stdo_trl.losses import stdo_core as core


def env_float(name, default):
    value = float(os.environ.get(name, default))
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


ALPHA_POS = env_float("SIGN_C_POS", "1.0")
ALPHA_NEG = env_float("SIGN_C_NEG", "1.0")
ASYMMETRIC = ALPHA_POS != ALPHA_NEG
PATCH_LABEL = "signsat_v1"


def sech2(z):
    t = torch.exp(-2.0 * z.abs())
    return 4.0 * t / (1.0 + t).square()


def is_plain_sat(config):
    family = str(getattr(config, "surrogate_family", "") or "").lower()
    return (
        family not in core.ALT_SURROGATES
        and not bool(getattr(config, "use_log_cosh", False))
        and bool(getattr(config, "use_tanh_gate", True))
    )


def broadcast_adv(advantages, x):
    a = advantages.detach().to(dtype=x.dtype, device=x.device)
    if a.shape == x.shape:
        return a
    if a.ndim == 1 and x.ndim == 2 and a.shape[0] == x.shape[0]:
        a = a[:, None]
    return torch.broadcast_to(a, x.shape)


def sign_curvature(x, advantages, curvature):
    a = broadcast_adv(advantages, x)
    scale = torch.where(
        a > 0,
        torch.full_like(x, ALPHA_POS),
        torch.where(
            a < 0,
            torch.full_like(x, ALPHA_NEG),
            torch.ones_like(x),
        ),
    )
    c = torch.as_tensor(
        curvature, dtype=x.dtype, device=x.device
    ).detach()
    return c * scale


# Explicitly disable the reward-field extension for this experiment.
# This is a new plain-surrogate protocol, not a reproduction of RV runs.
for helper, result in (
    ("_rv_mode", "kl_seq"),
    ("_rv_vector_mode", False),
    ("_rv_reward_mode", False),
):
    if hasattr(core, helper):
        setattr(core, helper, lambda result=result: result)

original_make = core._make_surrogate
original_loss = core.stdo_loss_from_trl_tensors


def patched_make(x, advantages, curvature, config):
    if not is_plain_sat(config):
        if ALPHA_POS != 1.0 or ALPHA_NEG != 1.0:
            raise ValueError("Sign-dependent curvature is enabled only for SAT")
        return original_make(x, advantages, curvature, config)

    if ALPHA_POS == 1.0 and ALPHA_NEG == 1.0:
        return original_make(x, advantages, curvature, config)

    if str(getattr(config, "ratio_level", "")).lower() != "token":
        raise ValueError("Modified sign curvature requires token-level SAT")

    c = sign_curvature(x, advantages, curvature)
    return advantages * torch.tanh(c * x) / c


core._make_surrogate = patched_make

accepted_args = inspect.signature(original_loss)


@functools.wraps(original_loss)
def patched_loss(*args, **kwargs):
    bound = accepted_args.bind(*args, **kwargs)
    bound.apply_defaults()
    inputs = bound.arguments

    config = inputs["config"]
    ratio_level = str(getattr(config, "ratio_level", "sequence")).lower()

    if (
        not is_plain_sat(config)
        and (ALPHA_POS != 1.0 or ALPHA_NEG != 1.0)
    ):
        raise ValueError("Non-unit SIGN_C values require SAT")

    if ratio_level == "sequence" and (
        ALPHA_POS != 1.0 or ALPHA_NEG != 1.0
    ):
        raise ValueError("This package changes c only for token-level SAT")

    loss, metrics = original_loss(*args, **kwargs)

    metrics["signsat_patch_active"] = 1.0
    metrics["signsat_alpha_pos"] = ALPHA_POS
    metrics["signsat_alpha_neg"] = ALPHA_NEG
    metrics["signsat_ratio_is_token"] = float(ratio_level == "token")
    metrics["signsat_field_disabled"] = 1.0

    # Recompute the actual SAT response using the same token coordinate.
    if is_plain_sat(config) and ratio_level == "token":
        with torch.no_grad():
            current = inputs["current_logprobs"].detach().float()
            reference = inputs["reference_logprobs"].detach().float()
            mask = inputs["completion_mask"].detach().float()
            advantages = inputs["advantages"].detach().float()

            if bool(getattr(config, "legacy_compat", False)):
                low = float(getattr(config, "legacy_logprob_min", -20.0))
                current = current.clamp(min=low, max=0.0)
                reference = reference.clamp(min=low, max=0.0)

            x = current - reference
            a = advantages.reshape(advantages.shape[0], -1)[:, 0, None]
            a = torch.broadcast_to(a, x.shape)
            c = sign_curvature(x, a, float(config.c_bar))
            response = sech2(c * x)

            lengths = mask.sum(dim=1).clamp_min(1.0)
            # [signsat-token-diagnostics-v2]
            # Match the kl_seq token loss; loss itself is unchanged.
            weights = mask

            min_tokens = int(os.environ.get("STDO_MIN_TOKENS", "0"))
            if min_tokens > 0:
                weights *= (
                    mask.sum(dim=1) >= min_tokens
                ).float()[:, None]

            reduce_fn = inputs.get("reduce_fn")

            def mean(value, weight):
                return core._global_ratio(
                    (value * weight).sum(), weight.sum(), reduce_fn
                )

            def total(weight):
                value = float(weight.sum().item())
                return (
                    float(reduce_fn(value))
                    if reduce_fn is not None else value
                )

            pos_w = weights * (a > 0)
            neg_w = weights * (a < 0)
            amp = weights * a.abs()

            # All ranks execute these collectives in the same order.
            gate_all = mean(response, weights)
            gate_pos = mean(response, pos_w)
            gate_neg = mean(response, neg_w)
            c_mean = mean(c, weights)
            sat_coef = mean(a.abs() * response, weights)
            linear_coef = mean(a.abs(), weights)
            retained = mean(response, amp)
            pos_present = total(pos_w) > 0
            neg_present = total(neg_w) > 0

            metrics.update({
                "stdo_gate_response": gate_all,
                "signsat_gate_pos": gate_pos,
                "signsat_gate_neg": gate_neg,
                "signsat_has_pos": float(pos_present),
                "signsat_has_neg": float(neg_present),
                "signsat_c_eff_mean": c_mean,
                "signsat_abscoef": sat_coef,
                "signsat_linear_abscoef": linear_coef,
                "signsat_adv_weighted_gate": retained,
            })

            # Invalidate RV-specific diagnostics: no RV field is active here.
            for key in list(metrics):
                if key.startswith("rv_"):
                    metrics.pop(key)

    return loss, metrics


core.stdo_loss_from_trl_tensors = patched_loss

# Also patch the alias used by the trainer if already imported.
import stdo_trl.trainers.stdo_trainer as trainer_module
trainer_module.stdo_loss_from_trl_tensors = patched_loss

print(
    f"[{PATCH_LABEL}] alpha_pos={ALPHA_POS} alpha_neg={ALPHA_NEG}; "
    "plain reference-anchored protocol; reward field disabled",
    flush=True,
)

if __name__ == "__main__":
    runpy.run_module("stdo_trl.scripts.train_stdo", run_name="__main__")