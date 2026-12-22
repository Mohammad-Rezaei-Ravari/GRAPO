"""Numerically safe sequence-level GRAPO loss.

Paper-faithful mode is on-policy and reference anchored. Reusing a rollout with
``num_iterations > 1`` is intentionally rejected unless an explicit reuse
correction is selected, because that setting is an extension of GRAPO rather
than the objective stated in the paper.
"""

from __future__ import annotations

import os
import math
import inspect
from typing import Dict, Tuple

import torch

from stdo.controller.curvature_controller import update_c_ema, update_curvature

_UC_HAS_ENTROPY = "entropy" in inspect.signature(update_curvature).parameters
from stdo.controller.reward_vector import (mode as _rv_mode, reward_mode as _rv_reward_mode,
    vector_mode as _rv_vector_mode, token_curvature as _rv_token_curvature,
    tensor_surrogate as _rv_tensor_surrogate, token_diagnostics as _rv_token_diagnostics)
from stdo.controller.signal_gate import compute_signal
from stdo.surrogate.alt_surrogates import ALT_GATE_RESPONSE, ALT_SURROGATES
from stdo.surrogate.log_cosh import surrogate_loss
from stdo.surrogate.tanh_gate import tanh_gate_surrogate
from .token_reduction import token_reduction_override


def _paper_reverse_kl_proxy(log_ratio: torch.Tensor) -> torch.Tensor:
    """Paper proxy: exp(Delta) - 1 - Delta, Delta=log(pi)-log(pi_ref)."""
    return torch.expm1(log_ratio) - log_ratio


def _forward_kl_k3(log_ratio: torch.Tensor) -> torch.Tensor:
    """TRL k3 proxy for KL(pi || pi_ref), sampled under pi."""
    return torch.expm1(-log_ratio) + log_ratio


def _validate_inputs(
    current_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    reference_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    completion_mask: torch.Tensor,
) -> None:
    shape = current_logprobs.shape
    if current_logprobs.ndim != 2:
        raise ValueError(f"log-prob tensors must have shape [B,T], got {shape}")
    for name, tensor in (
        ("old_logprobs", old_logprobs),
        ("reference_logprobs", reference_logprobs),
        ("completion_mask", completion_mask),
    ):
        if tensor.shape != shape:
            raise ValueError(f"{name}.shape={tensor.shape}, expected {shape}")
    if advantages.shape[0] != shape[0]:
        raise ValueError("advantages and log-probs must have the same batch size")
    for name, tensor in (
        ("current_logprobs", current_logprobs),
        ("old_logprobs", old_logprobs),
        ("reference_logprobs", reference_logprobs),
        ("advantages", advantages),
    ):
        if not torch.isfinite(tensor).all():
            raise FloatingPointError(f"{name} contains NaN or Inf")


def _global_ratio(local_num: torch.Tensor, local_den: torch.Tensor, reduce_fn) -> float:
    """Global sum(num)/sum(den), using a scalar mean-reduction on each rank."""
    num = float(local_num.detach().double().item())
    den = float(local_den.detach().double().item())
    if reduce_fn is not None:
        num = float(reduce_fn(num))
        den = float(reduce_fn(den))
    return num / max(den, 1e-12)


def _global_std(values: torch.Tensor, weights: torch.Tensor, reduce_fn) -> float:
    values = values.detach().double()
    weights = weights.detach().double()
    count = weights.sum()
    total = (values * weights).sum()
    total_sq = (values.square() * weights).sum()
    if reduce_fn is not None:
        count = torch.as_tensor(reduce_fn(float(count.item())), dtype=torch.float64)
        total = torch.as_tensor(reduce_fn(float(total.item())), dtype=torch.float64)
        total_sq = torch.as_tensor(reduce_fn(float(total_sq.item())), dtype=torch.float64)
    n = max(float(count.item()), 1.0)
    mean = float(total.item()) / n
    variance = max(float(total_sq.item()) / n - mean * mean, 0.0)
    return variance**0.5


_SAFE_BANNER = [False]  # [safe-restoring-v1]


def _asym_cap() -> float:
    """gamma from env STDO_ASYM_CAP; 0 disables. Must satisfy 0 <= gamma < 1."""
    raw = os.environ.get("STDO_ASYM_CAP", "0").strip() or "0"
    gamma = float(raw)
    if gamma < 0.0 or gamma >= 1.0:
        raise ValueError("STDO_ASYM_CAP must be in [0, 1); 0 disables")
    return gamma


def _bounded_restoring_surrogate(x, advantages, curvature, config, gamma):
    """Sign-safe bounded-restoring surrogate (see apply_safe_restoring.py)."""
    if not _SAFE_BANNER[0]:
        _SAFE_BANNER[0] = True
        if os.environ.get("RANK", "0") == "0":
            import sys as _sys
            print(f"[safe-restoring] gamma={gamma} mode={getattr(config, 'log_cosh_mode', 'eq')}",
                  file=_sys.stderr, flush=True)
    eps = max(float(getattr(config, "stdo_epsilon", 0.01)), 1e-6)
    mode = str(getattr(config, "log_cosh_mode", "eq")).lower()
    xd = x.detach()
    a = advantages.detach().to(xd.dtype)
    if a.shape != xd.shape:
        a = a.reshape(xd.shape)
    s = a.abs() + eps
    c = curvature.detach().to(xd.dtype)
    raw = s * torch.tanh(c * xd) if mode == "brc" else s * c * torch.tanh(xd)
    cap = gamma * s
    restoring = cap * torch.tanh(raw / cap)
    psi = a - restoring
    return psi * x  # d/dtheta = psi * d(x)/dtheta exactly


def _make_surrogate(
    x: torch.Tensor,
    advantages: torch.Tensor,
    curvature: torch.Tensor,
    config,
) -> torch.Tensor:
    family = str(getattr(config, "surrogate_family", "") or "").lower()
    if family in ALT_SURROGATES:
        return ALT_SURROGATES[family](x, advantages, curvature)[0]
    _gm = _asym_cap()  # [safe-restoring-v1]
    if _gm > 0.0 and bool(getattr(config, "use_log_cosh", False)):
        return _bounded_restoring_surrogate(x, advantages, curvature, config, _gm)
    if bool(getattr(config, "use_log_cosh", False)):
        return surrogate_loss(
            x,
            advantages,
            curvature,
            epsilon=float(getattr(config, "stdo_epsilon", 0.01)),
            mode=str(getattr(config, "log_cosh_mode", "eq")),
        )[0]
    if bool(getattr(config, "use_tanh_gate", True)):
        return tanh_gate_surrogate(x, advantages, curvature)[0]
    return advantages * x


# [stdo-patch:core-is-helper]
def apply_sampling_correction(surrogate, current, sampling_logprobs, mask, lengths, config):
    """Sequence-level (length-normalised) sampler->learner importance correction.

    r = mean_tokens( logp_learner(current) - logp_sampler ),  w = min(exp(r), cap),
    keep = |r| < vllm_is_mask.  Heuristic (geometric-mean ratio), not unbiased -> report as ablation.
    """
    mode = str(getattr(config, "vllm_is_mode", "off")).lower()
    nan = float("nan")
    info = {"stdo_is_w_mean": nan, "stdo_is_keep_frac": nan,
            "stdo_is_r_abs_mean": nan, "stdo_is_r_abs_max": nan}
    if mode == "off":
        return surrogate, info
    if sampling_logprobs is None:
        raise RuntimeError(
            "vllm_is_mode != 'off' but the batch has no sampling log-probs. "
            "Enable TRL's vllm_importance_sampling_correction so they are returned."
        )
    samp = sampling_logprobs.to(current.dtype)
    r_seq = ((current.detach() - samp) * mask).sum(dim=1) / lengths
    cap = float(getattr(config, "vllm_is_cap", 2.0))
    thr = float(getattr(config, "vllm_is_mask", 0.5))
    w = torch.exp(r_seq.clamp(-5.0, 5.0)).clamp(max=cap)
    keep = (r_seq.abs() < thr).to(current.dtype)
    if mode == "truncate":
        f = w
    elif mode == "mask":
        f = keep
    elif mode == "truncate_mask":
        f = w * keep
    else:
        raise ValueError("vllm_is_mode must be off|truncate|mask|truncate_mask")
    if surrogate.ndim == 2:
        f = f[:, None]
    info = {"stdo_is_w_mean": float(w.mean()), "stdo_is_keep_frac": float(keep.mean()),
            "stdo_is_r_abs_mean": float(r_seq.abs().mean()), "stdo_is_r_abs_max": float(r_seq.abs().max())}
    return surrogate * f.detach(), info


_ENT_GATE_BANNER = [False]  # [entropy-gate-v1]


def _entropy_gate_lambda(config, entropy, update_controller):
    """Proportional alarm in [0, 1] from EMA of batch entropy.

    Env: STDO_ENT_GATE=1 enables the gate; STDO_ENT_LO, STDO_ENT_HI,
    STDO_ENT_ALPHA, and STDO_ENT_WARMUP configure its threshold and warmup.
    """
    if os.environ.get("STDO_ENT_GATE", "0").strip() != "1" or entropy is None:
        return 0.0

    lo = float(os.environ.get("STDO_ENT_LO", "0.2"))
    hi = float(os.environ.get("STDO_ENT_HI", "0.4"))
    alpha = float(os.environ.get("STDO_ENT_ALPHA", "0.2"))
    warmup = int(os.environ.get("STDO_ENT_WARMUP", "60"))
    if not (0.0 <= lo < hi) or not (0.0 < alpha <= 1.0) or warmup < 0:
        raise ValueError("need 0<=LO<HI, 0<ALPHA<=1, WARMUP>=0")

    e = float(entropy)
    if not math.isfinite(e):
        return 0.0

    prev = getattr(config, "ent_ema", None)
    n = int(getattr(config, "ent_n", 0))
    if prev is None:
        ema = e
    elif update_controller:
        ema = (1.0 - alpha) * float(prev) + alpha * e
    else:
        ema = float(prev)
    config.ent_ema = ema

    if update_controller:
        n += 1
        config.ent_n = n

    if not _ENT_GATE_BANNER[0]:
        _ENT_GATE_BANNER[0] = True
        if os.environ.get("RANK", "0") == "0":
            import sys as _sys
            print(
                f"[entropy-gate] ACTIVE lo={lo} hi={hi} alpha={alpha} "
                f"warmup={warmup} neg_down={os.environ.get('STDO_ENT_NEG_DOWN', '0.8')}",
                file=_sys.stderr,
                flush=True,
            )

    if n <= warmup:
        return 0.0
    return min(1.0, max(0.0, (ema - lo) / (hi - lo)))


@torch.no_grad()
def _token_tail_metrics(delta, cur, ref, mask, lengths, low_p: float = 0.1,
                        big: float = 3.0, small_seq: float = 0.05) -> Dict[str, float]:
    """Token-level tail diagnostics of delta_t = log pi - log pi_ref (sampled tokens only).

    Tests whether a few low-probability tokens carry the drift while the sequence-mean
    delta (what the surrogate gate and the KL controller see) stays small.
    All values are python floats (NaN when undefined). Local-rank batch only.
    """
    nan = float("nan")
    keys = [
        "tok_abs_mean", "tok_abs_p99", "tok_abs_p999", "tok_abs_max", "tok_sq_mean",
        "tok_q_ratio", "frac_gt1", "frac_gt2", "frac_neg_gt1", "top1pct_sq_share",
        "lowp_frac", "lowp_sq_share", "lowp_delta_mean", "ref_lowp_up_frac",
        "hidden_seq_frac", "seq_max_over_mean_med", "last_tok_delta_mean",
        "last_tok_abs_mean", "argmax_relpos_mean", "seq_mean_abs_mean",
    ]
    out = {"stdo_tail_" + k: nan for k in keys}
    mb = mask > 0
    n = int(mb.sum().item())
    if n < 8:
        return out
    d = delta[mb].float()
    ad = d.abs()
    p_cur = cur[mb].float().exp()
    p_ref = ref[mb].float().exp()
    sq = d.square()
    tot_sq = sq.sum().clamp_min(1e-12)
    s, _ = ad.sort()
    q = lambda f: float(s[min(n - 1, int(f * (n - 1)))].item())
    k1 = max(1, int(0.01 * n))
    low = p_cur < low_p
    n_low = int(low.sum().item())

    out["stdo_tail_tok_abs_mean"] = float(ad.mean().item())
    out["stdo_tail_tok_abs_p99"] = q(0.99)
    out["stdo_tail_tok_abs_p999"] = q(0.999)
    out["stdo_tail_tok_abs_max"] = float(s[-1].item())
    out["stdo_tail_tok_sq_mean"] = float(sq.mean().item())
    out["stdo_tail_tok_q_ratio"] = float((sq.mean() / ad.mean().clamp_min(1e-9).square()).item())
    out["stdo_tail_frac_gt1"] = float((ad > 1.0).float().mean().item())
    out["stdo_tail_frac_gt2"] = float((ad > 2.0).float().mean().item())
    out["stdo_tail_frac_neg_gt1"] = float((d < -1.0).float().mean().item())
    out["stdo_tail_top1pct_sq_share"] = float((s[-k1:].square().sum() / tot_sq).item())
    out["stdo_tail_lowp_frac"] = float(n_low / n)
    if n_low > 0:
        out["stdo_tail_lowp_sq_share"] = float((sq[low].sum() / tot_sq).item())
        out["stdo_tail_lowp_delta_mean"] = float(d[low].mean().item())
    out["stdo_tail_ref_lowp_up_frac"] = float(((d > 1.0) & (p_ref < low_p)).float().mean().item())

    valid = mb.any(dim=1)
    if int(valid.sum().item()) > 0:
        masked_abs = delta.abs().masked_fill(~mb, 0.0)
        seq_max, seq_arg = masked_abs.max(dim=1)
        seq_mean = (delta * mask).sum(dim=1) / lengths
        seq_mean_abs = seq_mean.abs()
        v = valid
        out["stdo_tail_hidden_seq_frac"] = float(
            ((seq_max[v] > big) & (seq_mean_abs[v] < small_seq)).float().mean().item())
        out["stdo_tail_seq_max_over_mean_med"] = float(
            (seq_max[v] / (seq_mean_abs[v] + 1e-3)).median().item())
        out["stdo_tail_seq_mean_abs_mean"] = float(seq_mean_abs[v].mean().item())
        last_idx = (mb.sum(dim=1) - 1).clamp_min(0).long()
        last = delta.gather(1, last_idx[:, None]).squeeze(1)
        out["stdo_tail_last_tok_delta_mean"] = float(last[v].mean().item())
        out["stdo_tail_last_tok_abs_mean"] = float(last[v].abs().mean().item())
        rel = seq_arg.float() / mb.sum(dim=1).clamp_min(1).float()
        out["stdo_tail_argmax_relpos_mean"] = float(rel[v].mean().item())
    return out


def stdo_loss_from_trl_tensors(
    *,
    current_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    reference_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    completion_mask: torch.Tensor,
    config,
    reduce_fn=None,
    update_controller: bool = True,
    sampling_logprobs=None,
    entropy=None,
    global_step=None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute GRAPO loss, with opt-in probe and rescue for plain SAT."""
    _validate_inputs(
        current_logprobs,
        old_logprobs,
        reference_logprobs,
        advantages,
        completion_mask,
    )

    dtype = torch.float32
    current = current_logprobs.to(dtype)
    old = old_logprobs.to(dtype)
    reference = reference_logprobs.to(dtype)
    mask = completion_mask.to(dtype)

    rv_mode = _rv_mode()
    rv_vector = _rv_vector_mode()
    rv_reward = _rv_reward_mode()

    family = str(getattr(config, "surrogate_family", "") or "").lower()
    use_log_cosh = bool(getattr(config, "use_log_cosh", False))
    use_tanh_gate = bool(getattr(config, "use_tanh_gate", True))

    probe_requested = os.environ.get("SAT_PROBE", "0") == "1"
    rescue_requested = os.environ.get("SAT_RESCUE", "0") == "1"
    linear_requested = os.environ.get("SAT_LINEAR", "0") == "1"
    experiment_active = global_step is not None and (
        probe_requested or rescue_requested or linear_requested
    )

    probe_active = False
    rescue_active = False
    linear_active = False
    low_scale = 0.25

    def in_window(prefix, step):
        start = int(os.environ.get(f"{prefix}_START", "150"))
        stop = int(os.environ.get(f"{prefix}_STOP", "225"))
        if not 0 <= start < stop:
            raise ValueError(f"Require 0 <= {prefix}_START < {prefix}_STOP")
        return start <= step < stop

    if experiment_active:
        if rescue_requested and linear_requested:
            raise ValueError("SAT_RESCUE and SAT_LINEAR are mutually exclusive")
        if rv_vector or family in ALT_SURROGATES or use_log_cosh or not use_tanh_gate:
            raise ValueError(
                "SAT_PROBE, SAT_RESCUE and SAT_LINEAR require plain tanh SAT "
                "on the non-vector path"
            )

        step = int(global_step)
        if step < 0:
            raise ValueError("global_step must be non-negative")
        low_scale = float(os.environ.get("SAT_LOW_SCALE", "0.25"))
        if not 0.0 < low_scale <= 1.0:
            raise ValueError("SAT_LOW_SCALE must be in (0, 1]")

        probe_active = probe_requested and in_window("SAT_PROBE", step)
        rescue_active = rescue_requested and in_window("SAT_RESCUE", step)
        linear_active = linear_requested

    legacy = bool(getattr(config, "legacy_compat", False))
    if legacy:
        lp_min = float(getattr(config, "legacy_logprob_min", -20.0))
        current = current.clamp(min=lp_min, max=0.0)
        reference = reference.clamp(min=lp_min, max=0.0)

    token_counts = mask.sum(dim=1)
    valid_seq = (token_counts > 0).to(dtype)
    min_tokens = int(os.environ.get("STDO_MIN_TOKENS", "0"))
    if min_tokens > 0:
        valid_seq = valid_seq * (token_counts >= min_tokens).to(dtype)

    lengths = token_counts.clamp_min(1.0)
    valid_tokens = mask.sum().clamp_min(1.0)
    valid_seq_count = valid_seq.sum().clamp_min(1.0)
    seq_adv = advantages.reshape(advantages.shape[0], -1)[:, 0].to(dtype)

    length_power = float(getattr(config, "length_norm_power", 1.0))
    if length_power < 0.0:
        raise ValueError("length_norm_power must be non-negative")

    length_norm = lengths.pow(length_power)

    def seq_reduce(values):
        return (values * mask).sum(dim=1) / length_norm

    ref_delta_tok = current - reference
    old_delta_tok = current - old
    ref_delta_seq_raw = seq_reduce(ref_delta_tok)
    old_delta_seq_raw = seq_reduce(old_delta_tok)

    ratio_level = str(getattr(config, "ratio_level", "sequence")).lower()
    if ratio_level == "sequence":
        paper_x = (
            ref_delta_seq_raw.clamp(-20.0, 20.0)
            if legacy else ref_delta_seq_raw
        )
        delta_cap = float(
            os.environ.get("STDO_DELTA_CAP", getattr(config, "delta_cap", 0.0))
        )
        if delta_cap > 0.0:
            paper_x = paper_x.clamp(-delta_cap, delta_cap)
        old_x = old_delta_seq_raw
        adv = seq_adv
        weights = valid_seq
    elif ratio_level == "token":
        paper_x = ref_delta_tok
        old_x = old_delta_tok
        adv = seq_adv[:, None].expand_as(paper_x)
        weights = mask
        if rv_mode != "kl_seq":
            weights = mask * valid_seq[:, None] / lengths[:, None]
    else:
        raise ValueError("ratio_level must be 'sequence' or 'token'")

    weight_sum = weights.sum().clamp_min(1.0)

    def weighted_mean(values):
        return (values * weights).sum() / weight_sum

    agg = os.environ.get("STDO_LOSS_AGG", "seq").lower()
    norm = os.environ.get("STDO_ADV_NORM", "all").lower()
    custom_seq_agg = ratio_level == "sequence" and (agg != "seq" or norm != "all")

    policy_weights = weights
    if custom_seq_agg:
        if norm == "active":
            policy_weights = policy_weights * (seq_adv != 0).to(dtype)
        if agg == "token":
            policy_weights = policy_weights * lengths

    num_iterations = int(getattr(config, "num_iterations", 1))
    reuse_mode = str(getattr(config, "reuse_correction", "strict")).lower()
    if reuse_mode not in {"strict", "old_anchor"}:
        raise ValueError("reuse_correction must be 'strict' or 'old_anchor'")
    if num_iterations > 1 and reuse_mode == "strict":
        raise ValueError(
            "Paper-faithful GRAPO requires num_iterations=1. "
            "Use reuse_correction='old_anchor' for explicit rollout reuse."
        )

    # Preserve the optional legacy and configured clamps above.
    surrogate_x = (
        old_x if num_iterations > 1 and reuse_mode == "old_anchor" else paper_x
    )

    kl_mode = str(getattr(config, "controller_kl_mode", "paper_sequence")).lower()
    kl_cap = float(getattr(config, "kl_exp_cap", 30.0))

    if kl_mode == "paper_sequence":
        raw = ref_delta_seq_raw.detach()
        if legacy:
            clipped = raw.clamp(-10.0, 10.0)
            kl_elements = (torch.expm1(clipped) - clipped).clamp_min(0.0)
        else:
            kl_elements = _paper_reverse_kl_proxy(raw.clamp(max=kl_cap))

        ctrl_cap = float(
            os.environ.get(
                "STDO_CTRL_DELTA_CAP", getattr(config, "ctrl_delta_cap", 0.0)
            )
        )
        if ctrl_cap > 0.0:
            clipped = raw.clamp(-ctrl_cap, ctrl_cap)
            kl_elements = torch.expm1(clipped) - clipped

        kl_weights = valid_seq
    elif kl_mode == "token_forward":
        kl_elements = _forward_kl_k3(ref_delta_tok.detach().clamp(min=-kl_cap))
        kl_weights = mask
    else:
        raise ValueError(
            "controller_kl_mode must be 'paper_sequence' or 'token_forward'"
        )

    did_kl_update = bool(update_controller and not rv_reward)

    with torch.no_grad():
        kl_value = _global_ratio(
            (kl_elements * kl_weights).sum(),
            kl_weights.sum().clamp_min(1.0),
            reduce_fn,
        )
        adv_std = _global_std(seq_adv, valid_seq, reduce_fn)

        use_ema_kl = bool(getattr(config, "use_ema_kl", False))
        if update_controller and use_ema_kl:
            beta = float(config.beta_kl_ema)
            config.kl_ema = max(
                0.0,
                beta * float(config.kl_ema) + (1.0 - beta) * kl_value,
            )

        kl_signal = float(config.kl_ema) if use_ema_kl else kl_value
        signal = (
            float(compute_signal(adv_std, float(config.target_adv_std)))
            if bool(getattr(config, "use_signal_gate", False))
            else 1.0
        )

        if did_kl_update:
            fixed_c = getattr(config, "fixed_c_value", None)
            if fixed_c is not None:
                config.c_bar = float(fixed_c)
            else:
                if bool(getattr(config, "use_adaptive_c", False)):
                    controller_kwargs = {"entropy": entropy} if _UC_HAS_ENTROPY else {}
                    c_value, config.u_c = update_curvature(
                        kl_signal,
                        float(config.u_c),
                        config,
                        signal,
                        **controller_kwargs,
                    )
                else:
                    c_value = float(config.c_bar)

                config.c_bar = update_c_ema(
                    c_value,
                    float(config.c_bar),
                    float(config.beta_c_ema),
                    active=bool(getattr(config, "use_ema_c", False)),
                )

    c_base = float(config.c_bar)
    if not math.isfinite(c_base) or c_base <= 0.0:
        raise FloatingPointError(f"invalid curvature: {c_base}")

    curvature = torch.as_tensor(c_base, dtype=dtype, device=current.device)
    if not torch.isfinite(curvature) or curvature <= 0.0:
        raise FloatingPointError(f"invalid float32 curvature: {c_base}")

    token_c_scale = float(os.environ.get("SAT_TOKEN_C_SCALE", "1.0"))
    if not math.isfinite(token_c_scale) or not 0.0 < token_c_scale <= 1.0:
        raise ValueError("SAT_TOKEN_C_SCALE must be finite and in (0, 1]")

    if token_c_scale != 1.0:
        if ratio_level != "token":
            raise ValueError("SAT_TOKEN_C_SCALE requires ratio_level='token'")
        if (
            family in ALT_SURROGATES
            or use_log_cosh
            or not use_tanh_gate
        ):
            raise ValueError("SAT_TOKEN_C_SCALE requires plain tanh SAT")
        if probe_requested or rescue_requested or linear_requested:
            raise ValueError(
                "Disable SAT_PROBE, SAT_RESCUE and SAT_LINEAR "
                "for the token-c-scale experiment"
            )

    c_eff_scalar = c_base * low_scale if rescue_active else c_base
    c_eff = curvature * low_scale if rescue_active else curvature
    probe_metrics = {}

    if rv_vector:
        c_eff = _rv_token_curvature(surrogate_x, curvature, config)

    c_eff = c_eff * token_c_scale
    c_eff_scalar *= token_c_scale

    if rv_vector:
        surrogate = _rv_tensor_surrogate(surrogate_x, adv, c_eff, config)
    elif linear_active:
        surrogate = adv * surrogate_x
    else:
        surrogate = _make_surrogate(surrogate_x, adv, c_eff, config)

    with torch.no_grad():
        c_for_log = torch.broadcast_to(
            c_eff.detach(), surrogate_x.shape
        )
        c_mean = _global_ratio(
            (c_for_log * weights).sum(),
            weights.sum(),
            reduce_fn,
        )

    probe_metrics.update({
        "sat_token_c_scale": token_c_scale,
        "sat_c_eff_mean": c_mean,
        "sat_ratio_is_token": float(ratio_level == "token"),
    })

    def stable_sech2(z):
        t = torch.exp(-2.0 * z.abs())
        return 4.0 * t / (1.0 + t).square()

    if experiment_active:
        probe_metrics.update({
            "sat_c_eff": c_eff_scalar,
            "sat_rescue_active": float(rescue_active),
            "sat_linear_active": float(linear_active),
        })

    if probe_active:
        with torch.no_grad():
            x = surrogate_x.detach()
            w = policy_weights.detach()
            amp = w * adv.detach().abs()
            den = w.sum()
            c_low = curvature * low_scale

            # All ranks must enter these collectives in the same order.
            linear_coef = _global_ratio(amp.sum(), den, reduce_fn)
            base_coef = _global_ratio(
                (amp * stable_sech2(curvature * x)).sum(), den, reduce_fn
            )
            low_coef = _global_ratio(
                (amp * stable_sech2(c_low * x)).sum(), den, reduce_fn
            )
            probe_metrics.update({
                "sat_probe_abscoef_base": base_coef,
                "sat_probe_abscoef_low": low_coef,
                "sat_probe_abscoef_linear": linear_coef,
                "sat_probe_has_adv": float(linear_coef > 0.0),
                "sat_probe_retained_base": (
                    base_coef / linear_coef if linear_coef > 0.0 else 0.0
                ),
                "sat_probe_retained_low": (
                    low_coef / linear_coef if linear_coef > 0.0 else 0.0
                ),
            })

    ent_lam = _entropy_gate_lambda(config, entropy, update_controller)
    if ent_lam > 0.0:
        neg_down = float(os.environ.get("STDO_ENT_NEG_DOWN", "0.8"))
        if not 0.0 <= neg_down < 1.0:
            raise ValueError("STDO_ENT_NEG_DOWN must be in [0, 1)")
        neg = (adv.detach() < 0).to(surrogate.dtype)
        surrogate = surrogate * (1.0 - neg_down * ent_lam * neg)

    outlier_tau = float(getattr(config, "outlier_tau", 0.0))
    outlier_scale = max(float(getattr(config, "outlier_scale", 0.25)), 1e-6)
    if outlier_tau > 0.0 and use_log_cosh:
        excess = (surrogate_x.detach().abs() - outlier_tau).clamp_min(0.0)
        surrogate = surrogate * torch.exp(-(excess / outlier_scale).square())

    surrogate, is_info = apply_sampling_correction(
        surrogate, current, sampling_logprobs, mask, lengths, config
    )

    eps_low = float(getattr(config, "epsilon_low", 0.2))
    eps_high = float(getattr(config, "epsilon_high", eps_low))
    old_ratio = torch.exp(old_x.detach().clamp(-20.0, 20.0))
    clip_fraction = weighted_mean(
        ((old_ratio < 1.0 - eps_low) | (old_ratio > 1.0 + eps_high)).to(dtype)
    )

    reduction = os.environ.get("STDO_TOKEN_REDUCTION", "").strip()
    if reduction:
        if rv_mode != "vector_kl" or ratio_level != "token":
            raise ValueError("This reduction ablation requires token-wise vector_kl")
        policy_loss = token_reduction_override(
            surrogate, mask * valid_seq[:, None], sync_dist=True
        )
    elif custom_seq_agg:
        numerator = (-surrogate * policy_weights).sum()
        denominator = policy_weights.sum()
        if os.environ.get("STDO_GLOBAL_NORM", "0") == "1" and reduce_fn is not None:
            global_den = float(reduce_fn(float(denominator.detach().item())))
            policy_loss = numerator / max(global_den, 1e-8)
        else:
            policy_loss = numerator / denominator.clamp_min(1e-8)
    else:
        policy_loss = weighted_mean(-surrogate)

    loss = policy_loss
    kl_penalty = current.new_zeros(())
    if bool(getattr(config, "use_kl_loss", False)) and float(config.beta_kl) > 0.0:
        per_token_kl = _forward_kl_k3(ref_delta_tok.clamp(min=-kl_cap))
        kl_penalty = (per_token_kl * mask).sum() / valid_tokens
        loss = loss + float(config.beta_kl) * kl_penalty

    if not torch.isfinite(loss):
        raise FloatingPointError("GRAPO loss became NaN or Inf")

    nan = float("nan")
    pos_f = neg_f = pos_d = neg_d = nan
    max_delta_len = nan
    outlier_frac = nan
    outlier_weight_mean = 1.0
    vector_metrics = {}

    with torch.no_grad():
        x = surrogate_x.detach()
        a = adv.detach()

        if ratio_level == "token" and rv_mode != "kl_seq":
            vector_metrics = _rv_token_diagnostics(x, a, c_eff, mask, config)
            gate_mean = float(vector_metrics["rv_response_mean"])
            if linear_active:
                vector_metrics["rv_response_mean"] = 1.0
                gate_mean = 1.0
        elif linear_active:
            gate_mean = 1.0
        elif rv_vector:
            # No scalar conversion of a per-token curvature tensor.
            gate_mean = nan
        else:
            gate_mean = gate_response_mean(x, c_eff_scalar, config)

        if ratio_level == "sequence":
            g = None
            if linear_active:
                g = a
            elif not rv_vector and family not in ALT_SURROGATES:
                if use_log_cosh:
                    eps = float(getattr(config, "stdo_epsilon", 0.01))
                    brc = str(getattr(config, "log_cosh_mode", "eq")).lower() == "brc"
                    gamma = _asym_cap()
                    scale = a.abs() + (max(eps, 1e-6) if gamma > 0.0 else eps)
                    raw_restore = (
                        scale * torch.tanh(c_eff * x)
                        if brc else scale * c_eff * torch.tanh(x)
                    )
                    if gamma > 0.0:
                        cap = gamma * scale
                        raw_restore = cap * torch.tanh(raw_restore / cap)
                    g = a - raw_restore
                elif use_tanh_gate:
                    g = a * (1.0 - torch.tanh(c_eff * x).square())

            if g is not None:
                pos = (a > 0) & (valid_seq > 0)
                neg = (a < 0) & (valid_seq > 0)
                if bool(pos.any()):
                    pos_f = float((g[pos] / a[pos]).mean().item())
                    pos_d = float(x[pos].mean().item())
                if bool(neg.any()):
                    neg_f = float((g[neg] / a[neg]).mean().item())
                    neg_d = float(x[neg].mean().item())

            if x.numel() > 0:
                abs_x = x.abs() * valid_seq
                idx = int(abs_x.argmax().item())
                max_delta_len = float(lengths[idx].item())
                threshold = outlier_tau if outlier_tau > 0.0 else 0.5
                outlier_frac = float(
                    (((abs_x > threshold).to(dtype) * valid_seq).sum()
                     / valid_seq_count).item()
                )
                if outlier_tau > 0.0:
                    excess = (abs_x - outlier_tau).clamp_min(0.0)
                    outlier_weight_mean = float(
                        torch.exp(-(excess / outlier_scale).square()).mean().item()
                    )

        ref_abs = weighted_mean(paper_x.detach().abs())
        old_abs = weighted_mean(old_x.detach().abs())
        old_ratio_mean = weighted_mean(old_ratio)
        raw_max = (
            float(ref_delta_seq_raw.detach().abs().max().item())
            if ref_delta_seq_raw.numel() else 0.0
        )
        seq_len = (lengths * valid_seq).sum() / valid_seq_count

    ent_ema = getattr(config, "ent_ema", None)
    grad_asym = (
        neg_f / pos_f
        if math.isfinite(pos_f) and math.isfinite(neg_f) and abs(pos_f) > 1e-12
        else nan
    )

    metrics: Dict[str, float] = {
        "stdo_ent_gate": float(ent_lam),
        "stdo_ent_ema": nan if ent_ema is None else float(ent_ema),
        "stdo_ent_n": float(getattr(config, "ent_n", 0)),
        "stdo_entropy": nan if entropy is None else float(entropy),
        "stdo_loss": float(loss.detach().item()),
        "stdo_policy_loss": float(policy_loss.detach().item()),
        "stdo_kl_penalty": float(kl_penalty.detach().item()),
        "stdo_curvature": c_base,
        "stdo_signal": float(signal),
        "stdo_adv_std": float(adv_std),
        "stdo_kl": float(kl_value),
        "stdo_delta_abs": float(ref_abs.item()),
        "stdo_delta_ref_abs": float(ref_abs.item()),
        "stdo_delta_old_abs": float(old_abs.item()),
        "stdo_delta_ref_max": raw_max,
        "stdo_old_ratio_mean": float(old_ratio_mean.item()),
        "stdo_old_clip_fraction": float(clip_fraction.item()),
        "stdo_gate_response": float(gate_mean),
        "stdo_gfac_pos": pos_f,
        "stdo_gfac_neg": neg_f,
        "stdo_asym_cap": _asym_cap(),
        "stdo_ctrl_alarm_n": float(getattr(config, "ctrl_alarm_n", 0)),
        "stdo_ctrl_healthy_n": float(getattr(config, "ctrl_healthy_n", 0)),
        "stdo_grad_asym": grad_asym,
        "stdo_delta_pos": pos_d,
        "stdo_delta_neg": neg_d,
        "stdo_tokens": int(mask.sum().item()),
        "stdo_seq_len": float(seq_len.item()),
        "stdo_controller_updated": float(bool(update_controller)),
        "stdo_multi_iteration_extension": float(num_iterations > 1),
        "stdo_delta_max_len": max_delta_len,
        "stdo_outlier_frac": outlier_frac,
        "stdo_outlier_w_mean": outlier_weight_mean,
        "rv_kl_controller_updated": float(did_kl_update),
    }
    metrics.update(
        _token_tail_metrics(
            ref_delta_tok.detach(),
            current.detach(),
            reference.detach(),
            mask,
            lengths,
        )
    )
    metrics.update(is_info)
    metrics.update(vector_metrics)
    metrics.update(probe_metrics)
    return loss, metrics

def gate_response_mean(delta: torch.Tensor, c: float, config) -> float:
    """Mean normalized gradient-response factor for the active surrogate."""
    family = str(getattr(config, "surrogate_family", "") or "").lower()
    c_tensor = torch.as_tensor(c, dtype=delta.dtype, device=delta.device)
    if family in ALT_GATE_RESPONSE:
        response = ALT_GATE_RESPONSE[family](delta, c_tensor)
    elif bool(getattr(config, "use_log_cosh", False)):
        mode = str(getattr(config, "log_cosh_mode", "eq")).lower()
        arg = delta if mode == "eq" else c_tensor * delta
        response = 1.0 - torch.tanh(arg).square()
    elif bool(getattr(config, "use_tanh_gate", True)):
        response = 1.0 - torch.tanh(c_tensor * delta).square()
    else:
        return 1.0
    return float(response.detach().float().mean().item())
