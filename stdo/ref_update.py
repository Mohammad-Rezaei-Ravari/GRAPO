import torch
from typing import Dict, Any


@torch.no_grad()
def soft_ema_reference_update(
    model_policy: torch.nn.Module,
    model_ref:    torch.nn.Module,
    config,
    step_log:     Dict[str, Any],
) -> Dict[str, Any]:
    """
    Soft EMA update روی ref_model:  π_old ← (1−τ)·π_old + τ·π_θ

    شرط‌های اعمال (gate):
      1. use_soft_ref_ema = True
      2. step_idx ≥ soft_ref_min_step         (warmup)
      3. kl_ema   < soft_ref_kl_gate          (KL پایین است)
      4. reward_mean ≥ soft_ref_rew_gate      (reward کافی است)
      5. c_t < c_max * soft_ref_ct_gate       (فقط STDO — اگر curvature_c_t موجود نباشد skip)

    Gate 5 فقط برای STDO فعال است.
    GRPO / SAPO چون curvature_c_t ندارند، این gate را نمی‌بینند.
    """
    info: Dict[str, Any] = {
        "ref_ema_active":        False,
        "ref_ema_tau_used":      0.0,
        "ref_ema_param_delta":   0.0,
        "ref_ema_blocked_reason": "",
    }

    # ── Gate 1: feature flag ──────────────────────────────────────
    if not config.use_soft_ref_ema:
        info["ref_ema_blocked_reason"] = "disabled"
        return info

    # ── Gate 2: warmup ────────────────────────────────────────────
    if config.step_idx < config.soft_ref_min_step:
        info["ref_ema_blocked_reason"] = (
            f"warmup ({config.step_idx}/{config.soft_ref_min_step})"
        )
        return info

    # ── Gate 3: KL EMA ───────────────────────────────────────────
    kl_ema = float(step_log.get("kl_ema", float("inf")))
    if kl_ema >= config.soft_ref_kl_gate:
        config.soft_ref_active = False
        info["ref_ema_blocked_reason"] = (
            f"kl_ema={kl_ema:.4f} >= gate={config.soft_ref_kl_gate}"
        )
        return info

    # ── Gate 4: reward ────────────────────────────────────────────
    reward_mean = float(step_log.get("reward_mean", 0.0))
    if reward_mean < config.soft_ref_rew_gate:
        config.soft_ref_active = False
        info["ref_ema_blocked_reason"] = (
            f"reward={reward_mean:.3f} < gate={config.soft_ref_rew_gate}"
        )
        return info

    # ── Gate 5: curvature (فقط STDO) ─────────────────────────────
    # curvature_c_t در GRPO/SAPO موجود نیست → sentinel = None → gate skip
    c_t_raw = step_log.get("curvature_c_t", None)
    if c_t_raw is not None:
        c_t      = float(c_t_raw)
        c_thresh = float(config.c_max) * float(config.soft_ref_ct_gate)
        if c_t >= c_thresh:
            config.soft_ref_active = False
            info["ref_ema_blocked_reason"] = (
                f"c_t={c_t:.3f} >= c_thresh={c_thresh:.3f} (curvature too high)"
            )
            return info

    # ── EMA روی state_dict ────────────────────────────────────────
    # π_old ← (1−τ)·π_old + τ·π_θ
    tau         = float(config.soft_ref_tau)
    total_delta = 0.0
    n_tensors   = 0

    policy_sd = model_policy.state_dict()
    ref_sd    = model_ref.state_dict()

    for name, ref_tensor in ref_sd.items():
        if name not in policy_sd:
            continue
        if not ref_tensor.is_floating_point():
            # int tensors (position_ids, token_type_ids, ...) — skip
            continue

        new_tensor = policy_sd[name]
        if ref_tensor.dtype != new_tensor.dtype:
            new_tensor = new_tensor.to(ref_tensor.dtype)

        total_delta += float((new_tensor - ref_tensor).abs().mean().item())
        n_tensors   += 1

        # in-place EMA روی ref_model
        ref_tensor.mul_(1.0 - tau).add_(tau * new_tensor)

    config.soft_ref_active  = True
    config.soft_ref_steps  += 1

    info.update({
        "ref_ema_active":         True,
        "ref_ema_tau_used":       tau,
        "ref_ema_param_delta":    total_delta / max(n_tensors, 1),
        "ref_ema_blocked_reason": "",
    })
    return info