# tanh-gate surrogate
"""
STDO Tanh-Gate Surrogate (Ablation variant)

ℓ_tanh(Δ; A, c) = A · tanh(c·Δ) / c

مشتقات:
  ∂ℓ/∂Δ   = A · sech²(c·Δ)        → gate_deriv ∈ [0, 1]
  ∂²ℓ/∂Δ² = −2Ac · tanh(c·Δ)·sech²(c·Δ)   → علامت وابسته به sgn(A·Δ)

نکته نظری:
  tanh concavity فقط روی {Δ>0, A>0} و {Δ<0, A<0} تضمین است.
  برخلاف log-cosh که همه‌جا concave است.
  concavity_check_frac < 1.0 در این surrogate طبیعی است.

Lipschitz:
  L = |A|                           → مستقل از c (Theorem 2 ساده‌تر)

Smoothness:
  β = 2·|A|·c                       → از d²/dΔ² tanh = −2c·tanh·sech²
"""

from typing import Tuple

import torch


def tanh_gate_surrogate(
    delta:      torch.Tensor,   # log(p/q) per token
    advantages: torch.Tensor,   # Â per sequence (broadcast)
    c:          torch.Tensor,   # curvature scalar (EMA c_bar)
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns:
        surrogate  : ℓ_tanh(Δ; A, c)            shape = delta.shape
        grad_delta : ∂ℓ/∂Δ = A·sech²(c·Δ)       shape = delta.shape
        gate_deriv : sech²(c·Δ) ∈ [0,1]          shape = delta.shape

    مثال:
        surr, grad, gate = tanh_gate_surrogate(delta, A, c_bar)
        policy_loss = -surr.mean()
    """
    x          = c * delta
    tanh_x     = torch.tanh(x)
    sech2_x    = 1.0 - tanh_x ** 2               # sech²(cΔ) ∈ [0, 1]

    surr       = advantages * tanh_x / (c + 1e-8)
    grad_delta = advantages * sech2_x             # ∂ℓ/∂Δ
    gate_deriv = sech2_x                          # برای gate_deriv_mean لاگ

    return surr, grad_delta, gate_deriv


def lipschitz_bound(advantages: torch.Tensor) -> float:
    """
    L_hat = |A_mean|    [Theorem 2 برای tanh]

    |∂ℓ/∂Δ| = |A·sech²(cΔ)| ≤ |A|
    """
    return max(float(advantages.abs().mean().item()), 1e-8)


def smoothness_bound(
    advantages: torch.Tensor,
    c: float,
) -> float:
    """
    β_hat = 2·|A_mean|·c    [از |∂²ℓ/∂Δ²| ≤ 2|A|c]

    ∂²ℓ/∂Δ² = −2Ac·tanh(cΔ)·sech²(cΔ)
    |∂²ℓ/∂Δ²| ≤ 2|A|c   (چون |tanh|≤1 و sech²≤1)
    """
    adv_abs = float(advantages.abs().mean().item())
    return max(2.0 * adv_abs * c, 1e-8)