# tanh-gate surrogate

from typing import Tuple

import torch


def tanh_gate_surrogate(
    delta:      torch.Tensor,   # log(p/q) per token
    advantages: torch.Tensor,   # Â per sequence (broadcast)
    c:          torch.Tensor,   # curvature scalar (EMA c_bar)
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x          = c * delta
    tanh_x     = torch.tanh(x)
    sech2_x    = 1.0 - tanh_x ** 2               # sech²(cΔ) ∈ [0, 1]

    surr       = advantages * tanh_x / (c + 1e-8)
    grad_delta = advantages * sech2_x             # ∂ℓ/∂Δ
    gate_deriv = sech2_x

    return surr, grad_delta, gate_deriv


def lipschitz_bound(advantages: torch.Tensor) -> float:
    return max(float(advantages.abs().mean().item()), 1e-8)


def smoothness_bound(
    advantages: torch.Tensor,
    c: float,
) -> float:
    adv_abs = float(advantages.abs().mean().item())
    return max(2.0 * adv_abs * c, 1e-8)
