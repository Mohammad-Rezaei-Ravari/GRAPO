import math
from typing import Tuple, Literal

import torch
import torch.nn.functional as F

_LOG2 = math.log(2.0)

def logcosh(x: torch.Tensor) -> torch.Tensor:
    """
    log(cosh(x)) — numerically stable برای همه x.
    log cosh(x) = |x| − log2 + softplus(−2|x|)
    """
    abs_x = x.abs()
    return abs_x - _LOG2 + F.softplus(-2.0 * abs_x)


def surrogate_loss(
    delta: torch.Tensor,        # log(p/q) per token
    advantages: torch.Tensor,   # Â per sequence (broadcast)
    c: torch.Tensor,            # curvature scalar (EMA c_bar)
    epsilon: float = 0.01,
    mode: Literal["eq", "brc"] = "brc"
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    محاسبه مقدار تابع زیان (Surrogate)، گرادیان و قطر هسین برای دو حالت eq و brc.

    حالت eq (اصلی):
        ℓ_eq(Δ) = A·Δ − (|A|+ε)·c·logcosh(Δ)

    حالت brc:
        ℓ_brc(Δ) = A·Δ − (|A|+ε)/c · logcosh(c·Δ)
    """
    scale = advantages.abs() + epsilon  # |A| + ε (> 0)

    if mode == "eq":
        # ℓ_eq = A·Δ − (|A|+ε)·c·logcosh(Δ)
        surr = advantages * delta - (scale * c) * logcosh(delta)
        
        tanh_delta = torch.tanh(delta)
        sech2_delta = 1.0 - tanh_delta ** 2
        
        # ∂ℓ/∂Δ = A − (|A|+ε)·c·tanh(Δ)
        grad_delta = advantages - (scale * c) * tanh_delta
        
        # −∂²ℓ/∂Δ² = (|A|+ε)·c·sech²(Δ) > 0
        hess_diag = scale * c * sech2_delta

    elif mode == "brc":
        # ℓ_brc = A·Δ − (|A|+ε)/c · logcosh(c·Δ)
        c_delta = c * delta
        surr = advantages * delta - (scale / c) * logcosh(c_delta)
        
        tanh_cdelta = torch.tanh(c_delta)
        sech2_cdelta = 1.0 - tanh_cdelta ** 2
        
        # ∂ℓ/∂Δ = A − (|A|+ε)·tanh(c·Δ)
        grad_delta = advantages - scale * tanh_cdelta
        
        # −∂²ℓ/∂Δ² = (|A|+ε)·c·sech²(c·Δ) > 0
        hess_diag = scale * c * sech2_cdelta

    else:
        raise ValueError(f"Invalid mode: {mode}. Choose 'eq' or 'brc'.")

    return surr, grad_delta, hess_diag


def optimal_delta(
    advantages: torch.Tensor,
    c: torch.Tensor,
    epsilon: float = 0.01,
    mode: Literal["eq", "brc"] = "brc"
) -> torch.Tensor:
    """
    محاسبه Δ بهینه (Δ*) برای هر دو حالت.
    
    eq: Δ* = atanh( A / ((|A|+ε)·c) )
    brc:  Δ* = atanh( A / (|A|+ε) ) / c
    """
    if mode == "eq":
        rho = advantages / ((advantages.abs() + epsilon) * c)
        # برای حالت eq ممکن است rho از بازه [-1, 1] خارج شود، کلمپ ضروری است
        rho = torch.clamp(rho, -0.999, 0.999)
        return torch.atanh(rho)
        
    elif mode == "brc":
        rho = advantages / (advantages.abs() + epsilon)
        rho = torch.clamp(rho, -0.999, 0.999)
        return torch.atanh(rho) / (c + 1e-8)
        
    raise ValueError("Invalid mode")


# ─────────────────────────────────────────────────────────────────────────────
# Lipschitz & Smoothness bounds
# ─────────────────────────────────────────────────────────────────────────────

def lipschitz_bound(
    advantages: torch.Tensor,
    c: float = None,  # فقط در حالت eq استفاده می‌شود
    epsilon: float = 0.01,
    mode: Literal["eq", "brc"] = "brc"
) -> float:
    """
    eq: L = |A| + c·(|A|+ε)
    brc:  L = |A| + (|A|+ε)
    """
    adv_abs = float(advantages.abs().mean().item())
    
    if mode == "eq":
        if c is None:
            raise ValueError("Parameter 'c' is required for 'eq' mode Lipschitz bound.")
        return max(adv_abs + c * (adv_abs + epsilon), 1e-8)
        
    elif mode == "brc":
        return max(adv_abs + (adv_abs + epsilon), 1e-8)
        
    raise ValueError("Invalid mode")


def smoothness_bound(
    advantages: torch.Tensor,
    c: float,
    G_hat: float,
    H_hat: float,
    epsilon: float = 0.01,
    mode: Literal["eq", "brc"] = "brc"
) -> float:
    """
    محاسبه ثابت همواری (β). فرمول ترم اول در هر دو حالت یکسان است اما L تفاوت دارد.
    β = (|A|+ε)·c·G² + L·H
    """
    adv_abs = float(advantages.abs().mean().item())
    L = lipschitz_bound(advantages, c=c, epsilon=epsilon, mode=mode)
    
    return max((adv_abs + epsilon) * c * (G_hat ** 2) + L * H_hat, 1e-8)