"""Finite-safe signal gate for the STDO controller.

[full-patch-v2] Adds entropy helpers used by the entropy-aware controller:
  - entropy_exceeds(H, target): True when H > target
  - entropy_overshoot(H, target): clipped positive relative overshoot
Existing functions are unchanged.
"""
import math
from numbers import Real



def _scalar(value, name: str) -> float:
    if hasattr(value, "numel") and value.numel() != 1:
        raise ValueError(f"{name} must be scalar")
    if hasattr(value, "item"):
        value = value.item()
    if not isinstance(value, Real):
        raise TypeError(f"{name} must be a real scalar")
    value = float(value)
    if not math.isfinite(value):
        raise FloatingPointError(f"{name} must be finite")
    return value



def compute_signal(adv_std, target_adv_std: float) -> float:
    adv_std = max(0.0, _scalar(adv_std, "adv_std"))
    target = _scalar(target_adv_std, "target_adv_std")
    if target <= 0.0:
        return 1.0
    return min(1.0, adv_std / target)



def gate_error(e_t, adv_std, target_adv_std: float, active: bool = True):
    error = _scalar(e_t, "e_t")
    if not active:
        return error, 1.0
    signal = compute_signal(adv_std, target_adv_std)
    return signal * error, signal



def is_collapsed(adv_std, threshold: float = 1e-4) -> bool:
    threshold = _scalar(threshold, "threshold")
    if threshold < 0.0:
        raise ValueError("threshold must be non-negative")
    return _scalar(adv_std, "adv_std") < threshold



def entropy_overshoot(entropy, target: float, clip: float = 2.0) -> float:
    """Clipped positive relative overshoot of entropy above target."""
    h = max(0.0, _scalar(entropy, "entropy"))
    target = _scalar(target, "target")
    if target <= 0.0:
        raise ValueError("target must be positive")
    clip = _scalar(clip, "clip")
    if clip < 0.0:
        raise ValueError("clip must be non-negative")
    return min(clip, max(0.0, (h - target) / target))



def entropy_exceeds(entropy, target: float) -> bool:
    h = max(0.0, _scalar(entropy, "entropy"))
    target = _scalar(target, "target")
    if target <= 0.0:
        raise ValueError("target must be positive")
    return h > target
