"""Numerically safe adaptive-curvature controller for STDO.

[full-patch-v2] Adds optional entropy-aware control:
  - config.use_entropy_ctrl (default False) or env STDO_ENTROPY_CTRL=1
  - config.entropy_target   (default 0.5)   or env STDO_ENTROPY_TARGET
  - the controller error becomes max(KL error, entropy overshoot error),
    so an entropy spike can raise c even while the sequence-mean KL is still
    below kappa. Default behaviour (entropy off) is unchanged.
"""
import math
import os



def _finite(x, name: str) -> float:
    x = float(x)
    if not math.isfinite(x):
        raise FloatingPointError(f"{name} must be finite, got {x!r}")
    return x



def _sigmoid(x: float) -> float:
    x = _finite(x, "controller state")
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)



def _map_curvature(u_c: float, config) -> float:
    c_min = _finite(config.c_min, "c_min")
    c_max = _finite(config.c_max, "c_max")
    if not 0.0 < c_min < c_max:
        raise ValueError("expected 0 < c_min < c_max")
    return c_min + (c_max - c_min) * _sigmoid(u_c)



def _clip(x, lo, hi):
    return max(lo, min(hi, x))



def _entropy_cfg(config):
    """Return (enabled, target, clip). Env overrides config."""
    enabled = bool(getattr(config, "use_entropy_ctrl", False))
    if str(os.environ.get("STDO_ENTROPY_CTRL", "")).strip().lower() in {"1", "true", "yes"}:
        enabled = True
    target = float(getattr(config, "entropy_target", 0.5))
    env_t = os.environ.get("STDO_ENTROPY_TARGET")
    if env_t:
        target = float(env_t)
    clip = float(getattr(config, "entropy_error_clip", 2.0))
    if target <= 0.0:
        raise ValueError("entropy_target must be positive")
    return enabled, target, clip

def _entropy_error(entropy, config):
    """Two-sided entropy error: alarms on both overshoot and collapse."""
    if entropy is None:
        return 0.0

    enabled, target, clip = _entropy_cfg(config)
    if not enabled:
        return 0.0

    h = max(0.0, _finite(entropy, "entropy"))

    lo_frac = float(getattr(config, "entropy_lo_frac", 0.25))
    hi_frac = float(getattr(config, "entropy_hi_frac", 2.0))

    if not 0.0 < lo_frac < 1.0 or hi_frac <= 1.0:
        raise ValueError("need 0 < entropy_lo_frac < 1 and entropy_hi_frac > 1")

    lo = target * lo_frac
    hi = target * hi_frac

    if h > hi:
        err = (h - hi) / target
    elif h < lo:
        err = (lo - h) / target
    else:
        err = 0.0

    return _clip(err, 0.0, clip)

def update_curvature(kl_t, u_c, config, signal: float = 1.0, entropy=None):
    """Modes (config.controller_mode): standard | legacy | safe.

    legacy_compat=True with mode 'standard' is mapped to 'legacy'.
    With use_entropy_ctrl enabled, the driving error is
    max(KL error, entropy overshoot error).
    """
    kl_t = max(0.0, _finite(kl_t, "kl_t"))
    u_c = _finite(u_c, "u_c")
    signal = _clip(_finite(signal, "signal"), 0.0, 1.0)
    kappa = _finite(config.kappa, "kappa")
    gamma = _finite(config.gamma_curv, "gamma_curv")
    eta = _finite(config.eta_c, "eta_c")
    if kappa <= 0.0:
        raise ValueError("kappa must be positive")
    if not 0.0 <= gamma < 1.0 or eta < 0.0:
        raise ValueError("invalid controller decay/gain")

    mode = str(getattr(config, "controller_mode", "standard")).lower()
    if bool(getattr(config, "legacy_compat", False)) and mode == "standard":
        mode = "legacy"

    if mode == "legacy":
        err = (kl_t - kappa) / max(kappa, 1e-8)
        _ee = _entropy_error(entropy, config)  # [entropy-hotfix-v1]
        if _ee > 0.0:
            err = max(err, _ee)
        u_new = gamma * u_c + eta * signal * err
        return _map_curvature(u_new, config), u_new

    if mode == "safe":
        # Controller v2: KL + two-sided entropy feedback with hysteresis.
        err = math.log(max(kl_t, 1e-12) / kappa)
        e_clip = float(getattr(config, "ctrl_error_clip", 2.0))
        err = _clip(err, -e_clip, e_clip)

        _ee = _entropy_error(entropy, config)
        if _ee > 0.0:
            err = max(err, _ee)

        db = float(getattr(config, "ctrl_deadband", 0.35))
        err = math.copysign(max(0.0, abs(err) - db), err)

        patience = int(getattr(config, "ctrl_patience", 3))
        recover = int(getattr(config, "ctrl_recover_patience", 10))
        if patience < 1 or recover < 1:
            raise ValueError("ctrl_patience and ctrl_recover_patience must be >= 1")

        config.ctrl_alarm_n = int(getattr(config, "ctrl_alarm_n", 0))
        config.ctrl_healthy_n = int(getattr(config, "ctrl_healthy_n", 0))

        alarm = err > 0.0
        if alarm:
            config.ctrl_alarm_n += 1
            config.ctrl_healthy_n = 0
        else:
            config.ctrl_healthy_n += 1
            config.ctrl_alarm_n = 0

        if config.ctrl_alarm_n < patience:
            err = 0.0
        if config.ctrl_healthy_n < recover:
            err = max(err, 0.0)

        du = gamma * u_c + eta * signal * err - u_c
        du = _clip(
            du,
            -float(getattr(config, "ctrl_slew_down", 0.20)),
            float(getattr(config, "ctrl_slew_up", 0.02)),
        )

        sc = float(getattr(config, "ctrl_state_clip", 3.0))
        u_new = _clip(u_c + du, -sc, sc)

        return _map_curvature(u_new, config), u_new
        
    error = (kl_t - kappa) / max(kappa, 1e-8)
    error_clip = getattr(config, "controller_error_clip", 10.0)
    if error_clip is not None:
        error = _clip(error, -float(error_clip), float(error_clip))
    _ee = _entropy_error(entropy, config)  # [entropy-hotfix-v1]
    if _ee > 0.0:
        error = max(error, _ee)
    u_candidate = gamma * u_c + eta * error
    u_new = u_c + signal * (u_candidate - u_c)
    state_clip = getattr(config, "controller_state_clip", 20.0)
    if state_clip is not None:
        u_new = _clip(u_new, -float(state_clip), float(state_clip))
    return _map_curvature(u_new, config), u_new



def update_c_ema(c_t, c_bar, beta: float, active: bool = True) -> float:
    c_t = _finite(c_t, "c_t")
    c_bar = _finite(c_bar, "c_bar")
    beta = _finite(beta, "beta")
    if not 0.0 <= beta < 1.0:
        raise ValueError("beta must be in [0, 1)")
    return beta * c_bar + (1.0 - beta) * c_t if active else c_t



class CurvatureController:
    def __init__(self, config) -> None:
        self.config = config
        if getattr(config, "u_c", None) is None:
            config.u_c = -1.0
        if getattr(config, "c_bar", None) is None:
            config.c_bar = _map_curvature(config.u_c, config)
        self._initial_u_c = float(config.u_c)
        self._initial_c_bar = float(config.c_bar)

    def step(self, kl_t: float, signal: float = 1.0, entropy=None) -> float:
        c_t, self.config.u_c = update_curvature(
            kl_t, self.config.u_c, self.config, signal, entropy=entropy
        )
        self.config.c_bar = update_c_ema(
            c_t, self.config.c_bar, float(self.config.beta_c_ema),
            active=getattr(self.config, "use_ema_c", True),
        )
        return self.config.c_bar

    def reset(self) -> None:
        self.config.u_c = self._initial_u_c
        self.config.c_bar = self._initial_c_bar



# ======================================================================
# [ctrl-variants-v1] Optional controller variants. Defaults leave the
# original update_curvature byte-for-byte in charge.
#   STDO_CTRL_GATE      auto | hold | decay      (auto = original behaviour)
#   STDO_CTRL_ONE_SIDED 0 | 1                    (1 = c=c_min unless KL>kappa)
# [full-patch-v2] entropy is forwarded to the base update in every branch.
# ======================================================================
import os as _cv_os
import sys as _cv_sys


_cv_base_update_curvature = update_curvature
_cv_banner_done = False



def _cv_env():
    gate = _cv_os.environ.get("STDO_CTRL_GATE", "hold").strip().lower()  # [hold-default-v1]
    one = _cv_os.environ.get("STDO_CTRL_ONE_SIDED", "0").strip()
    if gate not in {"auto", "hold", "decay"}:
        raise ValueError("STDO_CTRL_GATE must be auto, hold or decay")
    if one not in {"0", "1"}:
        raise ValueError("STDO_CTRL_ONE_SIDED must be 0 or 1")
    return gate, one == "1"



def _cv_sigmoid(x):
    x = float(x)
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)



def _cv_detect_base_gate(config):
    """Probe: does the original controller freeze (hold) or decay at signal=0?"""
    try:
        _, u_probe = _cv_base_update_curvature(float(config.kappa), 1.0, config, 0.0)
        return "hold" if abs(u_probe - 1.0) < 1e-9 else "decay"
    except Exception:  # pragma: no cover - diagnostic only
        return "unknown"



def _cv_banner(config, gate, one_sided):
    global _cv_banner_done
    if _cv_banner_done:
        return
    _cv_banner_done = True
    rank = _cv_os.environ.get("RANK", "0")
    if rank == "0":
        print(
            f"[CTRL variants] STDO_CTRL_GATE={gate} STDO_CTRL_ONE_SIDED={int(one_sided)} "
            f"base_gate_at_signal0={_cv_detect_base_gate(config)} entropy_ctrl(enabled,target,clip)={_entropy_cfg(config)}",  # [entropy-banner-v1]
            file=_cv_sys.stderr, flush=True,
        )



def update_curvature(kl_t, u_c, config, signal: float = 1.0, entropy=None):
    gate, one_sided = _cv_env()
    _cv_banner(config, gate, one_sided)
    if str(getattr(config, "controller_mode", "standard")).lower() == "safe":
        return _cv_base_update_curvature(
            kl_t, u_c, config, signal, entropy=entropy
        )
    if gate == "auto" and not one_sided:
        return _cv_base_update_curvature(kl_t, u_c, config, signal, entropy=entropy)

    s = min(1.0, max(0.0, float(signal)))
    u_old = float(u_c)
    # Candidate with a fully open gate: reuses the original error clipping.
    _, u_open = _cv_base_update_curvature(kl_t, u_old, config, 1.0, entropy=entropy)
    gamma = float(config.gamma_curv)
    if gate == "hold":
        u_new = u_old + s * (u_open - u_old)
    elif gate == "decay":
        decayed = gamma * u_old
        u_new = decayed + s * (u_open - decayed)
    else:  # auto gate but one-sided requested: keep original gate semantics
        _, u_gated = _cv_base_update_curvature(kl_t, u_old, config, s, entropy=entropy)
        u_new = u_gated
    if one_sided:
        u_new = max(0.0, u_new)
        frac = math.tanh(0.5 * u_new)
    else:
        frac = _cv_sigmoid(u_new)
    c_min = float(config.c_min)
    c_max = float(config.c_max)
    return c_min + (c_max - c_min) * frac, u_new
