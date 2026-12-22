"""
STDOConfig v2.1 — Reduced Parameter Space (corrected)
=====================================================

Coupling 1 — Controller time constant:
    tau_ctrl is the single controller parameter.

        gamma_curv = exp(-1 / tau_ctrl)
        eta_c      = 1 - gamma_curv

    Because eta_c = 1 - gamma_curv, the controller state u_c <- gamma*u_c + eta*e
    has unit DC gain and its fixed point is u_c* = e, with
        e = (KL - kappa) / kappa.
    Hence in steady state the curvature is a STATIC function of KL/kappa:

        c* = c_min + (c_max - c_min) * sigmoid((KL - kappa) / kappa)

    (see STDOConfig.steady_state_curvature). tau_ctrl only sets how fast c
    approaches c*, and the initial value u_c_init is forgotten after ~3*tau steps.

Coupling 2 — EMA ratio:
    beta_c_ema = 1 - (1 - beta_kl_ema) * 0.5

Coupling 3 — Curvature range:
    delta_c is the general range parameter:
        c_min = c_mid - delta_c / 2,   c_max = c_mid + delta_c / 2
    c_mid is fixed per surrogate family.  Explicit c_min / c_max (old JSONs)
    take precedence and are now PRESERVED by to_dict().

Coupling 4 — Soft reference gates:
    soft_ref_stability in [0, 1] replaces the independent gates.

Changes in v2.1 (bug fixes)
---------------------------
  1. from_dict / from_json_file report unknown config keys (strict=True raises).
     Previously they were silently dropped, so a typo or an unsupported key
     produced a config that looked correct but did nothing.
  2. to_dict() keeps c_min / c_max (an asymmetric range such as [0.75, 6.0] was
     lost and silently turned into a symmetric one around c_mid on reload) and
     stores u_c_init.
  3. fixed_c_value is applied in __init__ (c_bar, c_scale_factor, tanh_scale),
     not only in from_dict; the old "fixed_c_value in [c_min, c_max]" check that
     rejected e.g. fixed c = 0.5 with c_min = 1.15 is removed (the range is
     irrelevant for a fixed curvature).
  4. use_soft_ref_ema now defaults to False (a JSON that omitted the key used to
     silently enable the soft reference).  Presets use_ema_kl / use_ema_c are
     False, matching the experiments actually run.
  5. Adaptive-GRPO actuator settings (beta_kl_min/max, epsilon_clip_min/max,
     epsilon_asym_ratio, alpha_ctrl, c_ctrl) are real constructor parameters, so
     configs can set them (they used to be hard-coded attributes that JSON could
     not change).  Defaults are unchanged.
  6. tau_ctrl < 0.5 is rejected (it used to be silently clamped to 0.5).
  7. `from __future__ import annotations`: the file also imports on Python 3.9.
"""

from __future__ import annotations

import inspect
import json
import math
from typing import Any, Dict


# ─────────────────────────────────────────────────────────────
# Fixed coupling constants
# ─────────────────────────────────────────────────────────────
_EMA_C_SLOWDOWN = 0.5

# Midpoint curvature values for the two surrogate families.
_C_MID_LOGCOSH = 2.575   # range [1.15, 4.0] as in the paper
_C_MID_TANH = 6.75       # range [1.5, 12.0] as in the paper

# Defaults preserve the practical ranges from the prior implementation.
_DEFAULT_DELTA_C_LOGCOSH = 4.0 - 1.15
_DEFAULT_DELTA_C_TANH = 12.0 - 1.5

# Attributes that appear in to_dict() / old run_meta dumps but are not
# constructor parameters.  from_dict ignores them silently.
_INTERNAL_KEYS = {
    "beta_v", "sigma_target_prev", "beta_sigma", "rho_anchor", "alpha_drift", "mu",
    "seed",   # launcher-level key; the real seed comes from SEED / --seed
}


def _gamma_from_tau(tau: float) -> float:
    """gamma = exp(-1 / tau)."""
    return math.exp(-1.0 / float(tau))


def _eta_from_gamma(gamma: float) -> float:
    """eta = 1 - gamma (unit DC gain)."""
    return 1.0 - float(gamma)


def _beta_c_from_kl(beta_kl: float) -> float:
    """Curvature EMA is intentionally slower than KL EMA."""
    return 1.0 - (1.0 - float(beta_kl)) * _EMA_C_SLOWDOWN


def _sigmoid(x: float) -> float:
    x = float(x)
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def _soft_ref_gates_from_stability(stability: float, kappa: float) -> Dict[str, float]:
    """
    Maps stability in [0, 1] to the legacy soft-reference gates.

    stability = 0.0: stricter activation.
    stability = 0.5: original default regime.
    stability = 1.0: easier activation.
    """
    stability = min(1.0, max(0.0, float(stability)))
    return {
        "kl": float(kappa) * (2.0 + 2.0 * stability),
        "rew": 0.10 + 0.30 * stability,
        "ct": 0.70 + 0.25 * stability,
    }


class STDOConfig:
    """
    STDOConfig v2.1.

    Public core parameters:
      - target_kl / kappa
      - tau_ctrl
      - beta_kl_ema
      - delta_c (or explicit c_min / c_max)
      - u_c_init
      - target_adv_std
      - soft_ref_tau, soft_ref_stability, soft_ref_min_step
    """

    def __init__(
        self,
        # ── Method ────────────────────────────────────────────────
        method: str = "STDO",
        log_cosh_mode: str = "eq",

        # ── Surrogate switches ────────────────────────────────────
        use_log_cosh: bool = False,
        use_tanh_gate: bool = False,
        use_kl_loss: bool = True,
        use_adaptive_c: bool = True,

        # ── KL ────────────────────────────────────────────────────
        beta_kl: float = 0.02,
        target_kl: float = 0.02,
        use_entropy_ctrl: bool = False,
        entropy_target: float = 0.5,
        entropy_error_clip: float = 2.0,

        # ── Curvature ─────────────────────────────────────────────
        delta_c: float | None = None,
        u_c_init: float | None = None,
        stdo_epsilon: float | None = None,

        # Explicit bounds (old JSON configurations); take precedence.
        c_min: float | None = None,
        c_max: float | None = None,

        # ── Controller ────────────────────────────────────────────
        tau_ctrl: float | None = None,
        controller_error_clip: float | None = 10.0,
        controller_state_clip: float | None = 20.0,

        # ── EMA ───────────────────────────────────────────────────
        beta_kl_ema: float = 0.95,
        use_ema_adv: bool = False,
        use_ema_kl: bool = False,
        use_ema_c: bool = False,

        # ── Signal gate ───────────────────────────────────────────
        use_signal_gate: bool = True,
        target_adv_std: float = 0.3,

        # ── Soft reference ────────────────────────────────────────
        use_soft_ref_ema: bool = False,          # FIX: was True
        soft_ref_tau: float = 0.005,
        soft_ref_min_step: int = 50,
        soft_ref_stability: float = 0.5,

        # ── Stability ─────────────────────────────────────────────
        grad_clip_norm: float = 1.0,
        logprob_min: float = -15.0,
        logprob_max: float = 0.0,
        ratio_clamp_max: float = 10.0,

        # ── Reward ────────────────────────────────────────────────
        reward_scale: float = 1.0,
        reward_shift: float = 0.0,

        # ── Training / STDO protocol ────────────────────────────
        num_responses: int = 8,
        max_new_tokens: int = 2048,
        num_iterations: int = 1,
        ratio_level: str = "sequence",
        length_norm_power: float = 1.0,
        delta_anchor: str = "ref",
        kl_anchor: str = "ref",
        reuse_correction: str = "strict",
        controller_kl_mode: str = "paper_sequence",
        controller_cadence: str = "optimizer_step",
        mask_truncated_completions: bool = False,
        delta_cap: float = 0.0,
        ctrl_delta_cap: float = 0.0,
        scale_rewards: str | bool = "group",
        surrogate_family: str = "",
        fixed_c_value: float | None = None,

        # ── Baselines ─────────────────────────────────────────────
        epsilon_low: float = 0.2,
        epsilon_high: float = 0.28,
        tau_pos: float = 1.0,
        tau_neg: float = 1.05,

        # ── Adaptive-GRPO actuators (grpo_adapt_beta / grpo_adapt_clip) ──
        beta_kl_min: float = 0.005,
        beta_kl_max: float = 0.3,
        epsilon_clip_min: float = 0.05,
        epsilon_clip_max: float = 0.30,
        epsilon_asym_ratio: float = 1.4,
        alpha_ctrl: float = 0.95,
        c_ctrl: float = 0.05,

        # ── Logging ───────────────────────────────────────────────
        log_every: int = 10,
        debug_nan: bool = False,
        log_adv_stats: bool = True,
        log_kl_stats: bool = True,
        log_ratio_stats: bool = True,
        log_influence: bool = True,
        log_curvature: bool = True,

        # ── Legacy / safety / diagnostics ─────────────────────────
        # [stdo-patch:base-fields]
        legacy_compat: bool = False,
        legacy_logprob_min: float = -20.0,
        controller_mode: str = "standard",
        ctrl_error_clip: float = 2.0,
        ctrl_deadband: float = 0.35,
        ctrl_slew_up: float = 0.02,
        ctrl_slew_down: float = 0.20,
        ctrl_state_clip: float = 3.0,
        ctrl_u_safe: float = -3.0,
        outlier_tau: float = 0.0,
        outlier_scale: float = 0.25,
        guard_enabled: bool = False,
        guard_delta_max: float = 1.0,
        guard_grad_norm: float = 5.0,
        guard_entropy_mult: float = 3.0,
        guard_baseline_steps: int = 50,
        guard_hold: int = 20,
        guard_patience: int = 5,
        guard_abort_steps: int = 0,
        vllm_is_mode: str = "off",
        vllm_is_cap: float = 2.0,
        vllm_is_mask: float = 0.5,
        description: str = "",
    ) -> None:
        self.method = str(method)
        self.log_cosh_mode = str(log_cosh_mode)

        self.use_log_cosh = bool(use_log_cosh)
        self.use_tanh_gate = bool(use_tanh_gate)
        self.use_kl_loss = bool(use_kl_loss)
        self.use_adaptive_c = bool(use_adaptive_c)

        self.beta_kl = float(beta_kl)
        self.target_kl = float(target_kl)

        # kappa is retained as a convenient legacy alias.
        self.kappa = self.target_kl

        # [entropy-wiring-v1] entropy-aware controller switches
        self.use_entropy_ctrl = bool(use_entropy_ctrl)
        self.entropy_target = float(entropy_target)
        self.entropy_error_clip = float(entropy_error_clip)

        self.epsilon_low = float(epsilon_low)
        self.epsilon_high = float(epsilon_high)
        self.epsilon_ppo = self.epsilon_low
        self.tau_pos = float(tau_pos)
        self.tau_neg = float(tau_neg)

        self.reward_scale = float(reward_scale)
        self.reward_shift = float(reward_shift)

        self.num_responses = int(num_responses)
        self.max_new_tokens = int(max_new_tokens)
        self.num_iterations = int(num_iterations)
        self.ratio_level = str(ratio_level).lower()
        self.length_norm_power = float(length_norm_power)
        self.delta_anchor = str(delta_anchor).lower()
        self.kl_anchor = str(kl_anchor).lower()
        self.reuse_correction = str(reuse_correction).lower()
        self.controller_kl_mode = str(controller_kl_mode).lower()
        self.controller_cadence = str(controller_cadence).lower()
        self.mask_truncated_completions = bool(mask_truncated_completions)
        self.delta_cap = float(delta_cap)
        self.ctrl_delta_cap = float(ctrl_delta_cap)
        self.scale_rewards = scale_rewards
        self.surrogate_family = str(surrogate_family or "").lower()
        self.fixed_c_value = None if fixed_c_value is None else float(fixed_c_value)

        self.grad_clip_norm = float(grad_clip_norm)
        self.logprob_min = float(logprob_min)
        self.logprob_max = float(logprob_max)
        self.ratio_clamp_max = float(ratio_clamp_max)

        self.use_signal_gate = bool(use_signal_gate)
        self.target_adv_std = float(target_adv_std)

        self.use_ema_adv = bool(use_ema_adv)
        self.use_ema_kl = bool(use_ema_kl)
        self.use_ema_c = bool(use_ema_c)

        self.beta_kl_ema = float(beta_kl_ema)
        self.beta_c_ema = _beta_c_from_kl(self.beta_kl_ema)
        self.beta_v = 0.99

        # ── Curvature bounds ──────────────────────────────────────
        if self.use_log_cosh:
            c_mid = _C_MID_LOGCOSH
            default_delta_c = _DEFAULT_DELTA_C_LOGCOSH
        else:
            c_mid = _C_MID_TANH
            default_delta_c = _DEFAULT_DELTA_C_TANH

        if delta_c is not None:
            self.delta_c = float(delta_c)

            if c_min is not None and c_max is not None:
                # Explicit bounds take precedence (and may be asymmetric about c_mid).
                self.c_min = float(c_min)
                self.c_max = float(c_max)
                self.delta_c = self.c_max - self.c_min
            elif c_min is not None:
                self.c_min = float(c_min)
                self.c_max = self.c_min + self.delta_c
            elif c_max is not None:
                self.c_max = float(c_max)
                self.c_min = self.c_max - self.delta_c
            else:
                self.c_min = c_mid - self.delta_c / 2.0
                self.c_max = c_mid + self.delta_c / 2.0

        elif c_min is not None or c_max is not None:
            if c_min is None or c_max is None:
                raise ValueError(
                    "For legacy curvature bounds, c_min and c_max must be provided together."
                )
            self.c_min = float(c_min)
            self.c_max = float(c_max)
            self.delta_c = self.c_max - self.c_min

        else:
            self.delta_c = float(default_delta_c)
            self.c_min = c_mid - self.delta_c / 2.0
            self.c_max = c_mid + self.delta_c / 2.0

        # Initial controller state (runtime u_c is mutated; u_c_init is persisted).
        self.u_c = -1.0 if u_c_init is None else float(u_c_init)
        self.u_c_init = float(self.u_c)

        initial_c = self.c_min + (self.c_max - self.c_min) * _sigmoid(self.u_c)
        if self.fixed_c_value is not None:
            initial_c = self.fixed_c_value      # FIX: applied here, not only in from_dict

        self.c_scale_factor = float(initial_c)
        self.tanh_scale = float(initial_c)
        self.c_bar = float(initial_c)

        self.stdo_epsilon = (
            (0.01 if self.use_log_cosh else 0.0)
            if stdo_epsilon is None
            else float(stdo_epsilon)
        )

        # ── Controller coupling ───────────────────────────────────
        self.tau_ctrl = 6.154 if tau_ctrl is None else float(tau_ctrl)
        self.gamma_curv = _gamma_from_tau(self.tau_ctrl) if self.tau_ctrl > 0 else float("nan")
        self.eta_c = _eta_from_gamma(self.gamma_curv)
        self.controller_error_clip = (
            None if controller_error_clip is None else float(controller_error_clip)
        )
        self.controller_state_clip = (
            None if controller_state_clip is None else float(controller_state_clip)
        )

        # ── Soft-reference coupling ───────────────────────────────
        self.use_soft_ref_ema = bool(use_soft_ref_ema)
        self.soft_ref_tau = float(soft_ref_tau)
        self.soft_ref_min_step = int(soft_ref_min_step)
        self.soft_ref_stability = float(soft_ref_stability)

        soft_ref_gates = _soft_ref_gates_from_stability(self.soft_ref_stability, self.kappa)
        self.soft_ref_kl_gate = soft_ref_gates["kl"]
        self.soft_ref_rew_gate = soft_ref_gates["rew"]
        self.soft_ref_ct_gate = soft_ref_gates["ct"]

        # Runtime soft-reference state.
        self.soft_ref_active = False
        self.soft_ref_steps = 0

        # ── Existing controller/runtime settings ──────────────────
        self.sigma_target_prev = math.sqrt(2.0 * self.kappa)
        self.beta_sigma = 0.02
        self.rho_anchor = 0.01
        self.alpha_drift = 0.01

        self.v_hat = 0.0
        self.v_hat_step = 0
        self.kl_ema = 0.0
        self.step_idx = 0

        # ── Adaptive GRPO actuators and runtime state ─────────────
        self.mu = 1

        self.beta_kl_min = float(beta_kl_min)
        self.beta_kl_max = float(beta_kl_max)
        self.u_state_kl = 0.0

        self.epsilon_clip_min = float(epsilon_clip_min)
        self.epsilon_clip_max = float(epsilon_clip_max)
        self.epsilon_asym_ratio = float(epsilon_asym_ratio)
        self.u_state_clip = 0.0
        self.prev_adv_std = 0.3

        self.alpha_ctrl = float(alpha_ctrl)
        self.c_ctrl = float(c_ctrl)

        # ── Logging ───────────────────────────────────────────────
        self.log_every = int(log_every)
        self.debug_nan = bool(debug_nan)
        self.log_adv_stats = bool(log_adv_stats)
        self.log_kl_stats = bool(log_kl_stats)
        self.log_ratio_stats = bool(log_ratio_stats)
        self.log_influence = bool(log_influence)
        self.log_curvature = bool(log_curvature)
        self.description = str(description)

        # [stdo-patch:base-attrs]
        self.legacy_compat = bool(legacy_compat)
        self.legacy_logprob_min = float(legacy_logprob_min)
        self.controller_mode = str(controller_mode).lower()
        self.ctrl_error_clip = float(ctrl_error_clip)
        self.ctrl_deadband = float(ctrl_deadband)
        self.ctrl_slew_up = float(ctrl_slew_up)
        self.ctrl_slew_down = float(ctrl_slew_down)
        self.ctrl_state_clip = float(ctrl_state_clip)
        self.ctrl_u_safe = float(ctrl_u_safe)
        self.outlier_tau = float(outlier_tau)
        self.outlier_scale = float(outlier_scale)
        self.guard_enabled = bool(guard_enabled)
        self.guard_delta_max = float(guard_delta_max)
        self.guard_grad_norm = float(guard_grad_norm)
        self.guard_entropy_mult = float(guard_entropy_mult)
        self.guard_baseline_steps = int(guard_baseline_steps)
        self.guard_hold = int(guard_hold)
        self.guard_patience = int(guard_patience)
        self.guard_abort_steps = int(guard_abort_steps)
        self.vllm_is_mode = str(vllm_is_mode).lower()
        self.vllm_is_cap = float(vllm_is_cap)
        self.vllm_is_mask = float(vllm_is_mask)
        self.ctrl_anomaly = False   # runtime state, not serialised

        self._validate()

    # ─────────────────────────────────────────────────────────────
    # Validation
    # ─────────────────────────────────────────────────────────────
    def _validate(self) -> None:
        # [stdo-patch:base-validate]
        if self.controller_mode not in {"standard", "legacy", "safe"}:
            raise ValueError("controller_mode must be standard|legacy|safe.")
        if self.vllm_is_mode not in {"off", "truncate", "mask", "truncate_mask"}:
            raise ValueError("vllm_is_mode must be off|truncate|mask|truncate_mask.")
        if self.outlier_tau < 0.0 or self.outlier_scale <= 0.0:
            raise ValueError("outlier_tau must be >= 0 and outlier_scale > 0.")
        if self.log_cosh_mode not in {"eq", "brc"}:
            raise ValueError("log_cosh_mode must be either 'eq' or 'brc'.")

        if self.target_kl <= 0.0:
            raise ValueError("target_kl must be positive.")

        if self.tau_ctrl < 0.5:
            raise ValueError("tau_ctrl must be >= 0.5 (gamma = exp(-1/tau)).")

        if self.controller_error_clip is not None and self.controller_error_clip <= 0.0:
            raise ValueError("controller_error_clip must be positive or None.")
        if self.controller_state_clip is not None and self.controller_state_clip <= 0.0:
            raise ValueError("controller_state_clip must be positive or None.")

        if not 0.0 <= self.beta_kl_ema < 1.0:
            raise ValueError("beta_kl_ema must be in [0, 1).")

        if not 0.0 <= self.soft_ref_stability <= 1.0:
            raise ValueError("soft_ref_stability must be in [0, 1].")
        if self.soft_ref_tau <= 0.0:
            raise ValueError("soft_ref_tau must be positive.")
        if self.soft_ref_min_step < 0:
            raise ValueError("soft_ref_min_step must be non-negative.")

        if self.c_min <= 0.0:
            raise ValueError("c_min must be positive.")
        if self.c_max <= self.c_min:
            raise ValueError("c_max must be greater than c_min.")
        if self.delta_c <= 0.0:
            raise ValueError("delta_c must be positive.")

        if self.epsilon_low < 0.0:
            raise ValueError("epsilon_low must be non-negative.")
        if self.epsilon_high < self.epsilon_low:
            raise ValueError("epsilon_high must be greater than or equal to epsilon_low.")

        if self.beta_kl_min < 0.0 or self.beta_kl_max < self.beta_kl_min:
            raise ValueError("need 0 <= beta_kl_min <= beta_kl_max.")
        if self.epsilon_clip_min < 0.0 or self.epsilon_clip_max < self.epsilon_clip_min:
            raise ValueError("need 0 <= epsilon_clip_min <= epsilon_clip_max.")
        if self.epsilon_asym_ratio <= 0.0:
            raise ValueError("epsilon_asym_ratio must be positive.")
        if not 0.0 <= self.alpha_ctrl < 1.0:
            raise ValueError("alpha_ctrl must be in [0, 1).")
        if self.c_ctrl < 0.0:
            raise ValueError("c_ctrl must be non-negative.")

        if self.grad_clip_norm <= 0.0:
            raise ValueError("grad_clip_norm must be positive.")
        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive.")
        if self.num_responses <= 0:
            raise ValueError("num_responses must be positive.")
        if self.num_iterations <= 0:
            raise ValueError("num_iterations must be positive.")
        if self.ratio_level not in {"sequence", "token"}:
            raise ValueError("ratio_level must be 'sequence' or 'token'.")
        if self.length_norm_power < 0.0:
            raise ValueError("length_norm_power must be non-negative.")
        if self.delta_anchor not in {"ref", "old"}:
            raise ValueError("delta_anchor must be 'ref' or 'old'.")
        if self.kl_anchor not in {"ref", "old"}:
            raise ValueError("kl_anchor must be 'ref' or 'old'.")
        if self.reuse_correction not in {"strict", "old_anchor"}:
            raise ValueError("reuse_correction must be 'strict' or 'old_anchor'.")
        if self.controller_kl_mode not in {"paper_sequence", "token_forward"}:
            raise ValueError("controller_kl_mode must be 'paper_sequence' or 'token_forward'.")
        if self.controller_cadence not in {"optimizer_step", "rollout"}:
            raise ValueError("controller_cadence must be 'optimizer_step' or 'rollout'.")
        if self.reuse_correction == "strict":
            if self.num_iterations != 1 or self.delta_anchor != "ref" or self.kl_anchor != "ref":
                raise ValueError(
                    "strict protocol requires num_iterations=1 and delta_anchor=kl_anchor='ref'."
                )
        else:
            if self.num_iterations < 2 or self.delta_anchor != "old" or self.kl_anchor != "ref":
                raise ValueError(
                    "old_anchor protocol requires num_iterations>=2, "
                    "delta_anchor='old', kl_anchor='ref'."
                )
        # FIX: the old check "fixed_c_value in [c_min, c_max]" is removed; the range
        # is irrelevant for a fixed curvature.  Only positivity is required.
        if self.fixed_c_value is not None and self.fixed_c_value <= 0.0:
            raise ValueError("fixed_c_value must be positive.")

    # ─────────────────────────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────────────────────────
    def steady_state_curvature(self, kl: float) -> float:
        """
        Curvature at the controller's fixed point for a constant KL.

        With eta = 1 - gamma the controller state converges to u* = (KL - kappa)/kappa,
        so c* = c_min + (c_max - c_min) * sigmoid(u*).  Verified against logged runs
        (|c_pred - c_obs| <= ~0.1 on logged runs).  Only meaningful for the legacy/hold controller.
        """
        u = (float(kl) - self.target_kl) / self.target_kl
        return self.c_min + (self.c_max - self.c_min) * _sigmoid(u)

    def apply_reward_transform(self, rewards):
        return self.reward_scale * rewards + self.reward_shift

    def print_config(self) -> None:
        """Print a compact summary of STDOConfig settings."""
        print("=" * 65)
        print(f"{'STDOConfig v2.1 Summary':^65}")
        print("=" * 65)

        print("[General & Method]")
        print(f"  Method           : {self.method} ({self.description})")

        if self.surrogate_family:
            surrogate_type = f"Alt family: {self.surrogate_family}"
        elif self.use_log_cosh:
            surrogate_type = f"Log-Cosh/{self.log_cosh_mode} (epsilon={self.stdo_epsilon})"
        elif self.use_tanh_gate:
            surrogate_type = "Tanh-Gate"
        else:
            surrogate_type = "None"

        print(f"  Surrogate        : {surrogate_type}")
        print(f"  Ratio level      : {self.ratio_level} (length_norm_power={self.length_norm_power})")
        print(
            f"  KL Penalty       : {'Enabled' if self.use_kl_loss else 'Disabled'} "
            f"(beta={self.beta_kl}, kappa={self.target_kl})"
        )
        print(f"  Reward transform : scale={self.reward_scale}, shift={self.reward_shift}")
        print("-" * 65)

        print("[Curvature Controller]")
        if self.fixed_c_value is not None:
            print(f"  Status           : Fixed (c={self.fixed_c_value})")
        else:
            print(f"  Status           : {'Adaptive' if self.use_adaptive_c else 'Frozen at initial c'}")
        print(
            f"  c_t Range        : [{self.c_min:.3f}, {self.c_max:.3f}] "
            f"(delta_c={self.delta_c:.3f})"
        )
        print(f"  Initial          : u_c_init={self.u_c_init:.3f} -> c0={self.c_bar:.3f}")
        print(
            f"  tau_ctrl         : {self.tau_ctrl:.3f} -> gamma={self.gamma_curv:.5f}, "
            f"eta={self.eta_c:.5f}"
        )
        print(
            f"  Fixed point      : c*(KL=0.1*kappa)={self.steady_state_curvature(0.1 * self.target_kl):.3f}, "
            f"c*(KL=kappa)={self.steady_state_curvature(self.target_kl):.3f}"
        )
        print(
            f"  Signal Gate      : {'Enabled' if self.use_signal_gate else 'Disabled'} "
            f"(target_adv_std={self.target_adv_std})"
        )
        print("-" * 65)

        print("[Moving Averages]")
        print(
            f"  KL EMA           : {'Enabled' if self.use_ema_kl else 'Disabled'} "
            f"(beta_kl={self.beta_kl_ema:.4f})"
        )
        print(
            f"  Curvature EMA    : {'Enabled' if self.use_ema_c else 'Disabled'} "
            f"(beta_c={self.beta_c_ema:.4f})"
        )
        print(f"  Advantage EMA    : {'Enabled' if self.use_ema_adv else 'Disabled'}")
        print("-" * 65)

        print("[Soft Reference]")
        print(f"  Status           : {'Enabled' if self.use_soft_ref_ema else 'Disabled'}")
        print(f"  EMA speed        : {self.soft_ref_tau}")
        print(f"  Warmup steps     : {self.soft_ref_min_step}")
        print(f"  Stability        : {self.soft_ref_stability}")
        print(
            f"  Derived gates    : KL={self.soft_ref_kl_gate:.5f}, "
            f"reward={self.soft_ref_rew_gate:.3f}, curvature={self.soft_ref_ct_gate:.3f}"
        )
        print("=" * 65)

    def __repr__(self) -> str:
        return (
            "STDOConfig("
            f"method={self.method}, "
            f"tanh={self.use_tanh_gate}, "
            f"cosh={self.use_log_cosh}, "
            f"family={self.surrogate_family or '-'}, "
            f"tau={self.tau_ctrl:.2f}, "
            f"gamma={self.gamma_curv:.4f}, "
            f"eta={self.eta_c:.4f}, "
            f"beta_kl={self.beta_kl_ema:.3f}, "
            f"beta_c={self.beta_c_ema:.4f}, "
            f"delta_c={self.delta_c:.2f}, "
            f"range=[{self.c_min:.3f}, {self.c_max:.3f}], "
            f"u_c_init={self.u_c_init:.3f}, "
            f"reward_scale={self.reward_scale:.3f}, "
            f"stability={self.soft_ref_stability:.2f}, "
            f"description='{self.description}'"
            ")"
        )

    # ─────────────────────────────────────────────────────────────
    # Serialisation
    # ─────────────────────────────────────────────────────────────
    def to_dict(self) -> Dict[str, Any]:
        """
        Serialisable, user-settable parameters; runtime state and values derived
        from other parameters are removed.  c_min / c_max are KEPT (an asymmetric
        range cannot be reconstructed from delta_c), and u_c_init is stored.
        """
        excluded = {
            # Runtime state.
            "v_hat", "ctrl_anomaly", "v_hat_step", "kl_ema", "step_idx",
            "soft_ref_active", "soft_ref_steps",
            "u_state_kl", "u_state_clip", "prev_adv_std",
            "tanh_scale", "c_scale_factor", "c_bar", "u_c",
            # Derived values.
            "gamma_curv", "eta_c", "beta_c_ema", "kappa",
            "soft_ref_kl_gate", "soft_ref_rew_gate", "soft_ref_ct_gate", "epsilon_ppo",
        }
        return {
            key: value
            for key, value in self.__dict__.items()
            if not key.startswith("_") and key not in excluded
        }

    def to_json_file(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as file:
            json.dump(self.to_dict(), file, indent=2, ensure_ascii=False)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any], strict: bool = False) -> "STDOConfig":
        """
        Build a v2 config from current or legacy v1 dictionaries.

        Unknown keys (not constructor parameters, not known derived/runtime
        attributes, not starting with '_') are reported; with strict=True they raise.
        """
        source = dict(config_dict)

        if "_name" in source and "description" not in source:
            source["description"] = source["_name"]

        ignored = {
            # Runtime state.
            "v_hat", "ctrl_anomaly", "v_hat_step", "kl_ema", "step_idx",
            "soft_ref_active", "soft_ref_steps",
            "u_state_kl", "u_state_clip", "prev_adv_std",
            # Internal initialisation values.
            "tanh_scale", "c_scale_factor", "c_bar", "u_c",
            # Derived values.
            "gamma_curv", "eta_c", "beta_c_ema", "kappa",
            "soft_ref_kl_gate", "soft_ref_rew_gate", "soft_ref_ct_gate", "epsilon_ppo",
        } | _INTERNAL_KEYS

        valid_init_keys = set(inspect.signature(cls.__init__).parameters.keys()) - {"self"}

        unknown = sorted(
            k for k in source
            if k not in valid_init_keys and k not in ignored and not str(k).startswith("_")
        )
        if unknown:
            msg = "[STDOConfig] unknown config keys ignored: %s" % unknown
            if strict:
                raise ValueError(msg)
            print(msg)

        kwargs = {
            key: value
            for key, value in source.items()
            if key in valid_init_keys and key not in ignored
        }

        # ── v1: gamma_curv -> tau_ctrl ─────────────────────────────
        if "tau_ctrl" not in kwargs and "gamma_curv" in source:
            gamma = float(source["gamma_curv"])
            if 0.0 < gamma < 1.0:
                kwargs["tau_ctrl"] = -1.0 / math.log(gamma)
                print(f"[v1->v2] gamma_curv={gamma} -> tau_ctrl={kwargs['tau_ctrl']:.3f}")

        # ── v1: c_min/c_max -> delta_c ─────────────────────────────
        if "delta_c" not in kwargs and "c_min" in source and "c_max" in source:
            old_c_min = float(source["c_min"])
            old_c_max = float(source["c_max"])
            kwargs["delta_c"] = old_c_max - old_c_min
            kwargs["c_min"] = old_c_min
            kwargs["c_max"] = old_c_max
            print(
                f"[v1->v2] [c_min={old_c_min}, c_max={old_c_max}] "
                f"-> delta_c={kwargs['delta_c']:.3f}"
            )

        # ── v1: soft_ref_kl_gate -> soft_ref_stability ────────────
        if "soft_ref_stability" not in kwargs and "soft_ref_kl_gate" in source:
            old_gate = float(source["soft_ref_kl_gate"])
            kappa = float(source.get("target_kl", 0.02))
            stability = (old_gate / kappa - 2.0) / 2.0 if kappa > 0.0 else 0.5
            kwargs["soft_ref_stability"] = min(1.0, max(0.0, stability))
            print(
                f"[v1->v2] soft_ref_kl_gate={old_gate} -> "
                f"soft_ref_stability={kwargs['soft_ref_stability']:.3f}"
            )

        return cls(**kwargs)    # fixed_c_value is applied inside __init__

    @classmethod
    def from_json_file(cls, path: str, strict: bool = False) -> "STDOConfig":
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)
        return cls.from_dict(data, strict=strict)

    # ─────────────────────────────────────────────────────────────
    # Main methods
    # ─────────────────────────────────────────────────────────────
    @classmethod
    def stdo_tanh(cls, **overrides) -> "STDOConfig":
        """STDO with tanh-gate surrogate (matches the experiments actually run)."""
        defaults = dict(
            method="STDO",
            use_tanh_gate=True,
            use_log_cosh=False,
            use_kl_loss=False,
            beta_kl=0.0,
            use_adaptive_c=True,
            use_signal_gate=True,
            use_ema_kl=False,          # FIX: experiments ran with EMA off
            use_ema_c=False,           # FIX
            use_soft_ref_ema=False,
            num_iterations=1,
            delta_anchor="ref",
            kl_anchor="ref",
            reuse_correction="strict",
            controller_kl_mode="paper_sequence",
            controller_cadence="optimizer_step",
            ratio_level="sequence",
            length_norm_power=1.0,
            reward_scale=1.0,
            description="STDO-tanh",
        )
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def stdo_cosh(cls, **overrides) -> "STDOConfig":
        """STDO with log-cosh surrogate."""
        defaults = dict(
            method="STDO",
            use_log_cosh=True,
            use_tanh_gate=False,
            use_kl_loss=False,
            beta_kl=0.0,
            use_adaptive_c=True,
            use_signal_gate=True,
            use_ema_kl=False,          # FIX
            use_ema_c=False,           # FIX
            use_soft_ref_ema=False,
            num_iterations=1,
            delta_anchor="ref",
            kl_anchor="ref",
            reuse_correction="strict",
            controller_kl_mode="paper_sequence",
            controller_cadence="optimizer_step",
            ratio_level="sequence",
            length_norm_power=1.0,
            reward_scale=1.0,
            description="STDO-cosh",
        )
        defaults.update(overrides)
        return cls(**defaults)

    # ─────────────────────────────────────────────────────────────
    # Surrogate ablations
    # ─────────────────────────────────────────────────────────────
    @classmethod
    def stdo_tanh_no_surrogate(cls) -> "STDOConfig":
        return cls.stdo_tanh(use_tanh_gate=False, use_log_cosh=False,
                             description="STDO-no-surrogate")

    @classmethod
    def stdo_tanh_with_kl_penalty(cls) -> "STDOConfig":
        return cls.stdo_tanh(use_kl_loss=True, beta_kl=0.02,
                             description="STDO-tanh-kl-penalty")

    @classmethod
    def stdo_cosh_with_kl_penalty(cls) -> "STDOConfig":
        return cls.stdo_cosh(use_kl_loss=True, beta_kl=0.005,
                             description="STDO-cosh-kl-penalty")

    # ─────────────────────────────────────────────────────────────
    # Controller ablations
    # ─────────────────────────────────────────────────────────────
    @classmethod
    def stdo_tanh_fixed_c(cls, c: float | None = None) -> "STDOConfig":
        """
        Fixed-curvature ablation.  Pass c to pin the curvature explicitly; with
        c=None the curvature stays at its initial value (use_adaptive_c=False).
        """
        return cls.stdo_tanh(use_adaptive_c=False, use_signal_gate=False,
                             fixed_c_value=c, description="STDO-tanh-fixed-c")

    @classmethod
    def stdo_tanh_no_signal_gate(cls) -> "STDOConfig":
        return cls.stdo_tanh(use_signal_gate=False, description="STDO-tanh-no-signal-gate")

    @classmethod
    def stdo_tanh_no_soft_ref(cls) -> "STDOConfig":
        return cls.stdo_tanh(use_soft_ref_ema=False, description="STDO-tanh-no-soft-ref")

    @classmethod
    def stdo_cosh_fixed_c(cls, c: float | None = None) -> "STDOConfig":
        return cls.stdo_cosh(use_adaptive_c=False, use_signal_gate=False,
                             fixed_c_value=c, description="STDO-cosh-fixed-c")

    @classmethod
    def stdo_cosh_no_signal_gate(cls) -> "STDOConfig":
        return cls.stdo_cosh(use_signal_gate=False, description="STDO-cosh-no-signal-gate")

    # ─────────────────────────────────────────────────────────────
    # EMA ablations
    # ─────────────────────────────────────────────────────────────
    @classmethod
    def stdo_tanh_with_ema_kl(cls) -> "STDOConfig":
        return cls.stdo_tanh(use_ema_kl=True, description="STDO-tanh-ema-kl")

    @classmethod
    def stdo_tanh_with_ema_c(cls) -> "STDOConfig":
        return cls.stdo_tanh(use_ema_c=True, description="STDO-tanh-ema-c")

    @classmethod
    def stdo_tanh_with_ema_both(cls) -> "STDOConfig":
        return cls.stdo_tanh(use_ema_kl=True, use_ema_c=True, description="STDO-tanh-ema-both")

    # Kept for backward compatibility with scripts calling the old names; since the
    # base preset now has EMA off, these are identical to stdo_tanh().
    @classmethod
    def stdo_tanh_no_ema_kl(cls) -> "STDOConfig":
        return cls.stdo_tanh(use_ema_kl=False, description="STDO-tanh-no-ema-kl")

    @classmethod
    def stdo_tanh_no_ema_c(cls) -> "STDOConfig":
        return cls.stdo_tanh(use_ema_c=False, description="STDO-tanh-no-ema-c")

    @classmethod
    def stdo_tanh_no_ema_both(cls) -> "STDOConfig":
        return cls.stdo_tanh(use_ema_kl=False, use_ema_c=False, description="STDO-tanh-no-ema-both")

    # ─────────────────────────────────────────────────────────────
    # Tau sensitivity
    # ─────────────────────────────────────────────────────────────
    @classmethod
    def stdo_tanh_tau_sweep(cls, tau: float) -> "STDOConfig":
        return cls.stdo_tanh(tau_ctrl=tau, description=f"STDO-tanh-tau{tau:.1f}")

    @classmethod
    def stdo_cosh_tau_sweep(cls, tau: float) -> "STDOConfig":
        return cls.stdo_cosh(tau_ctrl=tau, description=f"STDO-cosh-tau{tau:.1f}")

    # ─────────────────────────────────────────────────────────────
    # Baselines
    # ─────────────────────────────────────────────────────────────
    @classmethod
    def grpo(cls, scale: float = 1.0, **overrides) -> "STDOConfig":
        defaults = dict(
            method="GRPO",
            reward_scale=scale,
            use_kl_loss=True,
            beta_kl=0.02,
            use_tanh_gate=False,
            use_log_cosh=False,
            use_adaptive_c=False,
            use_signal_gate=False,
            use_soft_ref_ema=False,
            use_ema_adv=False,
            use_ema_kl=False,
            use_ema_c=False,
            description=f"GRPO_scale{scale}",
        )
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def sapo(cls, scale: float = 1.0, **overrides) -> "STDOConfig":
        defaults = dict(
            method="SAPO",
            tau_pos=1.0,
            tau_neg=1.05,
            reward_scale=scale,
            use_kl_loss=True,
            beta_kl=0.02,
            use_tanh_gate=False,
            use_log_cosh=False,
            use_adaptive_c=False,
            use_signal_gate=False,
            use_soft_ref_ema=False,
            use_ema_adv=False,
            use_ema_kl=False,
            use_ema_c=False,
            description=f"SAPO_scale{scale}",
        )
        defaults.update(overrides)
        return cls(**defaults)