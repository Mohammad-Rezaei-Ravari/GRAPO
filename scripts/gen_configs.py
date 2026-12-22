#!/usr/bin/env python3
"""
GRAPO / STDO — comprehensive generator: method configs + experiment matrix + coverage.

  python scripts/gen_configs.py                         # configs + experiment_matrix.json
  python scripts/gen_configs.py --coverage              # coverage computed from the run matrix
  python scripts/gen_configs.py --semantic-check        # also verify the config -> TRL mapping (needs a GPU node)
  python scripts/gen_configs.py --launch P1             # sbatch lines (scripts/run_main.sh) for priority <= P1
  python scripts/gen_configs.py --launch P2 --models qwen_math_1p5b
  python scripts/gen_configs.py --include-extensions --full-fixed-grid --include-blocked
"""
import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


from stdo.configs.base import STDOConfig  # noqa: E402


MAIN_MODEL = "qwen_math_1p5b"
MAIN_DATASET = "math_l5"

MBPP_MARKER = ROOT / "ablation_configs" / "MBPP_REWARD_VERIFIED.json"


def _mbpp_verified():
    """True only if check_code_reward.py passed for THIS version of code_verify.py."""
    src = ROOT / "stdo" / "rewards" / "code_verify.py"
    try:
        data = json.loads(MBPP_MARKER.read_text(encoding="utf-8"))
        digest = hashlib.sha256(src.read_bytes()).hexdigest()
        return data.get("code_verify_sha256") == digest and float(data.get("pass_rate", 0)) >= 0.95
    except Exception:  # noqa: BLE001
        return False


DEFAULTS = {
    "seed": 42, "reward_scale": 1.0, "reward_shift": 0.0,
    "num_responses": 8, "max_new_tokens": 2048, "grad_clip_norm": 1.0,
    "logprob_min": -15.0, "logprob_max": 0.0, "ratio_clamp_max": 10.0, "log_every": 10,
}


FAM = {
    "sat": dict(use_tanh_gate=True, use_log_cosh=False, c_min=1.5, c_max=12.0),
    "brc": dict(use_tanh_gate=False, use_log_cosh=True, log_cosh_mode="brc",
                stdo_epsilon=0.01, c_min=1.15, c_max=4.0),
    "eq": dict(use_tanh_gate=False, use_log_cosh=True, log_cosh_mode="eq",
               stdo_epsilon=0.01, c_min=1.15, c_max=4.0),
}


# fixed-c grid: both ends of the range, midpoints, and the paper's Table-4 value for BRC.
# All are reported; selection must use training reward on a separate split, never test.
FIXED_C = {"sat": [1.5, 3.0, 6.0, 9.0, 12.0], "brc": [1.05, 1.15, 2.0, 4.0]}
FIXED_C_FULL_EXTRA = {"brc": [1.5, 3.0], "eq": [1.15, 1.5, 2.0, 3.0, 4.0]}
RANGE_SCALES = (0.5, 2.0)          # both bounds of the main range are multiplied by these factors
TAU_SWEEP = (4.0, 10.0)            # + the main point 6.154
TARGET_STD_SWEEP = (0.5, 1.0)      # + the main point 0.3
KAPPA_SWEEP = (0.005, 0.08)        # + the main point 0.02


# multiple training seeds: explicit, and only for the main claims
MULTI_SEED_CONFIGS = {"grapo_sat", "grapo_brc", "grapo_eq", "grpo", "sapo", "dapo", "gspo",
                      "grapo_brc_tau10"}
MULTI_SEED_CONFIGS |= {"grapo_softsign", "grapo_arctan"}  # geometry controls: 3 seeds
SEEDS_MULTI = [42, 43, 44]
SEEDS_SINGLE = [42]

# Off-policy protocol (reviewer B / I): with generation_batch_size = 2 x (per-step batch) every rollout
# is used for two updates, so the importance ratio of the 2nd update differs from 1 and clipping acts.
OFFPOLICY_CONFIGS = ["grpo", "dapo", "gspo", "sapo", "grpo_adapt_clip", "grapo_sat"]
OFFPOLICY_GEN_BS = 32

# Cost protocol (E1/E2): short runs with the extra diagnostics OFF; grpo_beta0 has no reference model.
TIMING_CONFIGS = ["grpo_beta0", "grpo", "grapo_sat"]
TIMING_STEPS = 100


# each baseline is independent and sourced; verified=False means not yet checked against the official source
BASELINES = {
    "grpo": dict(method="GRPO", prio="P1", verified=True,
                 hp=dict(use_kl_loss=True, beta_kl=0.02, epsilon_low=0.2, epsilon_high=0.2),
                 src="paper: eps in {.1,.2,.3} x beta in {.005,.01,.02,.05}, best stable = (0.2, 0.02)"),
    "grpo_nokl": dict(method="GRPO", prio="P1", verified=True,
                      hp=dict(use_kl_loss=False, beta_kl=0.0, epsilon_low=0.2, epsilon_high=0.2),
                      src="GRPO without KL; matches old code where the KL term had no gradient"),
    "sapo_nokl": dict(method="SAPO", prio="P1", verified=False,
                      hp=dict(use_kl_loss=False, beta_kl=0.0, tau_pos=1.0, tau_neg=1.05),
                      src="SAPO as in its paper: no KL term"),
    "grpo_beta0": dict(method="GRPO", prio="P2", verified=True,
                       hp=dict(use_kl_loss=True, beta_kl=0.0, epsilon_low=0.2, epsilon_high=0.2),
                       src=("GRPO with beta = 0: TRL then loads NO reference model. Used only for the "
                            "compute / memory comparison (E1, E2); all other methods carry a reference model")),
    "sapo": dict(method="SAPO", prio="P1", verified=False,
                 hp=dict(use_kl_loss=True, beta_kl=0.02, tau_pos=1.0, tau_neg=1.05),
                 src="tau_pos/tau_neg: TRL docs (authors' recommended); beta=0.02 matched to GRPO — VERIFY"),
    "dapo": dict(method="DAPO", prio="P1", verified=True,
                 hp=dict(use_kl_loss=False, beta_kl=0.0, epsilon_low=0.2, epsilon_high=0.28,
        mask_truncated_completions=True),
                 src=("DAPO clip-higher, no KL; TRL loss_type=dapo; NO dynamic sampling / overlong shaping. "
                      "NOTE: with one update per rollout the importance ratio is 1 and the clip is inactive")),
    "gspo": dict(method="GSPO", prio="P1", verified=True,
                 hp=dict(use_kl_loss=False, beta_kl=0.0, epsilon_low=3e-4, epsilon_high=4e-4),
                 src=("TRL GSPO recipe: importance_sampling_level=sequence, loss_type=grpo, eps=3e-4/4e-4, beta=0. "
                      "NOTE: with one update per rollout the importance ratio is 1 and the clip is inactive")),
    "dr_grpo": dict(method="DR_GRPO", prio="P2", verified=False,
                    hp=dict(use_kl_loss=False, beta_kl=0.0, epsilon_low=0.2, epsilon_high=0.2,
                            scale_rewards="none"),
                    src="Dr.GRPO: no std scaling / no length norm, beta=0; TRL loss_type=dr_grpo — VERIFY"),
    "bnpo": dict(method="BNPO", prio="P2", verified=False,
                 hp=dict(use_kl_loss=False, beta_kl=0.0, epsilon_low=0.2, epsilon_high=0.2),
                 src="TRL loss_type=bnpo; hyper-parameters not verified"),
}


# model and dataset matrix (real runs; method configs are separate)
MODELS = {
    "qwen_math_1p5b": dict(hf="Qwen/Qwen2.5-Math-1.5B", role="main (paper)", ngpu=2, lr="1e-5",
                           vllm_util=0.25, vllm_maxlen=4096, time="06:00:00", hours=2.3, configs=None),
    "qwen25_0p5b": dict(hf="Qwen/Qwen2.5-0.5B", role="smaller, same family (Qwen2.5)", ngpu=2, lr="1e-5",
                        vllm_util=0.25, vllm_maxlen=4096, time="06:00:00", hours=None,
                        configs=["grpo", "grapo_sat", "grapo_eq"]),
    "qwen_math_7b": dict(hf="Qwen/Qwen2.5-Math-7B", role="larger, same family (Math)", ngpu=4, lr="1e-6",
                         vllm_util=0.30, vllm_maxlen=4096, time="36:00:00", hours=None,
                         configs=["grpo", "grapo_sat", "grapo_eq"]),
    "qwen25_7b_instruct": dict(hf="Qwen/Qwen2.5-7B-Instruct", role="instruct model", ngpu=4, lr="1e-6",
                               vllm_util=0.30, vllm_maxlen=4096, time="36:00:00", hours=None,
                               configs=["grpo", "grapo_sat", "grapo_eq"]),
    "llama31_8b_instruct": dict(hf="meta-llama/Llama-3.1-8B-Instruct", role="different family (gated)",
                                ngpu=4, lr="1e-6", vllm_util=0.30, vllm_maxlen=4096, time="36:00:00",
                                hours=None, configs=["grpo", "grapo_sat", "grapo_eq"]),
}
DATASETS = {
    "math_l5": dict(type="math", max_samples=2000, max_completion=2048, blocked=False),
    "mbpp": dict(type="mbpp", max_samples=0, max_completion=1024, blocked=not _mbpp_verified(),
                 blocked_reason="run scripts/check_code_reward.py (must pass >= 95%) for the current code_verify.py",
                 models=["qwen25_7b_instruct"], configs=["grpo", "grapo_sat"]),
}


REGISTRY = []
MATRIX = []


# ───────────────────────── builders ─────────────────────────
def grapo(fam, **over):
    cfg = dict(
        method="STDO", use_kl_loss=False, beta_kl=0.0,
        use_adaptive_c=True, use_signal_gate=True,
        use_ema_kl=False, use_ema_c=False, use_soft_ref_ema=False,
        tau_ctrl=6.154, target_kl=0.02, target_adv_std=0.3,
        soft_ref_tau=0.005, soft_ref_min_step=50, soft_ref_stability=0.5,
    )
    cfg.update(FAM[fam])
    cfg.update(over)
    cfg["delta_c"] = cfg["c_max"] - cfg["c_min"]
    return cfg


def fixed(fam, c):
    return grapo(fam, use_adaptive_c=False, use_signal_gate=False, fixed_c_value=float(c),
                 c_min=min(FAM[fam]["c_min"], c), c_max=max(FAM[fam]["c_max"], c))

def baseline_cfg(spec):
    cfg = dict(
        method=spec["method"], use_kl_loss=True, beta_kl=0.02,
        use_tanh_gate=False, use_log_cosh=False, use_adaptive_c=False,
        use_signal_gate=False, use_soft_ref_ema=False, use_ema_adv=False,
        use_ema_kl=False, use_ema_c=False, epsilon_low=0.2, epsilon_high=0.2,
    )
    cfg.update(spec["hp"])
    return cfg


def logit(f):
    return math.log(f / (1.0 - f))


def add(name, cfg, group, kind, fam, priority, source, tags, requires=None,
        provenance="", verified=True):
    if any(r["name"] == name for r in REGISTRY):
        raise ValueError(f"duplicate config name: {name}")
    REGISTRY.append(dict(name=name, cfg=cfg, group=group, kind=kind, fam=fam, priority=priority,
                         source=source, tags=tags, requires=requires or [],
                         provenance=provenance, verified=verified))


def build(include_extensions, full_fixed_grid):
    for fam in FAM:
        add(f"grapo_{fam}", grapo(fam), "main", "main", fam, "P1", "paper", ["paper-main"])
    for fam in FAM:
        add(f"grapo_{fam}_cap", grapo(fam, delta_cap=0.25, ctrl_delta_cap=0.5), "main", "main_cap", fam,
            "P1", "this work: outlier safeguard", ["delta-cap"])

    # ----------------------------------------------------------------
    # Controller-safety tuning protocol.
    #
    # These runs are tuning candidates, not replacements for the original
    # paper configs. All candidates keep the same loss, signal gate, frozen
    # reference, no EMA, and no KL penalty; they vary only controller
    # responsiveness and, for *_safe, the lower curvature bound.
    # ----------------------------------------------------------------
    _TUNE_COMMON = {
        "tau_ctrl": 4.0,
        "target_kl": 0.01,
        "target_adv_std": 0.3,
        "u_c_init": -1.0,
        "use_signal_gate": True,
        "use_ema_kl": False,
        "use_ema_c": False,
        "use_soft_ref_ema": False,
        "use_kl_loss": False,
        "beta_kl": 0.0,
    }

    for fam in FAM:
        add(
            f"grapo_{fam}_ctrlsafe",
            grapo(fam, **_TUNE_COMMON),
            "tuning",
            "controller_tuning",
            fam,
            "P2",
            "post-Wave-A controller safety tuning",
            ["tune-controller"],
            [
                "Select only by training-dynamics criteria on seed 42.",
                "Confirm the chosen candidate on seeds 43 and 44.",
            ],
        )

    _SAFE_FLOOR = {
        "sat": {"c_min": 2.5, "c_max": 12.0},
        "brc": {"c_min": 1.5, "c_max": 4.0},
        "eq": {"c_min": 1.5, "c_max": 4.0},
    }

    for fam, bounds in _SAFE_FLOOR.items():
        add(
            f"grapo_{fam}_safe",
            grapo(fam, **_TUNE_COMMON, **bounds),
            "tuning",
            "controller_and_floor_tuning",
            fam,
            "P2",
            "post-Wave-A controller plus curvature-floor tuning",
            ["tune-controller", "tune-c-floor"],
            [
                "Select only by training-dynamics criteria on seed 42.",
                "Confirm the chosen candidate on seeds 43 and 44.",
            ],
        )

    for name, spec in BASELINES.items():
        req = {"sapo": ["TRL loss_type=sapo"],
               "gspo": ["train_stdo GSPO -> loss_type=grpo + importance_sampling_level=sequence"],
               "dr_grpo": ["TRL loss_type=dr_grpo", "scale_rewards passthrough"],
               "bnpo": ["TRL loss_type=bnpo"]}.get(name, [])
        add(name, baseline_cfg(spec), "baseline", "baseline", None, spec["prio"],
            "paper" if name in ("grpo", "sapo") else "reviewer B", ["B-baselines"], req,
            provenance=spec["src"], verified=spec["verified"])

    # geometry vs penalty
    add("grapo_sat_kl_penalty", grapo("sat", use_kl_loss=True, beta_kl=0.02),
        "geometry", "kl_penalty", "sat", "P2", "paper", ["I-geometry"])
    add("grapo_brc_kl_penalty", grapo("brc", use_kl_loss=True, beta_kl=0.005),
        "geometry", "kl_penalty", "brc", "P2", "paper", ["I-geometry"])
    add("grapo_eq_kl_penalty", grapo("eq", use_kl_loss=True, beta_kl=0.005),
        "geometry", "kl_penalty", "eq", "P3", "reviewer I", ["I-geometry"])
    add("grapo_linear", grapo("sat", use_tanh_gate=False, use_log_cosh=False),
        "geometry", "linear", "sat", "P1", "reviewer I", ["I-geometry"],
        ["stdo_core linear branch (unit-tested)"])
    # geometry controls (reviewer I, A3): SAME controller and c range as SAT, SAME slope at 0
    # and SAME saturation level A/c; only the shape between the two differs.
    for shape in ("softsign", "arctan"):
        add(f"grapo_{shape}", grapo("sat", use_tanh_gate=False, surrogate_family=shape),
            "geometry", "alt_surrogate", "sat", "P2", "reviewer I", ["I-geometry-control"],
            ["stdo.surrogate.alt_surrogates"])
    add("grpo_adapt_beta",
        baseline_cfg(dict(method="GRPO_ADAPT_BETA", hp=dict(
            use_signal_gate=True, tau_ctrl=6.154, target_kl=0.02, target_adv_std=0.3,
            u_c_init=logit((0.02 - 0.005) / (0.3 - 0.005))))),
        "geometry", "adapt", None, "P1", "reviewer I", ["I-geometry"],
        ["AdaptiveActuatorCallback", "VERIFY TRL reads trainer.beta each step"])
    add("grpo_adapt_clip",
        baseline_cfg(dict(method="GRPO_ADAPT_CLIP", hp=dict(
            use_signal_gate=True, tau_ctrl=6.154, target_kl=0.02, target_adv_std=0.3,
            u_c_init=logit((0.30 - 0.20) / (0.30 - 0.05))))),
        "geometry", "adapt", None, "P1", "reviewer I", ["I-geometry"],
        ["AdaptiveActuatorCallback", "VERIFY TRL reads trainer.epsilon_low/high each step"])

    # components
    for fam in FAM:
        add(f"grapo_{fam}_no_signal_gate", grapo(fam, use_signal_gate=False), "component", "no_gate",
            fam, "P2" if fam != "eq" else "P3", "paper" if fam != "eq" else "reviewer I", ["I-component"])
        add(f"grapo_{fam}_token_level", grapo(fam, ratio_level="token"), "component", "token", fam,
            "P1", "reviewer I/B", ["B-token-vs-seq", "I-component"], ["stdo_core ratio_level"])
    for fam in ("sat", "brc"):
        add(f"grapo_{fam}_lennorm_sqrt", grapo(fam, length_norm_power=0.5), "component", "lennorm",
            fam, "P2", "reviewer B", ["B-length-bias"],
            ["Delta = sum(delta)/sqrt(len) changes the meaning of kappa and of the c range: ablation only"])
    for fam in ("sat", "brc"):
        add(f"grapo_{fam}_with_soft_ref", grapo(fam, use_soft_ref_ema=True), "component", "soft_ref",
            fam, "P3", "paper (verify)", ["I-component"], ["soft_ref KL gate independent of EMA"])

    # fixed-c
    grid = {k: list(v) for k, v in FIXED_C.items()}
    if full_fixed_grid:
        for fam, extra in FIXED_C_FULL_EXTRA.items():
            grid.setdefault(fam, [])
            grid[fam] = sorted(set(grid[fam]) | set(extra))
    for fam, values in grid.items():
        for c in values:
            add(f"grapo_{fam}_fixed_c{c:g}", fixed(fam, c), "fixed_c", "fixed", fam,
                "P1" if fam in ("sat", "brc") else "P2", "paper + reviewer H", ["H-table4"],
                ["stdo_core fixed_c_value"])

    # sensitivity
    for fam in FAM:
        core = fam == "brc"
        for tau in TAU_SWEEP:
            add(f"grapo_{fam}_tau{tau:g}", grapo(fam, tau_ctrl=tau), "sensitivity", "tau", fam,
                ("P1" if tau == 10.0 else "P2") if core else "P3",
                "paper + reviewer H" if core else "reviewer H", ["H-sensitivity"])
        for s in TARGET_STD_SWEEP:
            add(f"grapo_{fam}_target_std{s:g}", grapo(fam, target_adv_std=s), "sensitivity",
                "target_std", fam, "P2" if core else "P3", "paper" if core else "reviewer B",
                ["H-sensitivity"])
        for k in KAPPA_SWEEP:
            add(f"grapo_{fam}_kappa{k:g}", grapo(fam, target_kl=k), "sensitivity", "kappa", fam,
                "P3", "reviewer B", ["B-target-KL"])
        base = FAM[fam]
        for f in RANGE_SCALES:
            lo, hi = base["c_min"] * f, base["c_max"] * f
            req = []
            if fam == "eq" and lo < 1.0:
                req.append("EQ has no interior equilibrium for c <~ 1 (paper: eq_fix collapses); "
                           "this run may collapse by construction")
            add(f"grapo_{fam}_range_x{f:g}", grapo(fam, c_min=lo, c_max=hi), "sensitivity", "range",
                fam, "P2", "reviewer B", ["B-curvature-range"], req)

    # combination with DAPO (overlong filtering only)
    for fam in FAM:
        add(f"grapo_{fam}_dapo_overlong", grapo(fam, mask_truncated_completions=True), "combo",
            "overlong", fam, "P2", "reviewer B (PARTIAL: DAPO overlong filtering only)", ["B-combo"],
            ["GRAPO+GSPO and full GRAPO+DAPO (dynamic sampling) are NOT defined"])

    if include_extensions:
        ext = dict(use_ema_kl=True, use_ema_c=True, use_soft_ref_ema=True)
        add("ext_stdo_tanh", grapo("sat", **ext), "extension", "ext", "sat", "P3", "legacy", [])
        add("ext_stdo_cosh", grapo("eq", **ext), "extension", "ext", "eq", "P3", "legacy", [])
        add("ext_stdo_tanh_no_soft_ref", grapo("sat", **{**ext, "use_soft_ref_ema": False}),
            "extension", "ext", "sat", "P3", "legacy", [])
        add("ext_stdo_tanh_no_ema_kl", grapo("sat", **{**ext, "use_ema_kl": False}),
            "extension", "ext", "sat", "P3", "legacy", [],
            ["no_ema_kl also changes the soft-ref KL gate input from EMA-KL to the instantaneous KL"])
        add("ext_stdo_tanh_no_ema_c", grapo("sat", **{**ext, "use_ema_c": False}),
            "extension", "ext", "sat", "P3", "legacy", [])
        add("ext_stdo_tanh_no_ema_both", grapo("sat", **{**ext, "use_ema_kl": False, "use_ema_c": False}),
            "extension", "ext", "sat", "P3", "legacy", [])


def build_matrix():
    for r in REGISTRY:
        if r["group"] == "extension":
            continue
        seeds = SEEDS_MULTI if r["name"] in MULTI_SEED_CONFIGS else SEEDS_SINGLE
        for s in seeds:
            MATRIX.append(dict(model=MAIN_MODEL, dataset=MAIN_DATASET, config=r["name"], seed=s,
                               priority=r["priority"], blocked=False, reason=""))
    names = {r["name"] for r in REGISTRY}
    for name in OFFPOLICY_CONFIGS:
        assert name in names, f"off-policy config {name} is not defined"
        MATRIX.append(dict(model=MAIN_MODEL, dataset=MAIN_DATASET, config=name, seed=42, priority="P2",
                           blocked=False, reason="", variant="offpolicy", env={"GEN_BS": OFFPOLICY_GEN_BS}))
    for name in TIMING_CONFIGS:
        assert name in names, f"timing config {name} is not defined"
        MATRIX.append(dict(model=MAIN_MODEL, dataset=MAIN_DATASET, config=name, seed=42, priority="P2",
                           blocked=False, reason="", variant="timing",
                           env={"DISABLE_DIAG": 1, "MAX_STEPS": TIMING_STEPS, "RUN_TAG": "timing"}))
    for mk, m in MODELS.items():
        if mk == MAIN_MODEL:
            continue
        for cname in m["configs"]:
            MATRIX.append(dict(model=mk, dataset=MAIN_DATASET, config=cname, seed=42,
                               priority="P1", blocked=False, reason=""))
    for dk, d in DATASETS.items():
        if d["type"] != "mbpp":
            continue
        for mk in d["models"]:
            for cname in d["configs"]:
                MATRIX.append(dict(model=mk, dataset=dk, config=cname, seed=42, priority="P1",
                                   blocked=d["blocked"], reason=d.get("blocked_reason", "")))


# ───────────────────────── validation ─────────────────────────
def _close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol


def semantic_errors(r, c):
    errs = []
    cfg, kind, fam = r["cfg"], r["kind"], r["fam"]

    if r["group"] == "baseline":
        for k, v in BASELINES.get(r["name"], {"hp": {}})["hp"].items():
            got = getattr(c, k, None)
            same = _close(got, v) if isinstance(v, float) and got is not None else got == v
            if not same:
                errs.append(f"{k}: expected {v!r} got {got!r}")
        return errs

    if cfg["method"].startswith("GRPO_ADAPT"):
        want = logit(((0.02 - 0.005) / (0.3 - 0.005)) if cfg["method"].endswith("BETA")
                     else ((0.30 - 0.20) / (0.30 - 0.05)))
        if not _close(c.u_c, want, 1e-6):
            errs.append("u_c_init does not match the actuator's baseline value")
        return errs

    if fam is None or kind == "ext":
        return errs

    spec = FAM[fam]
    if kind not in ("linear", "alt_surrogate"):
        if c.use_tanh_gate != spec["use_tanh_gate"] or c.use_log_cosh != spec["use_log_cosh"]:
            errs.append("surrogate flags differ from family")
        if spec.get("log_cosh_mode") and c.log_cosh_mode != spec["log_cosh_mode"]:
            errs.append("log_cosh_mode differs from family")
    if not _close(c.delta_c, c.c_max - c.c_min, 1e-9):
        errs.append("delta_c != c_max - c_min")
    if not (_close(c.c_min, cfg["c_min"]) and _close(c.c_max, cfg["c_max"])):
        errs.append("loaded bounds differ from JSON")

    if kind == "fixed":
        fv = getattr(c, "fixed_c_value", None)
        if fv is None:
            errs.append("fixed_c_value not loaded by STDOConfig.from_dict")
        elif not _close(fv, cfg["fixed_c_value"]) or not _close(c.c_bar, fv):
            errs.append("c_bar != fixed_c_value")
        if c.use_adaptive_c or c.use_signal_gate or c.use_ema_c:
            errs.append("fixed-c must disable controller, gate and c-EMA")
    else:
        if not c.use_adaptive_c:
            errs.append("adaptive run must have use_adaptive_c=True")
        if not c.c_max > c.c_min:
            errs.append("c_max must exceed c_min")

    if kind == "main":
        if not (c.tau_ctrl == 6.154 and c.target_kl == 0.02 and c.target_adv_std == 0.3):
            errs.append("main differs from paper controller values")
        if c.use_ema_kl or c.use_ema_c or c.use_soft_ref_ema or not c.use_signal_gate:
            errs.append("main must have no EMA / soft-ref and gate on")
    if kind == "token" and getattr(c, "ratio_level", None) != "token":
        errs.append("ratio_level not loaded by STDOConfig.from_dict")
    if kind == "linear" and (c.use_tanh_gate or c.use_log_cosh):
        errs.append("linear must disable tanh and log-cosh")
    if kind == "alt_surrogate" and getattr(c, "surrogate_family", None) != cfg.get("surrogate_family"):
        errs.append("surrogate_family not loaded by STDOConfig.from_dict")
    if kind == "lennorm" and not _close(getattr(c, "length_norm_power", 1.0), cfg["length_norm_power"]):
        errs.append("length_norm_power not loaded by STDOConfig.from_dict")
    if kind == "overlong" and not getattr(c, "mask_truncated_completions", False):
        errs.append("mask_truncated_completions not loaded")
    if kind == "kl_penalty" and not (c.use_kl_loss and c.beta_kl > 0):
        errs.append("kl_penalty needs use_kl_loss and beta_kl>0")
    if kind == "no_gate" and c.use_signal_gate:
        errs.append("signal gate should be off")
    if kind == "soft_ref" and not c.use_soft_ref_ema:
        errs.append("soft-ref should be on")
    return errs


def trl_mapping_errors(out):
    from types import SimpleNamespace
    try:
        from stdo_trl.scripts.train_stdo import build_training_args
    except Exception as e:  # noqa: BLE001
        print("semantic-check SKIPPED (import failed):", repr(e))
        return 0
    args = SimpleNamespace(
        output_dir="/tmp/cfgmap", run_name="cfgmap", learning_rate=1e-5,
        per_device_train_batch_size=8, gradient_accumulation_steps=1, max_completion_length=2048,
        num_generations=8, num_train_epochs=1.0, max_steps=-1, logging_steps=1, save_steps=100,
        seed=42, generation_batch_size=16)
    bad = 0
    for r in REGISTRY:
        c = STDOConfig.from_json_file(str(out / f"{r['name']}.json"))
        try:
            ta = build_training_args(args, c)
        except ValueError as e:
            if "bf16" in str(e):
                print("semantic-check SKIPPED (needs a GPU node: bf16)")
                return 0
            bad += 1
            print("TRL-MAPPING ERROR", r["name"], repr(e))
            continue
        m, errs = c.method.upper(), []
        want_beta = c.beta_kl if c.use_kl_loss else 1e-8
        if m == "GRPO" and not (ta.loss_type == "grpo" and _close(ta.beta, want_beta)):
            errs.append("GRPO mapping")
        if m == "SAPO" and not (ta.loss_type == "sapo" and ta.sapo_temperature_pos == 1.0
                                and ta.sapo_temperature_neg == 1.05):
            errs.append("SAPO mapping")
        if m == "DAPO" and not (ta.loss_type == "dapo" and _close(ta.epsilon_high, 0.28)):
            errs.append("DAPO mapping")
        if m == "GSPO" and not (ta.importance_sampling_level == "sequence" and ta.loss_type == "grpo"):
            errs.append("GSPO mapping")
        if m == "DR_GRPO" and not (ta.loss_type == "dr_grpo" and getattr(ta, "scale_rewards", "") == "none"):
            errs.append("Dr.GRPO mapping")
        if m == "BNPO" and ta.loss_type != "bnpo":
            errs.append("BNPO mapping")
        if m == "STDO" and ta.beta > 1e-6:
            errs.append("STDO must keep beta ~ 0")
        if r["kind"] == "overlong" and not getattr(ta, "mask_truncated_completions", False):
            errs.append("overlong mapping")
        if errs:
            bad += 1
            print("TRL-MAPPING ERROR", r["name"], errs)
    return bad


SWEEPS = {
    "tau_brc": ["grapo_brc_tau4", "grapo_brc", "grapo_brc_tau10"],
    "target_std_brc": ["grapo_brc_target_std0.5", "grapo_brc", "grapo_brc_target_std1"],
    "kappa_brc": ["grapo_brc_kappa0.005", "grapo_brc", "grapo_brc_kappa0.08"],
    "range_sat": ["grapo_sat_range_x0.5", "grapo_sat", "grapo_sat_range_x2"],
    "range_brc": ["grapo_brc_range_x0.5", "grapo_brc", "grapo_brc_range_x2"],
    "range_eq": ["grapo_eq_range_x0.5", "grapo_eq", "grapo_eq_range_x2"],
}


def validate(out, semantic):
    bad = 0
    for r in REGISTRY:
        try:
            c = STDOConfig.from_json_file(str(out / f"{r['name']}.json"))
        except Exception as e:  # noqa: BLE001
            bad += 1
            print("INVALID", r["name"], repr(e))
            continue
        for e in semantic_errors(r, c):
            bad += 1
            print("SEMANTIC", r["name"], "->", e)
    names = {r["name"] for r in REGISTRY}
    for k, lst in SWEEPS.items():
        miss = [n for n in lst if n not in names]
        if miss:
            bad += 1
            print("SWEEP missing", k, miss)
    if semantic:
        bad += trl_mapping_errors(out)
    return bad


# ───────────────────────── coverage from the matrix ─────────────────────────
def _seeds(config, model=MAIN_MODEL, dataset=MAIN_DATASET, include_blocked=False):
    return len({m["seed"] for m in MATRIX if m["config"] == config and m["model"] == model
                and m["dataset"] == dataset and (include_blocked or not m["blocked"])})


def coverage():
    names = {r["name"] for r in REGISTRY}
    big = [k for k in MODELS if k != MAIN_MODEL]

    def all_cfgs(cfgs, seeds=1):
        have = [c for c in cfgs if c in names and _seeds(c) >= seeds]
        return "PLANNED" if len(have) == len(cfgs) else ("PARTIAL" if have else "MISSING")

    def models_with(cfgs):
        return [k for k in big if all(_seeds(c, k) >= 1 for c in cfgs)]

    kind = defaultdict(list)
    for r in REGISTRY:
        kind[r["kind"]].append(r["name"])

    rows = []
    rows.append(("B-scale", "larger models (>= 1 model >= 7B, GRPO + GRAPO)",
                 "PLANNED" if any(MODELS[k]["ngpu"] >= 4 and k in models_with(["grpo", "grapo_sat"])
                                  for k in big) else "MISSING",
                 "run-level; unmeasured cost"))
    rows.append(("H-models", "3 additional models (smaller, larger, other family)",
                 "PLANNED" if len(models_with(["grpo", "grapo_sat"])) >= 3 else "PARTIAL",
                 f"models: {models_with(['grpo', 'grapo_sat'])}"))
    rows.append(("H-seeds", "main stability results over >= 3 seeds (+ collapse frequency)",
                 all_cfgs(["grapo_sat", "grapo_brc", "grapo_eq", "grpo", "sapo"], 3),
                 "needs a cross-run aggregation script (run_summary.json -> collapse frequency); not written yet"))
    rows.append(("H-collapse", "BRC tau=10 over seeds", all_cfgs(["grapo_brc", "grapo_brc_tau10"], 3), ""))
    rows.append(("H-sensitivity", "tau {4,6.154,10}, target_std {0.3,0.5,1.0}",
                 all_cfgs(SWEEPS["tau_brc"] + SWEEPS["target_std_brc"]), "single seed for off-main points"))
    rows.append(("H-table4", "fixed-c (SAT, BRC) vs adaptive",
                 all_cfgs(kind["fixed"] + ["grapo_sat", "grapo_brc"]),
                 "evaluation of final checkpoints: evaluation/evaluate_reasoning.py (math only)"))
    rows.append(("B-baselines", "DAPO, GSPO, SAPO, Dr.GRPO, BNPO, GRPO",
                 all_cfgs(["grpo", "sapo", "dapo", "gspo", "dr_grpo", "bnpo"]),
                 "unverified baseline hp: " + ", ".join(n for n, s in BASELINES.items() if not s["verified"])))
    rows.append(("B-combo", "orthogonality with DAPO / GSPO", "PARTIAL",
                 "only DAPO overlong-filtering; GRAPO+GSPO and full GRAPO+DAPO undefined"))
    rows.append(("B-curvature-range", "sensitivity of [c_min, c_max]",
                 all_cfgs(SWEEPS["range_sat"] + SWEEPS["range_brc"] + SWEEPS["range_eq"]),
                 "eq range_x0.5 may collapse by construction"))
    rows.append(("B-target-KL", "sensitivity of kappa", all_cfgs(SWEEPS["kappa_brc"]), "P3"))
    rows.append(("B-minor2", "compute overhead", "LOG-LEVEL",
                 "run_summary.json: mean_step_compute_time, mean_generate_time, mean_backward_est_time, "
                 "peak_cuda_mem_gb (use DISABLE_DIAG=1 for timing runs)"))
    rows.append(("B-token-vs-seq", "length-normalization bias (token vs sequence)",
                 all_cfgs(kind["token"] + ["grapo_sat", "grapo_brc", "grapo_eq"]),
                 "+ rollout logs: mean_len_correct/incorrect, truncated fraction"))
    rows.append(("I-geometry", "geometry vs KL penalty / adaptive beta / adaptive clip",
                 all_cfgs(["grapo_linear", "grpo_adapt_beta", "grpo_adapt_clip",
                           "grapo_sat_kl_penalty", "grapo_brc_kl_penalty",
                           "grapo_softsign", "grapo_arctan"]),
                 "adaptive effect on loss needs TRL source check"))
    rows.append(("I-component", "which component helps",
                 all_cfgs(kind["token"] + kind["fixed"] + ["grapo_sat_no_signal_gate", "grapo_brc_no_signal_gate"]), ""))
    mb = [m for m in MATRIX if m["dataset"] == "mbpp"]
    rows.append(("I-domain", "tasks beyond math",
                 "BLOCKED" if mb and all(m["blocked"] for m in mb) else ("PLANNED" if mb else "MISSING"),
                 (mb[0]["reason"] + " | " if mb and mb[0]["reason"] else "")
                 + "no MBPP evaluation script yet (evaluate_reasoning.py is math-only)"))
    return rows


def print_coverage():
    print("\n== Reviewer-comment coverage (PLANNED = scheduled in the run matrix, NOT executed) ==")
    for key, desc, status, note in coverage():
        print(f"{key:18s} {status:9s} {desc}")
        if note:
            print(f"{'':28s}-> {note}")


def sbatch_line(run, script):
    m, d = MODELS[run["model"]], DATASETS[run["dataset"]]
    env = {"CONFIG_NAME": run["config"], "SEED": run["seed"], "MODEL": m["hf"], "DATASET": d["type"],
           "NGPU": m["ngpu"], "LR": m["lr"], "VLLM_UTIL": m["vllm_util"], "VLLM_MAXLEN": m["vllm_maxlen"],
           "MAX_COMPLETION": d["max_completion"], "MAX_SAMPLES": d["max_samples"]}
    env.update(run.get("env", {}))      # per-run overrides (off-policy / timing protocols)
    exp = ",".join(f"{k}={v}" for k, v in env.items())
    return f"sbatch --gres=gpu:{m['ngpu']} --time={m['time']} --export=ALL,{exp} {script}"


def print_launch(a):
    allowed = {"P1": {"P1"}, "P2": {"P1", "P2"}, "P3": {"P1", "P2", "P3"}}[a.launch]
    models = set(a.models.split(",")) if a.models else set(MODELS)
    n, hours, unmeasured = 0, 0.0, 0
    print(f"\n# sbatch commands (priority <= {a.launch}, models: {sorted(models)})")
    for run in MATRIX:
        if run["priority"] not in allowed or run["model"] not in models:
            continue
        if run["blocked"] and not a.include_blocked:
            continue
        print(("# BLOCKED: " if run["blocked"] else "") + sbatch_line(run, a.script))
        n += 1
        h = MODELS[run["model"]]["hours"]
        hours += h or 0.0
        unmeasured += 0 if h else 1
    print(f"# runs: {n} | measured cost: {hours:.0f} 2-GPU-hours | runs with unmeasured cost: {unmeasured}")


def _write_atomic(path, text):
    """Readers (running jobs, run_main.sh) never see a half-written or missing config."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.environ.get("CONFIG_OUT", str(ROOT / "ablation_configs" / "final")))
    ap.add_argument("--include-extensions", action="store_true")
    ap.add_argument("--full-fixed-grid", action="store_true")
    ap.add_argument("--include-blocked", action="store_true")
    ap.add_argument("--semantic-check", action="store_true")
    ap.add_argument("--coverage", action="store_true")
    ap.add_argument("--launch", choices=["P1", "P2", "P3"], default=None)
    ap.add_argument("--models", default="")
    ap.add_argument("--script", default="scripts/run_main.sh")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    build(a.include_extensions, a.full_fixed_grid)
    build_matrix()

    for r in REGISTRY:
        full = {**DEFAULTS, **r["cfg"], "description": r["name"], "_name": r["name"],
                "_group": r["group"], "_kind": r["kind"], "_priority": r["priority"],
                "_source": r["source"], "_tags": r["tags"], "_provenance": r["provenance"]}
        _write_atomic(out / f"{r['name']}.json", json.dumps(full, indent=2))

    manifest = [{k: r[k] for k in ("name", "group", "kind", "priority", "source", "tags", "requires",
                                   "provenance", "verified")} for r in REGISTRY]
    _write_atomic(out / "manifest.json", json.dumps(manifest, indent=2))
    _write_atomic(out / "experiment_matrix.json",
                  json.dumps({"models": MODELS, "datasets": DATASETS, "sweeps": SWEEPS, "runs": MATRIX},
                             indent=2))

    # remove only stale configs from earlier generator versions
    keep = {f"{r['name']}.json" for r in REGISTRY} | {"manifest.json", "experiment_matrix.json"}
    for old in out.glob("*.json"):
        if old.name not in keep:
            old.unlink()

    bad = validate(out, a.semantic_check)

    print(f"{len(REGISTRY)} configs, {len(MATRIX)} planned runs -> {out} | problems: {bad}")
    for g, n in sorted(Counter(r["group"] for r in REGISTRY).items()):
        print(f"  {g}: {n}")
    print("priorities:", dict(sorted(Counter(r["priority"] for r in REGISTRY).items())))
    unv = [r["name"] for r in REGISTRY if not r["verified"]]
    if unv:
        print("UNVERIFIED baseline hyper-parameters:", unv)
    if a.coverage:
        print_coverage()
    if a.launch:
        print_launch(a)
    raise SystemExit(bad)


if __name__ == "__main__":
    main()