#!/bin/bash
# Matched adaptive-vs-fixed SAT pilot.
#
# Dry-run:
#   bash scripts/run_adaptive_vs_fixed_G3e5.sh
#
# Submit:
#   SUBMIT=1 bash scripts/run_adaptive_vs_fixed_G3e5.sh
#
# Exactly 3 seeds per arm; 6 runs total.
# Default seeds: 50 51 52.
# Use a fresh TAG_SUFFIX / AUDIT_PLAN_DIR for every new experiment.

set -Eeuo pipefail

cd "${PROJECT_DIR:-/data/cat/ws/more570g-grapo/grapo_project}"
export PROJECT_DIR="$PWD"

PYTHON="${PYTHON:-python}"

if [ ! -f scripts/submit_revision.sh ]; then
    echo "scripts/submit_revision.sh not found" >&2
    exit 2
fi

if ! grep -q "ctrlcmp|grapo_sat_adaptive_c0_4p5" scripts/submit_revision.sh; then
    echo "scripts/submit_revision.sh must include the ctrlcmp stage" >&2
    exit 2
fi

export SEEDS="${SEEDS:-50 51 52}"
export LR="${LR:-3e-5}"
export MAX_STEPS=400
export SAVE_STEPS=400
export MU=1

export CHAINS="${CHAINS:-3}"
export TIME="${TIME:-02:00:00}"
export SUBMIT="${SUBMIT:-0}"
export TAG_SUFFIX="${TAG_SUFFIX:-G3e5Adapt3S}"
export CONFIG_DIR="${CONFIG_DIR:-ablation_configs/controller_G3e5Adapt3S}"
export AUDIT_PLAN_DIR="${AUDIT_PLAN_DIR:-controller_experiments/G3e5Adapt3S}"

export STAGES=ctrlcmp
export CFG_SEL="grapo_sat_fixed_c4p5 grapo_sat_adaptive_c0_4p5"

# Freeze the variables that define the comparison.
export AUTO_RESUBMIT=0

export MODEL=Qwen/Qwen2.5-Math-1.5B
export DATASET=math
export DATASET_SPLIT=train
export DIFFICULTY_LEVEL=5
export MAX_SAMPLES=2000

export NGPU=2
export GLOBAL_COMPLETIONS=16
export NUM_GENERATIONS=8
export GRAD_ACCUM_STEPS=1
export GEN_BS=16

export TEMPERATURE=1.0
export TOP_P=1.0
export TOP_K=50
export MODEL_DTYPE=float32
export MIXED_PRECISION=bf16
export FP32_COMPUTE=0

export LR_SCHEDULER=cosine
export WARMUP_RATIO=0.03
export WEIGHT_DECAY=0.01
export PROMPT_STYLE=legacy
export LEGACY_COMPAT=1

export USE_VLLM=1
export VLLM_MODE=colocate
export VLLM_UTIL=0.25
export VLLM_MAXLEN=4096
export VLLM_IS=off

export CONTROLLER_MODE=legacy
export CONTROLLER_KL_MODE=paper_sequence
export CONTROLLER_CADENCE=optimizer_step

export OUTLIER_TAU=0
export OUTLIER_SCALE=0.25
export GUARD=0
export DISABLE_DIAG=0
export LOGGING_STEPS=1

export STDO_ADV_POP_SCALE=0
export STDO_LOSS_AGG=seq
export STDO_ADV_NORM=all
export STDO_DELTA_CAP=0
export STDO_CTRL_DELTA_CAP=0
export STDO_ENT_GATE=0
export STDO_ENTROPY_CTRL=0

# ---------------------------------------------------------------------
# 1) Validate and create/reuse the two isolated configs.
# ---------------------------------------------------------------------
"${PYTHON}" - <<'PY_CONFIG'
import inspect
import json
import math
import os
import re
from pathlib import Path

from stdo.configs.base import STDOConfig

seeds = os.environ["SEEDS"].split()

if len(seeds) != 3 or len(set(seeds)) != 3 or any(not s.isdigit() for s in seeds):
    raise SystemExit("SEEDS must contain exactly 3 distinct nonnegative integers.")

if not re.fullmatch(r"[A-Za-z0-9_-]+", os.environ["TAG_SUFFIX"]):
    raise SystemExit("Invalid TAG_SUFFIX.")

if os.environ["SUBMIT"] not in {"0", "1"}:
    raise SystemExit("SUBMIT must be 0 or 1.")

if not os.environ["CHAINS"].isdigit() or int(os.environ["CHAINS"]) < 1:
    raise SystemExit("Invalid CHAINS.")

template_path = Path("ablation_configs/final/grapo_sat_fixed_c4p5.json")
template = json.loads(template_path.read_text(encoding="utf-8"))

if str(template.get("method", "")).upper() != "STDO":
    raise SystemExit("Template must be an STDO config.")

c_min = float(template.get("c_min", 1.5))
c_max = float(template.get("c_max", 12.0))
c0 = 4.5

if not c_min < c0 < c_max:
    raise SystemExit("c0=4.5 is outside the adaptive curvature range.")

u0 = math.log((c0 - c_min) / (c_max - c0))

shared = dict(template)
shared.update(
    method="STDO",
    surrogate_family="",
    use_tanh_gate=True,
    use_log_cosh=False,
    use_signal_gate=True,
    use_ema_kl=False,
    use_ema_c=False,
    use_soft_ref_ema=False,
    use_kl_loss=False,
    beta_kl=0.0,
    ratio_level="sequence",
    length_norm_power=1.0,
    u_c_init=u0,
    c_min=c_min,
    c_max=c_max,
    delta_c=c_max - c_min,
    tau_ctrl=6.154,
    target_kl=0.02,
    target_adv_std=0.3,
)

configs = {
    "grapo_sat_fixed_c4p5": dict(
        shared,
        description="G3e5_fixed_c4p5",
        use_adaptive_c=False,
        fixed_c_value=4.5,
    ),
    "grapo_sat_adaptive_c0_4p5": dict(
        shared,
        description="G3e5_adaptive_c0_4p5",
        use_adaptive_c=True,
        fixed_c_value=None,
    ),
}

config_dir = Path(os.environ["CONFIG_DIR"])
config_dir.mkdir(parents=True, exist_ok=True)

checked_fields = [
    "method",
    "use_adaptive_c",
    "fixed_c_value",
    "use_signal_gate",
    "use_tanh_gate",
    "use_log_cosh",
    "surrogate_family",
    "use_ema_kl",
    "use_ema_c",
    "use_kl_loss",
    "ratio_level",
]

for name, config in configs.items():
    kwargs = {}
    if "strict" in inspect.signature(STDOConfig.from_dict).parameters:
        kwargs["strict"] = True

    loaded = STDOConfig.from_dict(config, **kwargs)

    for field in checked_fields:
        if getattr(loaded, field, "MISSING") != config[field]:
            raise SystemExit(f"{name}: config field not preserved: {field}")

    if not math.isclose(float(loaded.c_bar), c0, rel_tol=0.0, abs_tol=1e-6):
        raise SystemExit(f"{name}: initial curvature is not 4.5.")

    output = config_dir / f"{name}.json"
    payload = json.dumps(config, indent=2) + "\n"

    if output.exists() and output.read_text(encoding="utf-8") != payload:
        raise SystemExit(
            f"Existing isolated config differs; choose a fresh CONFIG_DIR: {output}"
        )

    if not output.exists():
        output.write_text(payload, encoding="utf-8")

    print(
        name,
        {
            "adaptive": config["use_adaptive_c"],
            "fixed_c": config["fixed_c_value"],
            "initial_c": c0,
            "u0": u0,
        },
    )

print("Validated configs.")
PY_CONFIG

# ---------------------------------------------------------------------
# 2) Create or validate/reuse the frozen audit plan.
# ---------------------------------------------------------------------
"${PYTHON}" - "${AUDIT_PLAN_DIR}" <<'PY_PLAN'
import hashlib
import json
import os
import sys
import time
from pathlib import Path

output = Path(sys.argv[1])
plan_path = output / "plan.json"

root = Path.cwd()
config_dir = Path(os.environ["CONFIG_DIR"])

CFGS = [
    ("grapo_sat_fixed_c4p5", "ctrlF_fix", "fixed"),
    ("grapo_sat_adaptive_c0_4p5", "ctrlA_adapt", "adaptive"),
]

SOURCE_FILES = [
    "scripts/run_main.sh",
    "scripts/submit_revision.sh",
    "stdo/configs/base.py",
    "stdo/controller/curvature_controller.py",
    "stdo/controller/signal_gate.py",
    "stdo/surrogate/tanh_gate.py",
    "stdo_trl/losses/stdo_core.py",
    "stdo_trl/trainers/stdo_trainer.py",
    "stdo_trl/scripts/train_stdo.py",
]

PARAM_KEYS = [
    "LR",
    "MAX_STEPS",
    "SAVE_STEPS",
    "NUM_ITERATIONS",
    "REUSE_CORRECTION",
    "CONTROLLER_CADENCE",
    "CONTROLLER_MODE",
    "TEMPERATURE",
    "TOP_P",
    "TOP_K",
    "NUM_GENERATIONS",
    "GEN_BS",
    "LEGACY_COMPAT",
    "STDO_ADV_POP_SCALE",
    "STDO_LOSS_AGG",
    "STDO_ADV_NORM",
    "STDO_ENT_GATE",
    "STDO_ENTROPY_CTRL",
    "TAG_SUFFIX",
    "SEEDS",
]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def current_jobs():
    jobs = []
    for seed in os.environ["SEEDS"].split():
        for cfg, tag, arm in CFGS:
            run = (
                f"main_Qwen2.5-Math-1.5B_{cfg}_s{seed}_strict_mu1_"
                f"{tag}_{os.environ['TAG_SUFFIX']}_steps400"
            )
            jobs.append(
                {
                    "run": run,
                    "seed": int(seed),
                    "arm": arm,
                    "cfg": cfg,
                    "tag": tag,
                    "cfg_sha256": sha256(config_dir / f"{cfg}.json"),
                }
            )
    return jobs


def current_params():
    return {key: os.environ.get(key) for key in PARAM_KEYS}


if plan_path.exists():
    existing = json.loads(plan_path.read_text(encoding="utf-8"))

    for path, expected in existing["source_sha256"].items():
        if sha256(root / path) != expected:
            raise SystemExit(
                f"Source changed since plan creation: {path}. "
                "Use a fresh TAG_SUFFIX and AUDIT_PLAN_DIR."
            )

    if existing.get("params") != current_params():
        raise SystemExit(
            "Current parameters differ from the frozen plan. "
            "Use a fresh TAG_SUFFIX and AUDIT_PLAN_DIR."
        )

    if existing.get("jobs") != current_jobs():
        raise SystemExit(
            "Current jobs or config hashes differ from the frozen plan. "
            "Use a fresh TAG_SUFFIX and AUDIT_PLAN_DIR."
        )

    print(f"Reusing validated frozen plan: {plan_path}")
    sys.exit(0)

if output.exists() and any(output.iterdir()):
    raise SystemExit(
        f"Audit directory exists without a valid plan.json: {output}"
    )

# New experiment only: do not reuse or silently resume existing outputs.
for job in current_jobs():
    run_dir = Path("stdo_trl_runs") / job["run"]
    if run_dir.exists():
        raise SystemExit(
            f"Run output already exists; inspect it, do not auto-resume: {run_dir}"
        )

plan = {
    "name": output.name,
    "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "root": str(root),
    "git_head": os.popen("git rev-parse HEAD").read().strip(),
    "params": current_params(),
    "configs": {
        cfg: json.loads((config_dir / f"{cfg}.json").read_text(encoding="utf-8"))
        for cfg, _, _ in CFGS
    },
    "source_sha256": {path: sha256(root / path) for path in SOURCE_FILES},
    "jobs": current_jobs(),
    "endpoint": (
        "final 50-step mean reward; terminal low threshold 0.12; "
        "descriptive n=3 paired-seed pilot"
    ),
    "warning": (
        "New exploratory pilot. Does not prove geometry/controller "
        "joint necessity or rescue of historical seed46."
    ),
}

output.mkdir(parents=True, exist_ok=True)
plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

print(
    f"Frozen plan: {plan_path}; jobs={len(plan['jobs'])}; "
    f"HEAD={plan['git_head'][:12]}"
)
PY_PLAN

# ---------------------------------------------------------------------
# 3) Queue check before a real submission.
# ---------------------------------------------------------------------
if [ "${SUBMIT}" = "1" ]; then
    if ! squeue -u "${USER}" -h -o '%j' >/dev/null; then
        echo "Cannot check Slurm queue; refusing submission." >&2
        exit 2
    fi
fi

echo "Adaptive-vs-fixed SAT pilot: seeds=[$SEEDS] lr=$LR steps=$MAX_STEPS tag=$TAG_SUFFIX SUBMIT=$SUBMIT"
echo "Fixed starts at c0=4.5 and holds c=4.5."
echo "Adaptive starts at c0=4.5 and updates the controller."
echo "Same SAT loss, advantage, sampler, and training settings."

bash scripts/submit_revision.sh
