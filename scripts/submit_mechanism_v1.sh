#!/usr/bin/env bash
set -Eeuo pipefail

cd "${PROJECT_DIR:-/data/cat/ws/more570g-agpo/grapo_project}"

SUBMIT="${SUBMIT:-0}"
ARMS="${ARMS:-linear sat brc}"
SEEDS="${SEEDS:-50 51 52}"
LR="${LR:-3e-5}"
MAX_STEPS="${MAX_STEPS:-400}"
SAVE_STEPS="${SAVE_STEPS:-100}"
KEEP="${KEEP:-4}"
TIME="${TIME:-03:00:00}"
CHAINS="${CHAINS:-8}"
TAG="${TAG:-MechV1_HighLR}"
CFGDIR="ablation_configs/reviewer_mechanism"

[[ "$SUBMIT" =~ ^[01]$ ]] || exit 2
[[ "$CHAINS" =~ ^[1-9][0-9]*$ ]] || exit 2
[[ "$MAX_STEPS" =~ ^[1-9][0-9]*$ ]] || exit 2
[[ "$SAVE_STEPS" =~ ^[1-9][0-9]*$ ]] || exit 2
[[ "$KEEP" =~ ^[1-9][0-9]*$ ]] || exit 2
[[ "$TAG" =~ ^[A-Za-z0-9_.-]+$ ]] || {
    echo "TAG must contain only letters, numbers, _, . or -"
    exit 2
}

test -f scripts/run_main.sh
grep -q 'STDO_SAVE_TOTAL_LIMIT' stdo_trl/scripts/train_stdo.py || {
    echo "STOP: local train_stdo.py has no retention env support"
    exit 2
}
grep -q 'STDO_LOSS_AGG' stdo_trl/losses/stdo_core.py || {
    echo "STOP: aggregation knob missing"
    exit 2
}

mkdir -p logs "$CFGDIR"

python - "$CFGDIR" <<'PY'
import copy
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
src = Path("ablation_configs/final")
sat = json.loads((src / "grapo_sat_fixed_c4p5.json").read_text())
brc = json.loads((src / "grapo_brc_fixed_c1.15.json").read_text())

def clean(x):
    x = copy.deepcopy(x)
    x.update(
        method="STDO",
        use_adaptive_c=False,
        use_signal_gate=False,
        use_ema_kl=False,
        use_ema_c=False,
        use_soft_ref_ema=False,
        use_kl_loss=False,
        beta_kl=0.0,
        ratio_level="sequence",
        length_norm_power=1.0,
        mask_truncated_completions=False,
        surrogate_family="",
    )
    return x

s = clean(sat)
s.update(
    use_tanh_gate=True,
    use_log_cosh=False,
    fixed_c_value=4.5,
)

l = copy.deepcopy(s)
l.update(use_tanh_gate=False, use_log_cosh=False)

b = clean(brc)
b.update(
    use_tanh_gate=False,
    use_log_cosh=True,
    log_cosh_mode="brc",
    fixed_c_value=1.15,
)

a = copy.deepcopy(s)
a.update(surrogate_family="arctan")

configs = {
    "linear": l,
    "sat": s,
    "brc": b,
    "arctan": a,
    "linear_tokagg": copy.deepcopy(l),
    "sat_tokagg": copy.deepcopy(s),
}

from stdo.configs.base import STDOConfig

for arm, cfg in configs.items():
    name = "mech_" + arm
    cfg["description"] = "Reviewer mechanism ablation: " + arm
    cfg["_name"] = name
    p = out / (name + ".json")
    p.write_text(json.dumps(cfg, indent=2) + "\n")
    STDOConfig.from_json_file(str(p))
    print("validated:", p)
PY

declare -A LAST=()
n=0

for S in $SEEDS; do
    [[ "$S" =~ ^[0-9]+$ ]] || exit 2

    for ARM in $ARMS; do
        case "$ARM" in
            linear|sat|brc|arctan)
                AGG=seq
                ;;
            linear_tokagg|sat_tokagg)
                AGG=token
                ;;
            *)
                echo "Unknown arm: $ARM"
                exit 2
                ;;
        esac

        CFG="mech_${ARM}"
        RT="${TAG}"
        OUT="stdo_trl_runs/main_Qwen2.5-Math-1.5B_${CFG}_s${S}_strict_mu1_${RT}_steps${MAX_STEPS}"

        if [ -d "$OUT" ]; then
            echo "SKIP existing output: $OUT"
            continue
        fi

        CHAIN=$((n % CHAINS))
        DEP=()
        if [ -n "${LAST[$CHAIN]:-}" ]; then
            DEP=("--dependency=afterany:${LAST[$CHAIN]}")
        fi

        printf '[%02d] arm=%s seed=%s lr=%s steps=%s agg=%s chain=%s\n' \
            "$((n+1))" "$ARM" "$S" "$LR" "$MAX_STEPS" "$AGG" "$CHAIN"
        echo "     output=$OUT"

        if [ "$SUBMIT" = 1 ]; then
            JID=$(
                (
                    for V in ${!STDO_@}; do unset "$V"; done

                    export CONFIG_NAME="$CFG"
                    export CONFIG_DIR="$CFGDIR"
                    export SEED="$S"
                    export DATA_SEED="$S"
                    export MODEL="Qwen/Qwen2.5-Math-1.5B"
                    export DATASET=math DATASET_SPLIT=train
                    export DIFFICULTY_LEVEL=5 MAX_SAMPLES=2000
                    export NGPU=2 GLOBAL_COMPLETIONS=16
                    export NUM_GENERATIONS=8 GRAD_ACCUM_STEPS=1
                    export GEN_BS=16 NUM_ITERATIONS=1
                    export REUSE_CORRECTION=strict
                    export LR MAX_STEPS SAVE_STEPS
                    export RUN_TAG="$RT"
                    export STDO_SAVE_TOTAL_LIMIT="$KEEP"
                    export STDO_LOSS_AGG="$AGG"
                    export STDO_ADV_NORM=all
                    export LOGGING_STEPS=1 DISABLE_DIAG=0
                    export MAX_COMPLETION=2048
                    export USE_VLLM=1 VLLM_MODE=colocate
                    export VLLM_UTIL=0.25 VLLM_MAXLEN=4096
                    export VLLM_IS=off
                    export LEGACY_COMPAT=1 MODEL_DTYPE=float32
                    export MIXED_PRECISION=bf16 FP32_COMPUTE=0
                    export TEMPERATURE=1.0 TOP_P=1.0 TOP_K=50
                    export LR_SCHEDULER=cosine WARMUP_RATIO=0.03
                    export WEIGHT_DECAY=0.01
                    export PROMPT_STYLE=legacy
                    export GUARD=0 OUTLIER_TAU=0
                    export OUTLIER_SCALE=0.25
                    export CONTROLLER_MODE=standard
                    export AUTO_RESUBMIT=0

                    sbatch --parsable \
                        --time="$TIME" \
                        --export=ALL \
                        --job-name="M_${ARM}_s${S}" \
                        "${DEP[@]}" \
                        scripts/run_main.sh
                )
            )
            LAST[$CHAIN]="${JID%%;*}"
            echo "     submitted=${LAST[$CHAIN]}"
        else
            LAST[$CHAIN]="dry_${n}"
        fi

        n=$((n+1))
    done
done

echo "planned/submitted runs=$n"
echo "concurrency within this submission=$CHAINS runs, $((2*CHAINS)) GPUs"
echo "SUBMIT=$SUBMIT"
