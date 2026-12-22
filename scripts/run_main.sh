#!/bin/bash
#SBATCH --job-name=grapo_main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=14
#SBATCH --mem=360G
#SBATCH --time=03:00:00
#SBATCH --licenses=cat
#SBATCH --signal=B:USR1@900
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Create logs before sbatch: mkdir -p logs
set -Eeuo pipefail

CONFIG_NAME="${CONFIG_NAME:?set CONFIG_NAME, e.g. grapo_sat}"
CONFIG_DIR="${CONFIG_DIR:-ablation_configs/final}"
SEED="${SEED:-42}"
DATA_SEED="${DATA_SEED:-42}"
NGPU="${NGPU:-2}"
MODEL="${MODEL:-Qwen/Qwen2.5-Math-1.5B}"
DATASET="${DATASET:-math}"
DATASET_SPLIT="${DATASET_SPLIT:-train}"
DIFFICULTY_LEVEL="${DIFFICULTY_LEVEL:-5}"
LR="${LR:-1e-5}"
MAX_SAMPLES="${MAX_SAMPLES:-2000}"
MAX_COMPLETION="${MAX_COMPLETION:-2048}"
NUM_GENERATIONS="${NUM_GENERATIONS:-8}"
GLOBAL_COMPLETIONS="${GLOBAL_COMPLETIONS:-16}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-1}"
GEN_BS="${GEN_BS:-$GLOBAL_COMPLETIONS}"
NUM_ITERATIONS="${NUM_ITERATIONS:-1}"
REUSE_CORRECTION="${REUSE_CORRECTION:-}"
CONTROLLER_KL_MODE="${CONTROLLER_KL_MODE:-paper_sequence}"
CONTROLLER_CADENCE="${CONTROLLER_CADENCE:-optimizer_step}"
MAX_STEPS="${MAX_STEPS:-1000}"
NUM_EPOCHS="${NUM_EPOCHS:-1}"
SAVE_STEPS="${SAVE_STEPS:-100}"
LOGGING_STEPS="${LOGGING_STEPS:-1}"
RUN_TAG_RAW="${RUN_TAG:-}"
USE_VLLM="${USE_VLLM:-1}"
VLLM_MODE="${VLLM_MODE:-colocate}"
VLLM_UTIL="${VLLM_UTIL:-0.25}"
VLLM_MAXLEN="${VLLM_MAXLEN:-4096}"
DISABLE_DIAG="${DISABLE_DIAG:-0}"
AUTO_RESUBMIT="${AUTO_RESUBMIT:-0}"
RESUBMIT_TIME="${RESUBMIT_TIME:-06:00:00}"

WS_DIR="${WS_DIR:-/data/cat/ws/more570g-grapo}"
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$WS_DIR/grapo_project}}"
VENV_DIR="${VENV_DIR:-$WS_DIR/my_env}"
CUDA_MODULE="${CUDA_MODULE:-CUDA/12.1}"

is_uint() { [[ "$1" =~ ^[0-9]+$ ]]; }
fail() { echo "ERROR: $*" >&2; exit 2; }
for pair in "NGPU:$NGPU" "NUM_GENERATIONS:$NUM_GENERATIONS" \
            "GLOBAL_COMPLETIONS:$GLOBAL_COMPLETIONS" \
            "GRAD_ACCUM_STEPS:$GRAD_ACCUM_STEPS" "GEN_BS:$GEN_BS" \
            "NUM_ITERATIONS:$NUM_ITERATIONS"; do
    key="${pair%%:*}"; value="${pair#*:}"
    is_uint "$value" && [ "$value" -gt 0 ] || fail "$key must be a positive integer, got '$value'"
done
case "$DATASET" in math|mbpp) ;; *) fail "DATASET must be math or mbpp" ;; esac
case "$CONTROLLER_KL_MODE" in paper_sequence|token_forward) ;; *) fail "invalid CONTROLLER_KL_MODE" ;; esac
case "$CONTROLLER_CADENCE" in optimizer_step|rollout) ;; *) fail "invalid CONTROLLER_CADENCE" ;; esac

if [ -z "$REUSE_CORRECTION" ]; then
    if [ "$NUM_ITERATIONS" -eq 1 ]; then REUSE_CORRECTION="strict"; else REUSE_CORRECTION="old_anchor"; fi
fi
case "$REUSE_CORRECTION" in strict|old_anchor) ;; *) fail "REUSE_CORRECTION must be strict or old_anchor" ;; esac
if [ "$NUM_ITERATIONS" -eq 1 ] && [ "$REUSE_CORRECTION" != strict ]; then
    fail "NUM_ITERATIONS=1 requires REUSE_CORRECTION=strict"
fi
if [ "$NUM_ITERATIONS" -gt 1 ] && [ "$REUSE_CORRECTION" != old_anchor ]; then
    fail "NUM_ITERATIONS>1 requires REUSE_CORRECTION=old_anchor"
fi

DENOM=$((NGPU * GRAD_ACCUM_STEPS))
[ $((GLOBAL_COMPLETIONS % DENOM)) -eq 0 ] || \
    fail "GLOBAL_COMPLETIONS must be divisible by NGPU*GRAD_ACCUM_STEPS=$DENOM"
PER_DEVICE=$((GLOBAL_COMPLETIONS / DENOM))
[ $((GLOBAL_COMPLETIONS % NUM_GENERATIONS)) -eq 0 ] || \
    fail "GLOBAL_COMPLETIONS must be divisible by NUM_GENERATIONS"
[ $((GEN_BS % NUM_GENERATIONS)) -eq 0 ] || \
    fail "GEN_BS must be divisible by NUM_GENERATIONS"
[ $((GEN_BS % GLOBAL_COMPLETIONS)) -eq 0 ] || \
    fail "GEN_BS must be a multiple of GLOBAL_COMPLETIONS"

cd "$PROJECT_DIR" || fail "cannot cd to $PROJECT_DIR"
unset -f module _module_raw ml 2>/dev/null || true
source /usr/share/lmod/lmod/init/bash || exit 1

module load release/25.06 || exit 1
module load "$CUDA_MODULE" || exit 1
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate" || fail "cannot activate $VENV_DIR"

export PYTHONNOUSERSITE=1
export PYTHONPATH="$PROJECT_DIR:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-$WS_DIR/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$WS_DIR/datasets_cache}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$WS_DIR/triton_cache}"
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export PYTHONFAULTHANDLER=1
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    export CUDA_VISIBLE_DEVICES
    CUDA_VISIBLE_DEVICES="$(seq -s, 0 $((NGPU - 1)))"
fi

mkdir -p logs stdo_trl_runs "$TRITON_CACHE_DIR"
CFG="${CONFIG_DIR}/${CONFIG_NAME}.json"
ACCEL_CFG="configs/accelerate_fsdp_${NGPU}gpu.yaml"
[ -f "$ACCEL_CFG" ] || fail "missing Accelerate config: $ACCEL_CFG"
if [ ! -f "$CFG" ]; then python scripts/gen_configs.py; fi
[ -f "$CFG" ] || fail "missing method config: $CFG"

METHOD="$(python - "$CFG" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    print(str(json.load(f).get("method", "STDO")).upper())
PY
)"
if [ "$METHOD" = STDO ] && [ "$NUM_ITERATIONS" -gt 1 ]; then
    echo "WARNING: STDO num_iterations=$NUM_ITERATIONS is an old-policy-anchor extension, not paper-strict." >&2
fi

PROTOCOL="strict_mu1"
[ "$NUM_ITERATIONS" -gt 1 ] && PROTOCOL="old_mu${NUM_ITERATIONS}"
TAG="$PROTOCOL"
[ -n "$RUN_TAG_RAW" ] && TAG="${TAG}_${RUN_TAG_RAW}"
[ "$GEN_BS" -ne "$GLOBAL_COMPLETIONS" ] && TAG="${TAG}_gbs${GEN_BS}"
[ "$MAX_STEPS" -gt 0 ] && TAG="${TAG}_steps${MAX_STEPS}"
MODEL_TAG="$(basename "$MODEL")"
DS_TAG=""; [ "$DATASET" != math ] && DS_TAG="_${DATASET}"
# OUT="stdo_trl_runs/main_${MODEL_TAG}_${CONFIG_NAME}${DS_TAG}_s${SEED}_${TAG}"
OUT="${OUT_OVERRIDE:-stdo_trl_runs/main_${MODEL_TAG}_${CONFIG_NAME}${DS_TAG}_s${SEED}_${TAG}}"
RUN_NAME="main_${CONFIG_NAME}_s${SEED}_${TAG}"
FINAL_JSON="$OUT/final/FINAL_CHECKPOINT.json"
JOB="${SLURM_JOB_ID:-local}"

if [ -f "$FINAL_JSON" ] && python - "$FINAL_JSON" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    raise SystemExit(0 if json.load(f).get("checkpoint_is_final_step") else 1)
PY
then
    echo "Run already finished: $FINAL_JSON"
    exit 0
fi
mkdir -p "$OUT"

python - <<PY
import accelerate, torch, transformers, trl
print("torch", torch.__version__, "transformers", transformers.__version__,
      "accelerate", accelerate.__version__, "trl", trl.__version__)
PY
python - "$CFG" "$NUM_ITERATIONS" "$REUSE_CORRECTION" <<'PY'
import sys
from stdo.configs.base import STDOConfig
cfg = STDOConfig.from_json_file(sys.argv[1])
print("Loaded method config:", repr(cfg))
print("Launch protocol:", {"num_iterations": int(sys.argv[2]), "reuse_correction": sys.argv[3]})
PY
pip freeze 2>/dev/null | grep -i -E '^(trl|transformers|accelerate|torch|vllm|math[-_]verify|datasets)==' \
    > "$OUT/requirements.lock" || true

cat <<EOF
============================================================
Job/host:             $JOB / $(hostname)
Config/method:        $CFG / $METHOD
Model/dataset:        $MODEL / $DATASET:$DATASET_SPLIT
Seed/data seed:       $SEED / $DATA_SEED
GPUs/per-device:      $NGPU / $PER_DEVICE
Grad accumulation:    $GRAD_ACCUM_STEPS
Global completions:   $GLOBAL_COMPLETIONS
Generations/prompt:   $NUM_GENERATIONS
Generation batch:     $GEN_BS
Iterations/reuse:     $NUM_ITERATIONS / $REUSE_CORRECTION
Controller KL/update: $CONTROLLER_KL_MODE / $CONTROLLER_CADENCE
LR/steps:             $LR / $MAX_STEPS
Diagnostics/vLLM:     $DISABLE_DIAG / $USE_VLLM
Output:                $OUT
============================================================
EOF

GPU_LOGGER=""
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu \
        --format=csv,nounits -l 60 > "logs/gpu_${CONFIG_NAME}_s${SEED}_${JOB}.csv" &
    GPU_LOGGER=$!
fi
TRAIN_PID=""
cleanup() {
    if [ -n "$GPU_LOGGER" ]; then kill "$GPU_LOGGER" 2>/dev/null || true; wait "$GPU_LOGGER" 2>/dev/null || true; fi
}
forward_term() {
    echo "Forwarding termination signal to training process" >&2
    [ -n "$TRAIN_PID" ] && kill -TERM "$TRAIN_PID" 2>/dev/null || true
}
trap cleanup EXIT
trap forward_term INT TERM

RESUBMITTED=0
resubmit() {
    echo "[USR1] time limit approaching at $(date)"
    if [ "$AUTO_RESUBMIT" = 1 ] && [ "$RESUBMITTED" -eq 0 ]; then
        RESUBMITTED=1
        export CONFIG_NAME CONFIG_DIR SEED DATA_SEED NGPU MODEL DATASET DATASET_SPLIT
        export DIFFICULTY_LEVEL LR MAX_SAMPLES MAX_COMPLETION NUM_GENERATIONS
        export GLOBAL_COMPLETIONS GRAD_ACCUM_STEPS GEN_BS NUM_ITERATIONS
        export REUSE_CORRECTION CONTROLLER_KL_MODE CONTROLLER_CADENCE MAX_STEPS
        export NUM_EPOCHS SAVE_STEPS LOGGING_STEPS USE_VLLM VLLM_MODE VLLM_UTIL
        export VLLM_MAXLEN DISABLE_DIAG AUTO_RESUBMIT RESUBMIT_TIME
        export RUN_TAG="$RUN_TAG_RAW"
        NEXT="$(sbatch --parsable --dependency="afterany:${JOB}" --gres="gpu:${NGPU}" \
            --time="$RESUBMIT_TIME" --export=ALL scripts/run_main.sh)"
        echo "[USR1] continuation submitted: $NEXT"
    else
        echo "[USR1] no resubmit (AUTO_RESUBMIT=$AUTO_RESUBMIT, already=$RESUBMITTED)"
    fi
}
trap resubmit USR1

DATA_ARGS=(--dataset_type "$DATASET" --dataset_split "$DATASET_SPLIT" --max_samples "$MAX_SAMPLES")
[ "$DATASET" = math ] && DATA_ARGS+=(--difficulty_level "$DIFFICULTY_LEVEL")
VLLM_ARGS=()
if [ "$USE_VLLM" = 1 ]; then
    VLLM_ARGS=(--use_vllm --vllm_mode "$VLLM_MODE" --vllm_gpu_memory_utilization "$VLLM_UTIL")
    [ -n "$VLLM_MAXLEN" ] && VLLM_ARGS+=(--vllm_max_model_length "$VLLM_MAXLEN")
fi
DIAG_ARGS=(); [ "$DISABLE_DIAG" = 1 ] && DIAG_ARGS=(--disable_diagnostics)
LEGACY_ARGS=(
    --model_dtype "${MODEL_DTYPE:-float32}"
    --temperature "${TEMPERATURE:-1.0}"
    --top_p "${TOP_P:-1.0}"
    --top_k "${TOP_K:-50}"
    --lr_scheduler "${LR_SCHEDULER:-cosine}"
    --warmup_ratio "${WARMUP_RATIO:-0.03}"
    --weight_decay "${WEIGHT_DECAY:-0.01}"
    --prompt_style "${PROMPT_STYLE:-legacy}"
    --vllm_is_mode "${VLLM_IS:-off}"   # [stdo-patch:runmain-args]
    --vllm_is_cap  "${VLLM_IS_CAP:-2.0}"
    --vllm_is_mask "${VLLM_IS_MASK:-0.5}"
)
[ "${LEGACY_COMPAT:-1}" = 1 ] && LEGACY_ARGS+=(--legacy_compat)
# [stdo-patch:runmain-knobs]
[ "${FP32_COMPUTE:-0}" = 1 ] && LEGACY_ARGS+=(--fp32_compute)
[ -n "${CONTROLLER_MODE:-}" ] && LEGACY_ARGS+=(--controller_mode "$CONTROLLER_MODE")
[ -n "${OUTLIER_TAU:-}" ] && LEGACY_ARGS+=(--outlier_tau "$OUTLIER_TAU")
[ -n "${OUTLIER_SCALE:-}" ] && LEGACY_ARGS+=(--outlier_scale "$OUTLIER_SCALE")
[ "${GUARD:-0}" = 1 ] && LEGACY_ARGS+=(--guard)

TRAIN_ARGS=(
    --config "$CFG"
    --model_name "$MODEL"
    "${DATA_ARGS[@]}"
    --per_device_train_batch_size "$PER_DEVICE"
    --gradient_accumulation_steps "$GRAD_ACCUM_STEPS"
    --num_generations "$NUM_GENERATIONS"
    --generation_batch_size "$GEN_BS"
    --num_iterations "$NUM_ITERATIONS"
    --reuse_correction "$REUSE_CORRECTION"
    --controller_kl_mode "$CONTROLLER_KL_MODE"
    --controller_cadence "$CONTROLLER_CADENCE"
    --max_completion_length "$MAX_COMPLETION"
    --learning_rate "$LR"
    --num_train_epochs "$NUM_EPOCHS"
    --max_steps "$MAX_STEPS"
    --seed "$SEED"
    --data_seed "$DATA_SEED"
    --save_steps "$SAVE_STEPS"
    --logging_steps "$LOGGING_STEPS"
    --resume_from_checkpoint "${RESUME_CHECKPOINT:-auto}"
    --output_dir "$OUT"
    --run_name "$RUN_NAME"
    "${VLLM_ARGS[@]}"
    "${DIAG_ARGS[@]}"
    "${LEGACY_ARGS[@]}"
)

accelerate launch \
    --config_file "$ACCEL_CFG" \
    --num_processes "$NGPU" \
    --mixed_precision "${MIXED_PRECISION:-bf16}" \
    --main_process_port $((29500 + RANDOM % 2000)) \
    -m stdo_trl.scripts.train_stdo "${TRAIN_ARGS[@]}" &
TRAIN_PID=$!

set +e
CODE=0
while kill -0 "$TRAIN_PID" 2>/dev/null; do
    wait "$TRAIN_PID"
    RC=$?
    if kill -0 "$TRAIN_PID" 2>/dev/null; then continue; fi
    CODE=$RC
    break
done
set -e
TRAIN_PID=""
echo "Training exited with code $CODE at $(date)"

python - "$OUT" <<'PY'
import json, os, sys
p = os.path.join(sys.argv[1], "run_summary.json")
if not os.path.exists(p):
    print("No run_summary.json (training may not have completed).")
    raise SystemExit
s = json.load(open(p, encoding="utf-8"))
for k in ("logged_steps", "wallclock_seconds", "mean_step_compute_time",
          "mean_generate_time", "peak_cuda_mem_gb", "grad_norm_max",
          "collapse_count", "final_reward", "final_curvature", "final_kl_seq"):
    print(f"{k:26s}: {s.get(k)}")
PY
if [ "$CODE" -eq 0 ] && [ -f "$FINAL_JSON" ]; then cat "$FINAL_JSON"; fi
exit "$CODE"
