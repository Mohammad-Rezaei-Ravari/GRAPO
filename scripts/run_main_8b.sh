#!/bin/bash
#SBATCH --job-name=grapo_8b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=360G
#SBATCH --time=20:00:00
#SBATCH --licenses=cat
#SBATCH --signal=B:USR1@900
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -uo pipefail

# ─────────────────────── Usage ───────────────────────
# Pilot:
# sbatch --time=02:00:00 \
#   --export=ALL,CONFIG_NAME=grapo_sat,MAX_STEPS=10 \
#   scripts/run_main_8b.sh
#
# Full run:
# sbatch --time=36:00:00 \
#   --export=ALL,CONFIG_NAME=grapo_sat,SEED=42,AUTO_RESUBMIT=1 \
#   scripts/run_main_8b.sh
#
# Do NOT put a Hugging Face token in this script.
# The gated model must be downloaded to HF_HOME before submitting this job.

# ─────────────────────── Parameters ───────────────────────
CONFIG_NAME="${CONFIG_NAME:?set CONFIG_NAME, e.g. grapo_sat}"
SEED="${SEED:-42}"
DATA_SEED="${DATA_SEED:-42}"

MODEL="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
DATASET="${DATASET:-math}"
DATASET_SPLIT="${DATASET_SPLIT:-train}"
DIFFICULTY_LEVEL="${DIFFICULTY_LEVEL:-5}"

NGPU="${NGPU:-4}"
LR="${LR:-1e-6}"

MAX_SAMPLES="${MAX_SAMPLES:-2000}"
MAX_COMPLETION="${MAX_COMPLETION:-2048}"
NUM_GENERATIONS="${NUM_GENERATIONS:-8}"
GLOBAL_COMPLETIONS="${GLOBAL_COMPLETIONS:-16}"

NUM_EPOCHS="${NUM_EPOCHS:-1}"
MAX_STEPS="${MAX_STEPS:--1}"

SAVE_STEPS="${SAVE_STEPS:-200}"
LOGGING_STEPS="${LOGGING_STEPS:-1}"

USE_VLLM="${USE_VLLM:-1}"
VLLM_UTIL="${VLLM_UTIL:-0.30}"
VLLM_MAXLEN="${VLLM_MAXLEN:-4096}"

AUTO_RESUBMIT="${AUTO_RESUBMIT:-0}"
RESUBMIT_TIME="${RESUBMIT_TIME:-30:00:00}"
KEEP_CHECKPOINTS="${KEEP_CHECKPOINTS:-0}"
CONFIG_DIR="${CONFIG_DIR:-ablation_configs/final}"

PROJECT_DIR="/data/cat/ws/more570g-grapo/grapo_project"
VENV_DIR="/data/cat/ws/more570g-grapo/my_env"

# ─────────────────────── Validation ───────────────────────
if [ "$DATASET" != "math" ] && [ "$DATASET" != "mbpp" ]; then
  echo "Unsupported DATASET=$DATASET. Use math or mbpp."
  exit 2
fi

if [ "$NGPU" -le 0 ]; then
  echo "NGPU must be positive."
  exit 2
fi

if [ $((GLOBAL_COMPLETIONS % NGPU)) -ne 0 ]; then
  echo "GLOBAL_COMPLETIONS=$GLOBAL_COMPLETIONS must be divisible by NGPU=$NGPU."
  exit 2
fi

if [ $((GLOBAL_COMPLETIONS % NUM_GENERATIONS)) -ne 0 ]; then
  echo "GLOBAL_COMPLETIONS=$GLOBAL_COMPLETIONS must be divisible by NUM_GENERATIONS=$NUM_GENERATIONS."
  exit 2
fi

PER_DEVICE_BATCH=$((GLOBAL_COMPLETIONS / NGPU))
NUM_PROMPTS_PER_STEP=$((GLOBAL_COMPLETIONS / NUM_GENERATIONS))

if [ "$PER_DEVICE_BATCH" -le 0 ] || [ "$NUM_PROMPTS_PER_STEP" -le 0 ]; then
  echo "Invalid batch construction."
  exit 2
fi

# ─────────────────────── Environment ───────────────────────
cd "$PROJECT_DIR" || exit 2

module load release/25.06
module load CUDA/12.1
source "$VENV_DIR/bin/activate"

export PYTHONNOUSERSITE=1
export PYTHONPATH="$PROJECT_DIR:${PYTHONPATH:-}"

export HF_HOME="/data/cat/ws/more570g-grapo/huggingface"
export HF_DATASETS_CACHE="/data/cat/ws/more570g-grapo/datasets_cache"
export TRITON_CACHE_DIR="/data/cat/ws/more570g-grapo/triton_cache"

export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=WARN
export PYTHONFAULTHANDLER=1
export CUDA_VISIBLE_DEVICES
CUDA_VISIBLE_DEVICES="$(seq -s, 0 $((NGPU - 1)))"

mkdir -p logs stdo_trl_runs "$TRITON_CACHE_DIR"

JOB_ID="${SLURM_JOB_ID:-local}"
CFG="${CONFIG_DIR}/${CONFIG_NAME}.json"
MODEL_TAG="$(basename "$MODEL")"

RUN_SUFFIX=""
if [ "$MAX_STEPS" -gt 0 ]; then
  RUN_SUFFIX="_pilot${MAX_STEPS}"
fi

OUT="stdo_trl_runs/${DATASET}_${MODEL_TAG}_${CONFIG_NAME}_s${SEED}${RUN_SUFFIX}"
ACCEL_CFG="configs/accelerate_fsdp_${NGPU}gpu.yaml"

echo "=================================================="
echo "GRAPO 8B Job"
echo "=================================================="
echo "Job ID:              $JOB_ID"
echo "Host:                $(hostname)"
echo "Start:               $(date)"
echo "Model:               $MODEL"
echo "Dataset:             $DATASET / $DATASET_SPLIT"
echo "Difficulty:          $DIFFICULTY_LEVEL"
echo "Method config:       $CFG"
echo "Output directory:    $OUT"
echo "Seed / data seed:    $SEED / $DATA_SEED"
echo "GPUs:                $NGPU"
echo "Per-device batch:    $PER_DEVICE_BATCH"
echo "Generations:         $NUM_GENERATIONS"
echo "Global completions:  $GLOBAL_COMPLETIONS"
echo "Prompts per step:    $NUM_PROMPTS_PER_STEP"
echo "Learning rate:       $LR"
echo "Epochs / max steps:  $NUM_EPOCHS / $MAX_STEPS"
echo "vLLM:                $USE_VLLM"
echo "vLLM util/max len:   $VLLM_UTIL / $VLLM_MAXLEN"
echo "=================================================="

if [ -f "$OUT/final/FINAL_CHECKPOINT.json" ]; then
  echo "Run already completed: $OUT/final"
  cat "$OUT/final/FINAL_CHECKPOINT.json"
  exit 0
fi

[ -f "$ACCEL_CFG" ] || {
  echo "Missing Accelerate configuration: $ACCEL_CFG"
  exit 2
}

if [ ! -f "$CFG" ]; then
  python scripts/gen_configs.py
fi

[ -f "$CFG" ] || {
  echo "Missing method config: $CFG"
  exit 2
}

# ─────────────────────── Cache validation ───────────────────────
# این مرحله فقط وجود مدل local را بررسی می‌کند. اگر مدل cache نباشد،
# job پیش از اجرای distributed متوقف می‌شود.
python - <<PY
from huggingface_hub import snapshot_download

model = "$MODEL"
try:
    path = snapshot_download(model, local_files_only=True)
    print("Local model cache OK:", path)
except Exception as exc:
    print("MODEL NOT AVAILABLE LOCALLY:", repr(exc))
    print()
    print("On the login node, after accepting the model license:")
    print("  export HF_HOME=/data/cat/ws/more570g-grapo/huggingface")
    print("  hf auth login")
    print(f"  hf download {model}")
    raise SystemExit(3)
PY

CACHE_CODE=$?
if [ "$CACHE_CODE" -ne 0 ]; then
  exit "$CACHE_CODE"
fi

# از اینجا به بعد هیچ process ای نباید برای config/tokenizer/model به اینترنت وصل شود.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=0

python - <<PY
from stdo.configs.base import STDOConfig
cfg = STDOConfig.from_json_file("$CFG")
print("Method config:", repr(cfg))
PY

python - <<'PY'
import accelerate
import torch
import transformers
import trl
import vllm

print("torch:", torch.__version__)
print("transformers:", transformers.__version__)
print("accelerate:", accelerate.__version__)
print("trl:", trl.__version__)
print("vllm:", vllm.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CUDA count:", torch.cuda.device_count())
PY

nvidia-smi
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu \
  --format=csv,nounits -l 30 \
  > "logs/gpu_mem_${DATASET}_${MODEL_TAG}_${CONFIG_NAME}_s${SEED}_${JOB_ID}.csv" &
GPU_LOGGER_PID=$!

# ─────────────────────── Dataset arguments ───────────────────────
DATA_ARGS=(
  --dataset_type "$DATASET"
  --dataset_split "$DATASET_SPLIT"
  --max_samples "$MAX_SAMPLES"
)

if [ "$DATASET" = "math" ]; then
  DATA_ARGS+=(--difficulty_level "$DIFFICULTY_LEVEL")
fi

# ─────────────────────── vLLM arguments ───────────────────────
VLLM_ARGS=()
if [ "$USE_VLLM" = "1" ]; then
  # sleep mode عمداً فعال نیست؛ تست قبلی stale-weight mismatch نشان داد.
  VLLM_ARGS=(
    --use_vllm
    --vllm_mode colocate
    --vllm_gpu_memory_utilization "$VLLM_UTIL"
    --vllm_max_model_length "$VLLM_MAXLEN"
  )
fi

# ─────────────────────── Resume/resubmit ───────────────────────
resubmit_job() {
  echo "[USR1] Time limit approaches at $(date)"

  if [ "$AUTO_RESUBMIT" != "1" ]; then
    echo "[USR1] AUTO_RESUBMIT=0; no continuation was submitted."
    return
  fi

  NEXT_JOB=$(
    sbatch \
      --parsable \
      --dependency="afterany:${JOB_ID}" \
      --gres="gpu:${NGPU}" \
      --time="$RESUBMIT_TIME" \
      --export=ALL \
      scripts/run_main_8b.sh
  )

  echo "[USR1] Continuation job submitted: $NEXT_JOB"
}
trap resubmit_job USR1

# ─────────────────────── Training ───────────────────────
accelerate launch \
  --config_file "$ACCEL_CFG" \
  --num_processes "$NGPU" \
  --mixed_precision bf16 \
  --main_process_port $((29500 + RANDOM % 2000)) \
  -m stdo_trl.scripts.train_stdo \
  --config "$CFG" \
  --model_name "$MODEL" \
  "${DATA_ARGS[@]}" \
  --per_device_train_batch_size "$PER_DEVICE_BATCH" \
  --gradient_accumulation_steps 1 \
  --num_generations "$NUM_GENERATIONS" \
  --generation_batch_size "$GLOBAL_COMPLETIONS" \
  --max_completion_length "$MAX_COMPLETION" \
  --learning_rate "$LR" \
  --num_train_epochs "$NUM_EPOCHS" \
  --max_steps "$MAX_STEPS" \
  --seed "$SEED" \
  --data_seed "$DATA_SEED" \
  --save_steps "$SAVE_STEPS" \
  --logging_steps "$LOGGING_STEPS" \
  --resume_from_checkpoint auto \
  --output_dir "$OUT" \
  --run_name "${DATASET}_${MODEL_TAG}_${CONFIG_NAME}_s${SEED}${RUN_SUFFIX}" \
  "${VLLM_ARGS[@]}" &
TRAIN_PID=$!

CODE=0
wait "$TRAIN_PID" || CODE=$?

kill "$GPU_LOGGER_PID" 2>/dev/null || true
wait "$GPU_LOGGER_PID" 2>/dev/null || true

echo "Training finished with exit code $CODE at $(date)"

# ─────────────────────── End-of-run report ───────────────────────
python - <<PY
import json
import os

out = "$OUT"
path = os.path.join(out, "train_log.jsonl")

if not os.path.exists(path):
    print("No train_log.jsonl written.")
    raise SystemExit(0)

with open(path, encoding="utf-8") as f:
    rows = [json.loads(line) for line in f if line.strip()]

rows = [r for r in rows if "step_time" in r]
if not rows:
    print("No step-level rows in train_log.jsonl.")
    raise SystemExit(0)

body = rows[1:] or rows

def mean(key, values=body):
    found = [float(r[key]) for r in values if key in r]
    return sum(found) / len(found) if found else float("nan")

def maximum(key, values=rows):
    found = [float(r[key]) for r in values if key in r]
    return max(found) if found else float("nan")

step_time = mean("step_time")
print("==================================================")
print("END-OF-RUN REPORT")
print("==================================================")
print("Logged steps:", len(rows))
print(f"Mean step time: {step_time:.2f}s")
print(f"Mean generation time: {mean('time_generate'):.2f}s")
print(f"Estimated 1000-step runtime: {step_time * 1000 / 3600:.2f}h")
print(f"Peak torch allocated memory: {maximum('cmp_cuda_max_mem_gb'):.2f} GB")
print(f"Mean vLLM/HF abs logprob gap: {mean('cmp_vllm_logp_abs'):.6f}")
print(f"Mean vLLM k3 mismatch: {mean('cmp_vllm_k3'):.6f}")
print(f"Max gradient norm: {maximum('grad_norm'):.4f}")
print(f"Mean sequence KL: {mean('cmp_kl_seq'):.8f}")
print(f"Mean sequence length: {mean('cmp_seq_len'):.2f}")

k = max(1, len(rows) // 5)
print(f"Reward first {k} steps: {mean('reward', rows[:k]):.4f}")
print(f"Reward last  {k} steps: {mean('reward', rows[-k:]):.4f}")

for key in (
    "stdo_curvature",
    "stdo_kl",
    "stdo_signal",
    "stdo_adv_std",
    "cmp_corr_len_adv",
    "ref_ema_active",
    "adapt_beta",
    "adapt_eps",
):
    values = [r.get(key) for r in rows if key in r]
    if values:
        print(f"{key}: first={values[0]} last={values[-1]}")
PY

# فقط بعد از اجرای موفق checkpointهای میانی پاک شوند.
if [ "$CODE" -eq 0 ] && [ -f "$OUT/final/FINAL_CHECKPOINT.json" ]; then
  echo "FINAL CHECKPOINT MANIFEST: $OUT/final/FINAL_CHECKPOINT.json"
  cat "$OUT/final/FINAL_CHECKPOINT.json"

  if [ "$KEEP_CHECKPOINTS" != "1" ]; then
    FINAL_CKPT=$(python - <<PY
import json
with open("$OUT/final/FINAL_CHECKPOINT.json") as f:
    print(json.load(f)["final_checkpoint"] or "")
PY
)
    for CKPT in "$OUT"/checkpoint-*; do
      [ -d "$CKPT" ] || continue
      if [ "$CKPT" != "$FINAL_CKPT" ]; then
        rm -rf "$CKPT"
        echo "Removed old checkpoint: $CKPT"
      fi
    done
    echo "Kept final checkpoint: $FINAL_CKPT"
  fi
fi

exit "$CODE"