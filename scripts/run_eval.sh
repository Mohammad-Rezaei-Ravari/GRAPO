#!/bin/bash
#SBATCH --job-name=grapo_eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=14
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --licenses=cat
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# NOTE: Slurm opens logs/ BEFORE this script runs, so create it first:
#   mkdir -p logs

set -uo pipefail

# Full evaluation of a training run:
#   sbatch --export=ALL,\
#   RUN_DIR=stdo_trl_runs/math_Llama-3.1-8B-Instruct_grapo_sat_s42,\
#   BASE_MODEL=meta-llama/Llama-3.1-8B-Instruct,\
#   DATASETS="math500 aime24 aime25",\
#   SEEDS="11 29 37" \
#   scripts/run_eval.sh
#
# Dataset-only check (no export, no generation):
#   sbatch --export=ALL,DRY_RUN=1,BASE_MODEL=meta-llama/Llama-3.1-8B-Instruct,\
#   DATASETS="math500 aime24 aime25 amc23",MAX_EXAMPLES=20 \
#   scripts/run_eval.sh

DRY_RUN="${DRY_RUN:-0}"
RUN_DIR="${RUN_DIR:-}"
BASE_MODEL="${BASE_MODEL:?set BASE_MODEL}"

if [ "$DRY_RUN" != "1" ] && [ -z "$RUN_DIR" ]; then
  echo "ERROR: set RUN_DIR (or DRY_RUN=1 for a dataset-only check)" >&2
  exit 2
fi

DATASETS="${DATASETS:-math500}"
SEEDS="${SEEDS:-11 29}"
NUM_SAMPLES="${NUM_SAMPLES:-10}"
PASS_K="${PASS_K:-1 5 10}"
TEMPERATURE="${TEMPERATURE:-0.7}"
TOP_P="${TOP_P:-0.95}"
MAX_TOKENS="${MAX_TOKENS:-2048}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
MAX_EXAMPLES="${MAX_EXAMPLES:-0}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.85}"
TRUST_REMOTE_CODE="${TRUST_REMOTE_CODE:-0}"
# Training feeds a plain-string prompt (no chat template); keep it off
# unless you deliberately want a chat-template evaluation.
USE_CHAT_TEMPLATE="${USE_CHAT_TEMPLATE:-0}"

# Paths: override via environment; defaults match the current cluster.
WS_DIR="${WS_DIR:-/data/cat/ws/more570g-agpo}"
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$WS_DIR/grapo_project}}"
VENV_DIR="${VENV_DIR:-$WS_DIR/my_env}"
CUDA_MODULE="${CUDA_MODULE:-CUDA/12.1}"

cd "$PROJECT_DIR" || { echo "ERROR: cannot cd to $PROJECT_DIR" >&2; exit 2; }

unset -f module _module_raw ml 2>/dev/null || true
source /usr/share/lmod/lmod/init/bash || exit 1

module load release/25.06 || exit 1
module load "$CUDA_MODULE" || exit 1
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate" || { echo "ERROR: cannot activate $VENV_DIR" >&2; exit 2; }

export PYTHONNOUSERSITE=1
export PYTHONPATH="$PROJECT_DIR:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-$WS_DIR/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$WS_DIR/datasets_cache}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$WS_DIR/triton_cache}"
export TOKENIZERS_PARALLELISM=false
# CUDA_VISIBLE_DEVICES is set by Slurm (--gpus-per-node); do not override.

if [ "$DRY_RUN" = "1" ]; then
  RUN_NAME="dryrun_$(basename "$BASE_MODEL")"
else
  RUN_NAME="$(basename "$RUN_DIR")"
fi

EXPORT_DIR="${EXPORT_DIR:-exported_models/${RUN_NAME}}"
OUTPUT_DIR="${OUTPUT_DIR:-eval_results/${RUN_NAME}}"

mkdir -p logs "$OUTPUT_DIR" "$TRITON_CACHE_DIR"
[ "$DRY_RUN" = "1" ] || mkdir -p "$EXPORT_DIR"

# Arrays: the ${arr[@]+"${arr[@]}"} form is safe for empty arrays under
# `set -u` on bash < 4.4.
read -r -a DATASET_ARR <<< "$DATASETS"
read -r -a SEED_ARR <<< "$SEEDS"
read -r -a PASSK_ARR <<< "$PASS_K"

MODEL_ARGS=()
if [ "$DRY_RUN" = "1" ]; then
  MODEL_ARGS=(--model_path "$BASE_MODEL" --dry_run)
else
  MODEL_ARGS=(--run_dir "$RUN_DIR" --base_model "$BASE_MODEL" --export_dir "$EXPORT_DIR")
fi

EXAMPLE_ARGS=()
if [ "$MAX_EXAMPLES" -gt 0 ]; then
  EXAMPLE_ARGS=(--max_examples "$MAX_EXAMPLES")
fi

TRUST_ARGS=()
if [ "$TRUST_REMOTE_CODE" = "1" ]; then
  TRUST_ARGS=(--trust_remote_code)
fi

CHAT_ARGS=()
if [ "$USE_CHAT_TEMPLATE" = "1" ]; then
  CHAT_ARGS=(--use_chat_template)
fi

echo "=================================================="
echo "Bash:            ${BASH_VERSION}"
echo "Project dir:     $PROJECT_DIR"
echo "Dry run:         $DRY_RUN"
echo "Run directory:   ${RUN_DIR:-<none>}"
echo "Base model:      $BASE_MODEL"
echo "Datasets:        $DATASETS"
echo "Seeds:           $SEEDS"
echo "Chat template:   $USE_CHAT_TEMPLATE"
echo "Output:          $OUTPUT_DIR"
echo "=================================================="

python evaluation/evaluate_reasoning.py \
  "${MODEL_ARGS[@]}" \
  --datasets "${DATASET_ARR[@]}" \
  --seeds "${SEED_ARR[@]}" \
  --num_samples "$NUM_SAMPLES" \
  --pass_k "${PASSK_ARR[@]}" \
  --temperature "$TEMPERATURE" \
  --top_p "$TOP_P" \
  --max_tokens "$MAX_TOKENS" \
  --max_model_len "$MAX_MODEL_LEN" \
  --tensor_parallel_size 1 \
  --gpu_memory_utilization "$GPU_MEMORY_UTILIZATION" \
  --cache_dir "$HF_DATASETS_CACHE" \
  --output_dir "$OUTPUT_DIR" \
  ${EXAMPLE_ARGS[@]+"${EXAMPLE_ARGS[@]}"} \
  ${TRUST_ARGS[@]+"${TRUST_ARGS[@]}"} \
  ${CHAT_ARGS[@]+"${CHAT_ARGS[@]}"}
status=$?

echo "evaluate_reasoning.py exit code: $status"
exit "$status"