#!/bin/bash
#SBATCH --job-name=grapo_eval_code
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=14
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --licenses=cat
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# mkdir -p logs   (Slurm opens logs/ before this script runs)
set -uo pipefail

# Base model (no training):
#   sbatch --export=ALL,BASE_MODEL=Qwen/Qwen2.5-7B-Instruct scripts/run_eval_code.sh
# Trained run:
#   sbatch --export=ALL,RUN_DIR=stdo_trl_runs/<run>,BASE_MODEL=Qwen/Qwen2.5-7B-Instruct scripts/run_eval_code.sh
# Dataset-only check (no model, no generation):
#   sbatch --export=ALL,DRY_RUN=1,BASE_MODEL=Qwen/Qwen2.5-7B-Instruct,MAX_EXAMPLES=5 scripts/run_eval_code.sh

DRY_RUN="${DRY_RUN:-0}"
RUN_DIR="${RUN_DIR:-}"
BASE_MODEL="${BASE_MODEL:?set BASE_MODEL}"

SPLIT="${SPLIT:-test}"
SEEDS="${SEEDS:-11 29 37}"
NUM_SAMPLES="${NUM_SAMPLES:-8}"
PASS_K="${PASS_K:-1 4 8}"
TEMPERATURE="${TEMPERATURE:-0.7}"
TOP_P="${TOP_P:-0.95}"
MAX_TOKENS="${MAX_TOKENS:-1024}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-2048}"
MAX_EXAMPLES="${MAX_EXAMPLES:-0}"
TIMEOUT_SEC="${TIMEOUT_SEC:-3.0}"
MEMORY_MB="${MEMORY_MB:-512}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.85}"
TRUST_REMOTE_CODE="${TRUST_REMOTE_CODE:-0}"
# Training used the plain-string prompt; keep the same for a fair base-vs-trained comparison.
USE_CHAT_TEMPLATE="${USE_CHAT_TEMPLATE:-0}"

WS_DIR="${WS_DIR:-/data/cat/ws/more570g-grapo}"
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$WS_DIR/grapo_project}}"
VENV_DIR="${VENV_DIR:-$WS_DIR/my_env}"
CUDA_MODULE="${CUDA_MODULE:-CUDA/12.1}"

cd "$PROJECT_DIR" || { echo "ERROR: cannot cd to $PROJECT_DIR" >&2; exit 2; }
module load release/25.06
module load "$CUDA_MODULE"
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate" || { echo "ERROR: cannot activate $VENV_DIR" >&2; exit 2; }

export PYTHONNOUSERSITE=1
export PYTHONPATH="$PROJECT_DIR:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-$WS_DIR/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$WS_DIR/datasets_cache}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$WS_DIR/triton_cache}"
export TOKENIZERS_PARALLELISM=false

MODEL_BASENAME="$(basename "$BASE_MODEL")"
if [ "$DRY_RUN" = "1" ]; then
  RUN_NAME="dryrun_mbpp_${MODEL_BASENAME}"
elif [ -n "$RUN_DIR" ]; then
  RUN_NAME="$(basename "$RUN_DIR")"
else
  RUN_NAME="base_mbpp_${MODEL_BASENAME}"
fi
EXPORT_DIR="${EXPORT_DIR:-exported_models/${RUN_NAME}}"
OUTPUT_DIR="${OUTPUT_DIR:-eval_results/${RUN_NAME}}"
mkdir -p logs "$OUTPUT_DIR" "$TRITON_CACHE_DIR"

read -r -a SEED_ARR <<< "$SEEDS"
read -r -a PASSK_ARR <<< "$PASS_K"

MODEL_ARGS=()
if [ "$DRY_RUN" = "1" ] || [ -z "$RUN_DIR" ]; then
  MODEL_ARGS=(--model_path "$BASE_MODEL")
  [ "$DRY_RUN" = "1" ] && MODEL_ARGS+=(--dry_run)
else
  mkdir -p "$EXPORT_DIR"
  MODEL_ARGS=(--run_dir "$RUN_DIR" --base_model "$BASE_MODEL" --export_dir "$EXPORT_DIR")
fi

EXAMPLE_ARGS=(); [ "$MAX_EXAMPLES" -gt 0 ] && EXAMPLE_ARGS=(--max_examples "$MAX_EXAMPLES")
TRUST_ARGS=();   [ "$TRUST_REMOTE_CODE" = "1" ] && TRUST_ARGS=(--trust_remote_code)
CHAT_ARGS=();    [ "$USE_CHAT_TEMPLATE" = "1" ] && CHAT_ARGS=(--use_chat_template)

echo "=================================================="
echo "Run name:      $RUN_NAME"
echo "Base model:    $BASE_MODEL"
echo "Run dir:       ${RUN_DIR:-<none: evaluating base model>}"
echo "Split/seeds:   $SPLIT / $SEEDS"
echo "Samples/pass@: $NUM_SAMPLES / $PASS_K  (T=$TEMPERATURE, top_p=$TOP_P)"
echo "Chat template: $USE_CHAT_TEMPLATE"
echo "Output:        $OUTPUT_DIR"
echo "=================================================="

python evaluation/evaluate_code.py \
  "${MODEL_ARGS[@]}" \
  --split "$SPLIT" \
  --seeds "${SEED_ARR[@]}" \
  --num_samples "$NUM_SAMPLES" \
  --pass_k "${PASSK_ARR[@]}" \
  --temperature "$TEMPERATURE" \
  --top_p "$TOP_P" \
  --max_tokens "$MAX_TOKENS" \
  --max_model_len "$MAX_MODEL_LEN" \
  --tensor_parallel_size 1 \
  --gpu_memory_utilization "$GPU_MEMORY_UTILIZATION" \
  --timeout_sec "$TIMEOUT_SEC" \
  --memory_mb "$MEMORY_MB" \
  --output_dir "$OUTPUT_DIR" \
  ${EXAMPLE_ARGS[@]+"${EXAMPLE_ARGS[@]}"} \
  ${TRUST_ARGS[@]+"${TRUST_ARGS[@]}"} \
  ${CHAT_ARGS[@]+"${CHAT_ARGS[@]}"}
status=$?
echo "evaluate_code.py exit code: $status"

if [ "$status" -eq 0 ] && [ "$DRY_RUN" != "1" ]; then
  python - "$OUTPUT_DIR/mbpp_summary.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
a = r["aggregate"]
print(f"\nMBPP {r['split']} | n={r['num_examples']} | seeds={r['seeds']}")
g = a["greedy_acc"]
print(f"greedy acc : {g['mean']:.4f}  CI95={g['ci95_bootstrap']}")
for k, v in a["pass_at_k"].items():
    print(f"pass@{k:<2}    : {v['mean']:.4f}  CI95={v['ci95_bootstrap']}  std_seeds={v['std_across_seeds']:.4f}")
print(f"truncated  : {a['truncated_fraction']['mean']:.4f}   timeout: {a['timeout_fraction']['mean']:.4f}")
PY
fi
exit "$status"