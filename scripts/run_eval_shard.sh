#!/bin/bash
#SBATCH --job-name=m500_all
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=14
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH --licenses=cat
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
# mkdir -p logs
#
# One MATH-500 pass, ONE seed, ONE sampled answer per problem (+ the greedy answer that the
# evaluator always produces). Sampling uses the TRAINING temperature (1.0, top_p 1.0) so a model
# that collapsed under training sampling is measured under the same conditions.
#
#   python scripts/make_eval_plan_all.py ...                       # creates eval_plan/shard_XXX.txt
#   sbatch --array=0-K scripts/run_eval_shard.sh                   # K printed by the planner
#   sbatch --array=0 --export=ALL,MAX_EXAMPLES=20,OUT_SUFFIX=smoke scripts/run_eval_shard.sh   # smoke test

set -uo pipefail
PLAN_DIR="${PLAN_DIR:-eval_plan}"
OUT_SUFFIX="${OUT_SUFFIX:-m500all}"
SEED="${SEED:-11}"
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-1.0}"
MAX_TOKENS="${MAX_TOKENS:-2048}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
MAX_EXAMPLES="${MAX_EXAMPLES:-0}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.85}"
USE_CHAT_TEMPLATE="${USE_CHAT_TEMPLATE:-0}"

WS_DIR="${WS_DIR:-/data/cat/ws/more570g-grapo}"
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$WS_DIR/grapo_project}}"
VENV_DIR="${VENV_DIR:-$WS_DIR/my_env}"
CUDA_MODULE="${CUDA_MODULE:-CUDA/12.1}"
EXPORT_ROOT="${EXPORT_ROOT:-$WS_DIR/tmp_exports}"

cd "$PROJECT_DIR" || { echo "cannot cd $PROJECT_DIR" >&2; exit 2; }
module load release/25.06
module load "$CUDA_MODULE"
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate" || { echo "cannot activate venv" >&2; exit 2; }

export PYTHONNOUSERSITE=1
export PYTHONPATH="$PROJECT_DIR:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-$WS_DIR/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$WS_DIR/datasets_cache}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$WS_DIR/triton_cache}"
export TOKENIZERS_PARALLELISM=false
mkdir -p logs eval_results "$EXPORT_ROOT" "$TRITON_CACHE_DIR"

SHARD="$(printf '%s/shard_%03d.txt' "$PLAN_DIR" "${SLURM_ARRAY_TASK_ID:-0}")"
[ -f "$SHARD" ] || { echo "missing $SHARD" >&2; exit 2; }
echo "shard: $SHARD ($(wc -l < "$SHARD") runs)"

EXTRA=()
[ "$MAX_EXAMPLES" -gt 0 ] && EXTRA+=(--max_examples "$MAX_EXAMPLES")
[ "$USE_CHAT_TEMPLATE" = "1" ] && EXTRA+=(--use_chat_template)

fail=0
while IFS=$'\t' read -r RUN CKPT BASE STEP; do
  [ -z "$RUN" ] && continue
  OUT="eval_results/${RUN}_${OUT_SUFFIX}"
  if [ -f "$OUT/math500_summary.json" ]; then echo "SKIP (done) $RUN"; continue; fi
  EXP="$EXPORT_ROOT/${RUN}_${SLURM_JOB_ID:-0}"
  echo "=== $RUN | ckpt step $STEP | base $BASE"
  python evaluation/evaluate_reasoning.py \
    --run_dir "$CKPT" --base_model "$BASE" --export_dir "$EXP" \
    --datasets math500 --seeds "$SEED" --num_samples 1 --pass_k 1 \
    --temperature "$TEMPERATURE" --top_p "$TOP_P" \
    --max_tokens "$MAX_TOKENS" --max_model_len "$MAX_MODEL_LEN" \
    --tensor_parallel_size 1 --gpu_memory_utilization "$GPU_MEMORY_UTILIZATION" \
    --cache_dir "$HF_DATASETS_CACHE" --output_dir "$OUT" \
    ${EXTRA[@]+"${EXTRA[@]}"}
  rc=$?
  echo "exit $rc : $RUN"
  [ "$rc" -ne 0 ] && fail=$((fail+1))
  rm -rf "$EXP"      # exported HF copy is ~3 GB per run; the FSDP checkpoint stays untouched
done < "$SHARD"
echo "shard done, failures: $fail"
exit 0
