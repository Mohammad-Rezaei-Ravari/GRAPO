#!/usr/bin/env bash
#SBATCH --job-name=MechV1_eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=14
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --licenses=cat
#SBATCH --output=logs/MechV1_eval_%A_%a.out
#SBATCH --error=logs/MechV1_eval_%A_%a.err

set -Eeuo pipefail

PROJECT_DIR="${PROJECT_DIR:-/data/cat/ws/more570g-grapo/grapo_project}"
cd "$PROJECT_DIR"

MANIFEST="$PROJECT_DIR/analysis_out/mech_v1/eval_runs18.txt"
TASK="${SLURM_ARRAY_TASK_ID:?Run this script as a Slurm array}"

[[ "$TASK" =~ ^[0-9]+$ ]] || exit 2
[ "$TASK" -le 17 ] || exit 2

RUN_DIR="$(sed -n "$((TASK + 1))p" "$MANIFEST")"
[ -n "$RUN_DIR" ] || {
    echo "ERROR: no run for task $TASK"
    exit 2
}
[ -d "$RUN_DIR/checkpoint-400" ] || {
    echo "ERROR: checkpoint-400 missing: $RUN_DIR"
    exit 2
}

NAME="$(basename "$RUN_DIR")"
OUTPUT_DIR="$PROJECT_DIR/eval_results/mech_v1_greedy/$NAME"
EXPORT_DIR="$PROJECT_DIR/exported_models/mech_v1_greedy/$NAME"
DONE="$OUTPUT_DIR/EVAL_EXIT0.done"

mkdir -p "$OUTPUT_DIR"

if [ -f "$DONE" ]; then
    echo "SKIP: evaluation previously exited successfully: $NAME"
    cat "$DONE"
    exit 0
fi

export PROJECT_DIR RUN_DIR OUTPUT_DIR EXPORT_DIR
export BASE_MODEL="Qwen/Qwen2.5-Math-1.5B"

export DRY_RUN=0
export DATASETS=math500
export SEEDS=11
export NUM_SAMPLES=1
export PASS_K=1
export TEMPERATURE=0
export TOP_P=1
export MAX_TOKENS=2048
export MAX_MODEL_LEN=4096
export MAX_EXAMPLES=0
export USE_CHAT_TEMPLATE=0
export TRUST_REMOTE_CODE=0
export GPU_MEMORY_UTILIZATION=0.85

{
    printf 'run=%s\n' "$RUN_DIR"
    printf 'checkpoint=400\n'
    printf 'dataset=math500\n'
    printf 'temperature=0\n'
    printf 'top_p=1\n'
    printf 'num_samples=1\n'
    printf 'pass_k=1\n'
    printf 'max_tokens=2048\n'
    printf 'max_model_len=4096\n'
    printf 'max_examples=0\n'
    printf 'use_chat_template=0\n'
    printf 'eval_seed=11\n'
    printf 'slurm_job=%s\n' "${SLURM_JOB_ID:-}"
    printf 'array_task=%s\n' "$TASK"
} > "$OUTPUT_DIR/eval_protocol.txt"

echo "=================================================="
echo "Task:   $TASK"
echo "Run:    $RUN_DIR"
echo "Output: $OUTPUT_DIR"
echo "=================================================="

if bash scripts/run_eval.sh; then
    {
        printf 'evaluator_exit_code=0\n'
        printf 'finished_at=%s\n' "$(date -Is)"
        printf 'run=%s\n' "$RUN_DIR"
    } > "$DONE"
    echo "EVALUATION FINISHED: $NAME"
else
    rc=$?
    echo "EVALUATION FAILED: $NAME, exit=$rc" >&2
    exit "$rc"
fi
