#!/bin/bash
# Evaluate finished training runs with the project's own run_eval.sh (same settings as eval_results already on disk:
# datasets math500/aime24/amc23, decoding seeds 11 29 37, 16 samples, pass@{1,5,10,16}, T=0.7, top_p=0.95).
# DRY-RUN by default.   SUBMIT=1 bash scripts/submit_eval_suite.sh
# Knobs: RUN_GLOB (default: hold runs), DATASETS, EVAL_SEEDS, CHAINS (concurrent evals, 1 GPU each), TIME, FORCE=1
set -Eeuo pipefail
cd "${PROJECT_DIR:-/data/cat/ws/more570g-grapo/grapo_project}"
RUN_GLOB="${RUN_GLOB:-stdo_trl_runs/main_*_ctrlF_hold_steps1000}"
DATASETS="${DATASETS:-math500 aime24 amc23}"
EVAL_SEEDS="${EVAL_SEEDS:-11 29 37}"
CHAINS="${CHAINS:-3}"; TIME="${TIME:-02:00:00}"; BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-Math-1.5B}"
[ -f scripts/run_eval.sh ] || { echo "scripts/run_eval.sh not found"; exit 2; }
[[ "$CHAINS" =~ ^[1-9][0-9]*$ ]] || { echo "CHAINS must be a positive integer"; exit 2; }
mkdir -p logs
declare -A LAST; n=0; skip=0; bad=0
for run in $RUN_GLOB; do
  [ -d "$run" ] || continue
  name=$(basename "$run")
  man="$run/final/FINAL_CHECKPOINT.json"
  if ! { [ -f "$man" ] && grep -q '"checkpoint_is_final_step": true' "$man"; }; then echo "[not finished, skipped] $name"; bad=$((bad+1)); continue; fi
  done_all=1
  for ds in $DATASETS; do [ -f "eval_results/$name/${ds}_summary.json" ] || done_all=0; done
  if [ "$done_all" = 1 ] && [ "${FORCE:-0}" != 1 ]; then echo "[already evaluated] $name"; skip=$((skip+1)); continue; fi
  chain=$((n % CHAINS)); dep=""; [ -n "${LAST[$chain]:-}" ] && dep="--dependency=afterany:${LAST[$chain]}"
  echo "[chain $chain] eval $name  datasets=[$DATASETS] seeds=[$EVAL_SEEDS] $dep"
  if [ "${SUBMIT:-0}" = 1 ]; then
    jid=$(sbatch --parsable --time="$TIME" $dep --job-name="eval_${name: -40}" \
      --export=ALL,RUN_DIR="$run",BASE_MODEL="$BASE_MODEL",DATASETS="$DATASETS",SEEDS="$EVAL_SEEDS",NUM_SAMPLES=16,PASS_K="1 5 10 16",TEMPERATURE=0.7,TOP_P=0.95,MAX_TOKENS=2048 \
      scripts/run_eval.sh)
    LAST[$chain]="${jid%%;*}"
  else LAST[$chain]="dry$n"; fi
  n=$((n+1))
done
echo "$n evals planned/submitted, $skip already done, $bad unfinished; concurrency $CHAINS GPU(s)"
[ "${SUBMIT:-0}" = 1 ] && echo SUBMITTED || echo "(dry-run, nothing submitted)"
