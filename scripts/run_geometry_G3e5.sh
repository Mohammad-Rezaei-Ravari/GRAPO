#!/bin/bash
# Geometry experiment G3e5: fixed c=4.5, lr 3e-5, 400 steps; arms linear / tanh / softsign / arctan.
# Uses scripts/submit_revision.sh (same configs and launcher). DRY-RUN by default.
#
#   STAGE=1 bash scripts/run_geometry_G3e5.sh              # plan stage 1 (pilot, seeds 42-44, 12 runs)
#   STAGE=1 SUBMIT=1 bash scripts/run_geometry_G3e5.sh     # submit stage 1
#   STAGE=2 SUBMIT=1 bash scripts/run_geometry_G3e5.sh     # stage 2 (confirmation, NEW seeds 45-49, 20 runs)
#   SEEDS="42 43 44" ...                                    # explicit override
# Without STAGE all seeds 42-49 are planned (32 runs).  About 1 h per run (2 GPUs); ~27 GB checkpoint per run at SAVE_STEPS=400.
set -Eeuo pipefail
cd "${PROJECT_DIR:-/data/cat/ws/more570g-grapo/grapo_project}"
[ -f scripts/submit_revision.sh ] || { echo "scripts/submit_revision.sh not found" >&2; exit 2; }

case "${STAGE:-}" in
  1)  SEEDS_DEFAULT="42 43 44" ;;
  2)  SEEDS_DEFAULT="45 46 47 48 49" ;;
  "") SEEDS_DEFAULT="42 43 44 45 46 47 48 49" ;;
  *)  echo "STAGE must be 1, 2 or empty" >&2; exit 2 ;;
esac
export LR="${LR:-3e-5}" MAX_STEPS=400 SAVE_STEPS=400 TAG_SUFFIX="${TAG_SUFFIX:-G3e5}" MU=1
export CHAINS="${CHAINS:-8}"
export SUBMIT="${SUBMIT:-0}"
export STAGES="fix geom"
export CFG_SEL="grapo_sat_fixed_c4p5 grapo_sat_fixed_c4p5_linear grapo_sat_fixed_c4p5_softsign grapo_sat_fixed_c4p5_arctan"
export SEEDS="${SEEDS:-$SEEDS_DEFAULT}"

echo "G3e5 stage='${STAGE:-all}': LR=$LR MAX_STEPS=$MAX_STEPS TAG_SUFFIX=$TAG_SUFFIX SEEDS=[$SEEDS] CHAINS=$CHAINS SUBMIT=$SUBMIT"
echo "expected tags: ctrlF_fix_${TAG_SUFFIX} (tanh) and ctrlF_geom_${TAG_SUFFIX} (linear, softsign, arctan)"
bash scripts/submit_revision.sh
