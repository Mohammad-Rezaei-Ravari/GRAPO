#!/bin/bash
# Reviewer-response runner on the FINAL protocol (Qwen2.5-Math-1.5B, MATH L5, LR 1e-5, 1000 steps).
# DRY-RUN by default.
#
#   STAGES="tau" bash scripts/submit_revision.sh                  # plan
#   SUBMIT=1 STAGES="tau" bash scripts/submit_revision.sh         # submit
#
# Stages: tau   -> controller timescale sweep (SAT and BRC, tau_ctrl = 4 and 10)
#         fix   -> fixed-curvature grid completion
#         combo -> SAT + DAPO components (token-level loss, truncation masking)
# Knobs : STAGES SEEDS CFG_SEL LR MAX_STEPS SAVE_STEPS CHAINS TIME MU TAG_SUFFIX CONFIG_DIR
set -Eeuo pipefail
cd "${PROJECT_DIR:-/data/cat/ws/more570g-grapo/grapo_project}"

SEEDS="${SEEDS:-42 43 44}"
STAGES="${STAGES:-tau}"
CHAINS="${CHAINS:-8}"
LR="${LR:-1e-5}"
MAX_STEPS="${MAX_STEPS:-1000}"
SAVE_STEPS="${SAVE_STEPS:-$MAX_STEPS}"
TIME="${TIME:-06:00:00}"
MU="${MU:-1}"
TAG_SUFFIX="${TAG_SUFFIX:-}"
CFGDIR="${CONFIG_DIR:-ablation_configs/final}"

# Never inherit STDO_* knobs from the interactive shell.
for v in $(env | grep -o '^STDO_[A-Za-z0-9_]*'); do unset "$v"; done

grep -q "hold-default-v1" stdo/controller/curvature_controller.py || {
  echo "The controller must support the hold-default-v1 gate"; exit 2; }
[[ "$CHAINS" =~ ^[1-9][0-9]*$ ]] || { echo "CHAINS must be a positive integer"; exit 2; }
[[ "$MU" =~ ^[1-9][0-9]*$ ]] || { echo "MU must be a positive integer"; exit 2; }

if [ "$MU" -eq 1 ]; then PROT="strict_mu1"; REUSE="strict"
else PROT="old_mu${MU}"; REUSE="old_anchor"; fi

mkdir -p logs

# stage | config | gate | tag | accepted tags | extra env
ARMS=(
  "optfix|grapo_sat_fixed_c4p5|hold|ctrlF_optfix|ctrlF_optfix|STDO_OPT_LOG=1 STDO_ROLLOUT_TEXT_EVERY=2"
  "opttok|grapo_sat_fixed_c4p5|hold|ctrlF_opttok|ctrlF_opttok|STDO_OPT_LOG=1 STDO_ROLLOUT_TEXT_EVERY=2 STDO_LOSS_AGG=token STDO_GLOBAL_NORM=1"
  "optdapo|dapo|auto|ctrlF_optdapo|ctrlF_optdapo|STDO_OPT_LOG=1 STDO_ROLLOUT_TEXT_EVERY=2"
  "dapo3e5|dapo|auto|ctrlF_dapo3e5|ctrlF_dapo3e5|"
  "aggtokg|grapo_sat_fixed_c4p5|hold|ctrlF_aggtokg|ctrlF_aggtokg|STDO_LOSS_AGG=token STDO_GLOBAL_NORM=1"
  # ctrlcmp-stage-v1
  "ctrlcmp|grapo_sat_fixed_c4p5|hold|ctrlF_fix|ctrlF_fix|"
  "ctrlcmp|grapo_sat_adaptive_c0_4p5|hold|ctrlA_adapt|ctrlA_adapt|"
  # P0
  "fix|grapo_sat_fixed_c4p5|auto|ctrlF_fix|ctrlF_fix|"
  "fix|grapo_sat_fixed_c6|auto|ctrlF_fix|ctrlF_fix|"
  "tau|grapo_sat_tau4|hold|ctrlF_tau4|ctrlF_tau4|"
  "tau|grapo_sat_tau10|hold|ctrlF_tau10|ctrlF_tau10|"
  "tau|grapo_brc_tau10|hold|ctrlF_tau10|ctrlF_tau10|"
  "combo|grapo_sat_dapo|hold|ctrlF_dapo|ctrlF_dapo|STDO_LOSS_AGG=token STDO_ADV_NORM=active"
  "len|grapo_sat_lennorm_sqrt|hold|ctrlF_len|ctrlF_len|STDO_ALLOW_ABLATION=1"
  "sens|grapo_sat_kappa0.005|hold|ctrlF_sens|ctrlF_sens|"
  "fix2|grapo_brc_fixed_c1.15|auto|ctrlF_fix|ctrlF_fix|"
  "base|grpo_adapt_beta_cal|auto|-|-|"
  "base|grpo_adapt_clip_cal|auto|-|-|"
  # اختیاری
  "len|grapo_sat_token_level|hold|ctrlF_len|ctrlF_len|STDO_ALLOW_ABLATION=1"
  "geom|grapo_softsign|hold|ctrlF_geom|ctrlF_geom|"
  "geom|grapo_arctan|hold|ctrlF_geom|ctrlF_geom|"
  "range|grapo_sat_range_x0.5|hold|ctrlF_range|ctrlF_range|"
  "range|grapo_sat_range_x2|hold|ctrlF_range|ctrlF_range|"
  "fix2|grapo_brc_fixed_c2|auto|ctrlF_fix|ctrlF_fix|"
  "fix2|grapo_eq_fixed_c1.15|auto|ctrlF_fix|ctrlF_fix|"
  "fix2|grapo_eq_fixed_c2|auto|ctrlF_fix|ctrlF_fix|"
  "base2|dr_grpo|auto|-|-|"
  # زمان‌سنجی کوتاه
  "timing|grpo_beta0|auto|timing|timing|DISABLE_DIAG=1"
  "timing|grpo|auto|timing|timing|DISABLE_DIAG=1"
  "geom|grapo_sat_fixed_c4p5_softsign|auto|ctrlF_geom|ctrlF_geom|"
  "geom|grapo_sat_fixed_c4p5_arctan|auto|ctrlF_geom|ctrlF_geom|"
  "geom|grapo_sat_fixed_c4p5_linear|auto|ctrlF_geom|ctrlF_geom|"
  "ent|grapo_brc|hold|entgate|entgate|STDO_ENT_GATE=1 STDO_ENT_LO=0.25 STDO_ENT_HI=0.5 STDO_ENT_ALPHA=0.1 STDO_ENT_WARMUP=0 STDO_ENT_NEG_DOWN=0.8"
  "entc|grapo_brc|hold|nogate|nogate|"
  "timing|grapo_sat|hold|timing|timing|DISABLE_DIAG=1"
)
sel() {
  case " $STAGES " in *" $1 "*) ;; *) return 1 ;; esac
  if [ -n "${CFG_SEL:-}" ]; then
    case " $CFG_SEL " in *" $2 "*) ;; *) return 1 ;; esac
  fi
  return 0
}

full_tag() {
  local t="$1"
  [ "$t" = "-" ] && t=""
  if [ -n "$TAG_SUFFIX" ]; then
    if [ -n "$t" ]; then t="${t}_${TAG_SUFFIX}"; else t="$TAG_SUFFIX"; fi
  fi
  echo "$t"
}

show_cfg() {
  python3 - "$1" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))
keys = ("tau_ctrl", "c_min", "c_max", "use_adaptive_c", "fixed_c_value",
        "use_log_cosh", "use_tanh_gate", "mask_truncated_completions", "target_kl")
print("   ", {k: c.get(k) for k in keys})
PY
}

missing=0
for a in "${ARMS[@]}"; do
  IFS='|' read -r ST CFG GATE TAG ACC EXTRA <<< "$a"
  sel "$ST" "$CFG" || continue
  if [ -f "$CFGDIR/$CFG.json" ]; then
    echo "config $CFG:"; show_cfg "$CFGDIR/$CFG.json"
  else
    echo "MISSING config: $CFGDIR/$CFG.json"; missing=1
  fi
done
[ "$missing" -eq 0 ] || exit 2

is_done() { # cfg seed accepted_tags
  local cfg="$1" s="$2" acc="$3" t d f pat
  IFS=',' read -r -a tags <<< "$acc"
  for t in "${tags[@]}"; do
    [ "$t" = "-" ] && t=""
    if [ -n "$TAG_SUFFIX" ]; then
      if [ -n "$t" ]; then t="${t}_${TAG_SUFFIX}"; else t="$TAG_SUFFIX"; fi
    fi
    if [ -n "$t" ]; then pat="stdo_trl_runs/main_*_${cfg}_s${s}_${PROT}_${t}_steps${MAX_STEPS}"
    else pat="stdo_trl_runs/main_*_${cfg}_s${s}_${PROT}_steps${MAX_STEPS}"; fi
    for d in $pat; do
      f="$d/final/FINAL_CHECKPOINT.json"
      if [ -f "$f" ] && grep -q '"checkpoint_is_final_step": true' "$f"; then return 0; fi
    done
  done
  return 1
}

declare -A LAST
n=0; skipped=0
for S in $SEEDS; do
  for a in "${ARMS[@]}"; do
    IFS='|' read -r ST CFG GATE TAG ACC EXTRA <<< "$a"
    sel "$ST" "$CFG" || continue
    if is_done "$CFG" "$S" "$ACC"; then skipped=$((skipped+1)); continue; fi
    if squeue -u "$USER" -h -o '%j' 2>/dev/null | grep -qx "R_${CFG}_s${S}"; then echo "queued/running: $CFG s$S"; skipped=$((skipped+1)); continue; fi
    RT="$(full_tag "$TAG")"
    chain=$((n % CHAINS)); dep=""
    if [ -n "${LAST[$chain]:-}" ]; then dep="--dependency=afterany:${LAST[$chain]}"; fi
    echo "[chain $chain] $ST $CFG seed=$S lr=$LR steps=$MAX_STEPS gate=$GATE tag='${RT}' extra='${EXTRA}' $dep"
    if [ "${SUBMIT:-0}" = 1 ]; then
      # shellcheck disable=SC2086
      jid=$(env CONFIG_NAME="$CFG" CONFIG_DIR="$CFGDIR" SEED="$S" DATA_SEED="$S" LR="$LR" \
            MAX_STEPS="$MAX_STEPS" SAVE_STEPS="$SAVE_STEPS" NUM_ITERATIONS="$MU" \
            REUSE_CORRECTION="$REUSE" AUTO_RESUBMIT="${AUTO_RESUBMIT:-1}" RESUBMIT_TIME="$TIME" RUN_TAG="$RT" \
            STDO_CTRL_GATE="$GATE" STDO_CTRL_ONE_SIDED=0 $EXTRA \
            sbatch --parsable --time="$TIME" --export=ALL $dep \
            --job-name="R_${CFG}_s${S}" scripts/run_main.sh)
      LAST[$chain]="${jid%%;*}"
    else
      LAST[$chain]="dry$n"
    fi
    n=$((n+1))
  done
done

echo "$n runs to launch, $skipped already finished; max concurrent = $CHAINS runs ($((CHAINS*2)) GPUs); ~$((n*27)) GB checkpoints at SAVE_STEPS=$SAVE_STEPS"
if [ "${SUBMIT:-0}" = 1 ]; then echo SUBMITTED; else echo "(dry-run, nothing submitted)"; fi
