#!/usr/bin/env python3
"""Audited GRAPO follow-up suite. Prepare/launch are dry by default.

This version uses scripts/run_main_8b.sh for the three 7B/8B transfer settings.
It does not modify any original project source file.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

REFERENCE = {'hashes': {'scripts/run_main.sh': 'd7ee86de5766a9c5370b30adafc4653f4d2cf3b39587e96d4e04260534d33c79', 'scripts/run_main_8b.sh': 'effc0a61406490f51c0f8912c5f692ad57f14aa180ac963ce739fda608cb1fde', 'scripts/train_signsat.py': '84d5e668d0860a76a1ff0667a9f315b2f24a94d9378553215796257cc07254a6', 'stdo/controller/reward_vector.py': '87d45176616766ae5c15c5582fd0a0721af2ad606c3681d985923379c63e45b3', 'stdo/configs/base.py': 'd0ff6bd1244fcca4d609f66e70a7b43dd79f72f34a2faa98595114853dc1418a', 'stdo_trl/losses/stdo_core.py': '5d3e5cc0dab9a87490b83a49a49ab952c6e8175def69ef35e48ce74df27558a2', 'stdo_trl/scripts/train_stdo.py': '59187030a7593119e2ce4a390d0ca1a79e926e293e214549d5fcca7cf948c9cc'}, 'configs': {'sat': {'seed': 42, 'reward_scale': 1.0, 'reward_shift': 0.0, 'num_responses': 8, 'max_new_tokens': 2048, 'grad_clip_norm': 1.0, 'logprob_min': -15.0, 'logprob_max': 0.0, 'ratio_clamp_max': 10.0, 'log_every': 10, 'method': 'STDO', 'use_kl_loss': False, 'beta_kl': 0.0, 'use_adaptive_c': True, 'use_signal_gate': True, 'use_ema_kl': False, 'use_ema_c': False, 'use_soft_ref_ema': False, 'tau_ctrl': 6.154, 'target_kl': 0.02, 'target_adv_std': 0.3, 'soft_ref_tau': 0.005, 'soft_ref_min_step': 50, 'soft_ref_stability': 0.5, 'use_tanh_gate': True, 'use_log_cosh': False, 'c_min': 1.5, 'c_max': 12.0, 'delta_c': 10.5, 'description': 'grapo_sat', '_name': 'grapo_sat', '_group': 'main', '_kind': 'main', '_priority': 'P1', '_source': 'paper', '_tags': ['paper-main'], '_provenance': ''}, 'brc': {'method': 'STDO', 'log_cosh_mode': 'brc', 'use_log_cosh': True, 'use_tanh_gate': False, 'use_kl_loss': False, 'use_adaptive_c': True, 'beta_kl': 0.0, 'target_kl': 0.02, 'use_entropy_ctrl': False, 'entropy_target': 0.5, 'entropy_error_clip': 2.0, 'epsilon_low': 0.2, 'epsilon_high': 0.28, 'tau_pos': 1.0, 'tau_neg': 1.05, 'reward_scale': 1.0, 'reward_shift': 0.0, 'num_responses': 8, 'max_new_tokens': 2048, 'num_iterations': 1, 'ratio_level': 'token', 'length_norm_power': 1.0, 'delta_anchor': 'ref', 'kl_anchor': 'ref', 'reuse_correction': 'strict', 'controller_kl_mode': 'paper_sequence', 'controller_cadence': 'optimizer_step', 'mask_truncated_completions': False, 'delta_cap': 0.0, 'ctrl_delta_cap': 0.0, 'scale_rewards': 'group', 'surrogate_family': '', 'fixed_c_value': None, 'grad_clip_norm': 1.0, 'logprob_min': -15.0, 'logprob_max': 0.0, 'ratio_clamp_max': 10.0, 'use_signal_gate': True, 'target_adv_std': 0.3, 'use_ema_adv': False, 'use_ema_kl': False, 'use_ema_c': False, 'beta_kl_ema': 0.95, 'beta_v': 0.99, 'delta_c': 2.85, 'c_min': 1.15, 'c_max': 4.0, 'u_c_init': -1.0000000000000002, 'stdo_epsilon': 0.01, 'tau_ctrl': 6.154, 'controller_error_clip': 10.0, 'controller_state_clip': 20.0, 'use_soft_ref_ema': False, 'soft_ref_tau': 0.005, 'soft_ref_min_step': 50, 'soft_ref_stability': 0.5, 'sigma_target_prev': 0.2, 'beta_sigma': 0.02, 'rho_anchor': 0.01, 'alpha_drift': 0.01, 'mu': 1, 'beta_kl_min': 0.005, 'beta_kl_max': 0.3, 'epsilon_clip_min': 0.05, 'epsilon_clip_max': 0.3, 'epsilon_asym_ratio': 1.4, 'alpha_ctrl': 0.95, 'c_ctrl': 0.05, 'log_every': 10, 'debug_nan': False, 'log_adv_stats': True, 'log_kl_stats': True, 'log_ratio_stats': True, 'log_influence': True, 'log_curvature': True, 'description': 'BRC/vector_kl: controlled reward-vector pilot; not validated', 'legacy_compat': False, 'legacy_logprob_min': -20.0, 'controller_mode': 'standard', 'ctrl_error_clip': 2.0, 'ctrl_deadband': 0.35, 'ctrl_slew_up': 0.02, 'ctrl_slew_down': 0.2, 'ctrl_state_clip': 3.0, 'ctrl_u_safe': -3.0, 'outlier_tau': 0.0, 'outlier_scale': 0.25, 'guard_enabled': False, 'guard_delta_max': 1.0, 'guard_grad_norm': 5.0, 'guard_entropy_mult': 3.0, 'guard_baseline_steps': 50, 'guard_hold': 20, 'guard_patience': 5, 'guard_abort_steps': 0, 'vllm_is_mode': 'off', 'vllm_is_cap': 2.0, 'vllm_is_mask': 0.5}, 'eq': {'method': 'STDO', 'log_cosh_mode': 'eq', 'use_log_cosh': True, 'use_tanh_gate': False, 'use_kl_loss': False, 'use_adaptive_c': True, 'beta_kl': 0.0, 'target_kl': 0.02, 'use_entropy_ctrl': False, 'entropy_target': 0.5, 'entropy_error_clip': 2.0, 'epsilon_low': 0.2, 'epsilon_high': 0.28, 'tau_pos': 1.0, 'tau_neg': 1.05, 'reward_scale': 1.0, 'reward_shift': 0.0, 'num_responses': 8, 'max_new_tokens': 2048, 'num_iterations': 1, 'ratio_level': 'token', 'length_norm_power': 1.0, 'delta_anchor': 'ref', 'kl_anchor': 'ref', 'reuse_correction': 'strict', 'controller_kl_mode': 'paper_sequence', 'controller_cadence': 'optimizer_step', 'mask_truncated_completions': False, 'delta_cap': 0.0, 'ctrl_delta_cap': 0.0, 'scale_rewards': 'group', 'surrogate_family': '', 'fixed_c_value': None, 'grad_clip_norm': 1.0, 'logprob_min': -15.0, 'logprob_max': 0.0, 'ratio_clamp_max': 10.0, 'use_signal_gate': True, 'target_adv_std': 0.3, 'use_ema_adv': False, 'use_ema_kl': False, 'use_ema_c': False, 'beta_kl_ema': 0.95, 'beta_v': 0.99, 'delta_c': 2.85, 'c_min': 1.15, 'c_max': 4.0, 'u_c_init': -1.0000000000000002, 'stdo_epsilon': 0.01, 'tau_ctrl': 6.154, 'controller_error_clip': 10.0, 'controller_state_clip': 20.0, 'use_soft_ref_ema': False, 'soft_ref_tau': 0.005, 'soft_ref_min_step': 50, 'soft_ref_stability': 0.5, 'sigma_target_prev': 0.2, 'beta_sigma': 0.02, 'rho_anchor': 0.01, 'alpha_drift': 0.01, 'mu': 1, 'beta_kl_min': 0.005, 'beta_kl_max': 0.3, 'epsilon_clip_min': 0.05, 'epsilon_clip_max': 0.3, 'epsilon_asym_ratio': 1.4, 'alpha_ctrl': 0.95, 'c_ctrl': 0.05, 'log_every': 10, 'debug_nan': False, 'log_adv_stats': True, 'log_kl_stats': True, 'log_ratio_stats': True, 'log_influence': True, 'log_curvature': True, 'description': 'EQ/vector_kl: controlled reward-vector pilot; not validated', 'legacy_compat': False, 'legacy_logprob_min': -20.0, 'controller_mode': 'standard', 'ctrl_error_clip': 2.0, 'ctrl_deadband': 0.35, 'ctrl_slew_up': 0.02, 'ctrl_slew_down': 0.2, 'ctrl_state_clip': 3.0, 'ctrl_u_safe': -3.0, 'outlier_tau': 0.0, 'outlier_scale': 0.25, 'guard_enabled': False, 'guard_delta_max': 1.0, 'guard_grad_norm': 5.0, 'guard_entropy_mult': 3.0, 'guard_baseline_steps': 50, 'guard_hold': 20, 'guard_patience': 5, 'guard_abort_steps': 0, 'vllm_is_mode': 'off', 'vllm_is_cap': 2.0, 'vllm_is_mask': 0.5}, 'dapo': {'seed': 42, 'reward_scale': 1.0, 'reward_shift': 0.0, 'num_responses': 8, 'max_new_tokens': 2048, 'grad_clip_norm': 1.0, 'logprob_min': -15.0, 'logprob_max': 0.0, 'ratio_clamp_max': 10.0, 'log_every': 10, 'method': 'DAPO', 'use_kl_loss': False, 'beta_kl': 0.0, 'use_tanh_gate': False, 'use_log_cosh': False, 'use_adaptive_c': False, 'use_signal_gate': False, 'use_soft_ref_ema': False, 'use_ema_adv': False, 'use_ema_kl': False, 'use_ema_c': False, 'epsilon_low': 0.2, 'epsilon_high': 0.28, 'mask_truncated_completions': True, 'description': 'dapo', '_name': 'dapo', '_group': 'baseline', '_kind': 'baseline', '_priority': 'P1', '_source': 'reviewer B', '_tags': ['B-baselines'], '_provenance': 'DAPO clip-higher, no KL; TRL loss_type=dapo; NO dynamic sampling / overlong shaping. NOTE: with one update per rollout the importance ratio is 1 and the clip is inactive'}}, 'field_env': {'GRAPO_REWARD_FAST': '0.4', 'GRAPO_REWARD_SLOW': '0.05', 'GRAPO_REWARD_TOL': '0.03', 'GRAPO_REWARD_FULL': '0.12', 'GRAPO_REWARD_SCALE_FLOOR': '0.1', 'GRAPO_REWARD_SLEW': '0.05', 'GRAPO_REWARD_RECOVERY': '0.1', 'GRAPO_REWARD_WARMUP': '8', 'GRAPO_VECTOR_STRENGTH': '0.5', 'GRAPO_VECTOR_DELTA_SCALE': '0.5', 'STDO_ALLOW_ABLATION': '1', 'STDO_ENT_GATE': '0', 'STDO_ENTROPY_CTRL': '0', 'STDO_ASYM_CAP': '0', 'STDO_MIN_TOKENS': '0', 'STDO_LOSS_AGG': 'seq', 'STDO_ADV_NORM': 'all', 'STDO_CTRL_GATE': 'hold', 'STDO_CTRL_ONE_SIDED': '0', 'GRAPO_CONTROL': 'vector_kl', 'GRAPO_EXPECT_FAMILY': 'BRC', 'STDO_DELTA_CAP': '0.0', 'STDO_CTRL_DELTA_CAP': '0.0'}}

# Pin the reviewed loss revision and its new runtime dependency.
REFERENCE['hashes']['stdo_trl/losses/stdo_core.py'] = '3bc0f58e8be30361388107e3b39979a5cba28ed08e39d08498950fe9c9a5b70a'
REFERENCE['hashes']['stdo_trl/losses/token_reduction.py'] = 'a2b2faecdfd7688e6303374bedf459ba5c654a9c79e496875071789ba4a092f5'

WRAPPER = r'''import functools
import hashlib
import importlib
import inspect
import runpy
import json
import os
from pathlib import Path
import sys

plan = json.loads(Path(os.environ['GRAPO_SUITE_PLAN']).read_text())
job = json.loads(Path(os.environ['GRAPO_SUITE_JOB']).read_text())
root = Path(plan['root'])
sys.path.insert(0, str(root))
for rel, expected in plan['source_hashes'].items():
    if hashlib.sha256((root / rel).read_bytes()).hexdigest() != expected:
        raise RuntimeError('Source changed after prepare: ' + rel)
mode = job['arm']
fixed = job.get('fixed_c')

if mode.startswith(('brc', 'eq')):
    import stdo.controller.reward_vector as rv
    if fixed is not None:
        source = (root / 'stdo/controller/reward_vector.py').read_text()
        old = "if not reward_mode() and (not bool(getattr(cfg,'use_adaptive_c',False)) or getattr(cfg,'fixed_c_value',None) is not None):"
        new = "if not reward_mode() and (not bool(getattr(cfg,'use_adaptive_c',False)) or getattr(cfg,'fixed_c_value',None) is not None) and not (m == 'vector_kl' and getattr(cfg,'fixed_c_value',None) is not None and not bool(getattr(cfg,'use_adaptive_c',True))):"
        if source.count(old) != 1:
            raise RuntimeError('Fixed-runtime adapter contract changed')
        exec(compile(source.replace(old, new, 1), '<isolated-fixed-vector-kl-runtime>', 'exec'), rv.__dict__)
        print('[isolated-adapter] fixed base enabled; field formula unchanged', flush=True)
    if rv.mode() != 'vector_kl' or rv.reward_mode():
        raise RuntimeError('Expected vector_kl with reward controller off')
elif mode == 'sat_open':
    if 'GRAPO_CONTROL' in os.environ:
        raise RuntimeError('SAT requires GRAPO_CONTROL absent')
    runpy.run_path(str(Path(plan['suite_dir']) / 'train_signsat_snapshot.py'), run_name='_suite_signsat')

if mode != 'dapo':
    from stdo_trl.losses import stdo_core as core
    original = core.stdo_loss_from_trl_tensors
    sig = inspect.signature(original)

    @functools.wraps(original)
    def monitored(*args, **kwargs):
        binding = sig.bind(*args, **kwargs)
        binding.apply_defaults()
        cfg = binding.arguments['config']
        wanted = 'sequence' if mode == 'sat_seq' else 'token'
        if cfg.ratio_level != wanted:
            raise RuntimeError('Wrong ratio level: ' + str(cfg.ratio_level))
        if fixed is not None:
            if cfg.use_adaptive_c or abs(float(cfg.fixed_c_value) - fixed) > 1e-8:
                raise RuntimeError('Fixed curvature config lost')
        loss, metrics = original(*args, **kwargs)
        if mode == 'sat_open' and (metrics.get('signsat_patch_active') != 1 or any(metrics.get('signsat_alpha_' + k) != 0.75 for k in ('pos', 'neg'))):
            raise RuntimeError('SAT sym_open not active')
        if fixed is not None:
            if abs(float(metrics['stdo_curvature']) - fixed) > 2e-6:
                raise RuntimeError('Base curvature is not fixed')
            metrics['suite_fixed_base_verified'] = 1.0
        if mode.startswith(('brc', 'eq')):
            metrics['suite_vector_kl'] = 1.0
            metrics['suite_field_strength'] = float(os.environ['GRAPO_VECTOR_STRENGTH'])
        return loss, metrics

    core.stdo_loss_from_trl_tensors = monitored
    import stdo_trl.trainers.stdo_trainer as trainer_module
    trainer_module.stdo_loss_from_trl_tensors = monitored

training = importlib.import_module('stdo_trl.scripts.train_stdo')
original_dataset = training.build_dataset

def checked_dataset(args):
    from copy import copy
    dedup = job['group'] == 'long_more_data'
    source_args = args
    if dedup:
        if (args.dataset_type, args.max_samples, args.max_steps) != ('math', 2999, 1499):
            raise RuntimeError('Unexpected long_more_data protocol')
        source_args = copy(args)
        source_args.max_samples = 3000
    ds = original_dataset(source_args)
    source_rows = len(ds)
    if dedup:
        if source_rows != 3000:
            raise RuntimeError(f'Expected 3000 candidate prompts, got {source_rows}')
        seen, keep = set(), []
        for i, row in enumerate(ds):
            key = json.dumps(row['prompt'], ensure_ascii=False, sort_keys=True)
            if key not in seen:
                seen.add(key)
                keep.append(i)
        if len(keep) != 2999:
            raise RuntimeError(f'Expected exactly 2999 unique prompts, got {len(keep)}')
        ds = ds.select(keep)
    if args.dataset_type == 'math' and len(ds) != job['max_samples']:
        raise RuntimeError(f"Expected {job['max_samples']} math rows, got {len(ds)}")
    prompts = []
    for row in ds:
        if 'prompt' not in row:
            raise RuntimeError('Dataset has no prompt column')
        prompts.append(json.dumps(row['prompt'], ensure_ascii=False, sort_keys=True))
    unique = len(set(prompts))
    if args.dataset_type == 'math' and unique != len(ds):
        raise RuntimeError(f'Math dataset contains duplicate prompts: {unique}/{len(ds)}')
    info = {'rows': len(ds), 'unique_prompts': unique,
            'ordered_prompt_sha256': hashlib.sha256('\n'.join(prompts).encode()).hexdigest(),
            'data_seed': args.data_seed, 'training_seed': args.seed,
            'requested_max_samples': args.max_samples,
            'source_rows': source_rows, 'duplicates_removed': source_rows - len(ds),
            'optimizer_steps': args.max_steps,
            'note': 'Dataset uniqueness is verified; sampler coverage is not inferred from steps.'}
    if int(os.environ.get('RANK', '0')) == 0:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / 'dataset_audit.json').write_text(json.dumps(info, indent=2))
        print('[dataset-audit]', json.dumps(info), flush=True)
    return ds

training.build_dataset = checked_dataset
training.main()
'''


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def dump(p, x):
    Path(p).write_text(json.dumps(x, indent=2, ensure_ascii=False) + '\n')


def build_8b(root, suite):
    big = (root / 'scripts/run_main_8b.sh').read_text()
    small = (root / 'scripts/run_main.sh').read_text()
    def change(old, new):
        nonlocal big
        if big.count(old) != 1:
            raise RuntimeError('8B launcher contract changed: ' + old)
        big = big.replace(old, new, 1)
    change('set -uo pipefail', 'set -Eeuo pipefail')
    change('module load release/25.06', 'source /usr/share/lmod/lmod/init/bash\nmodule load release/25.06')
    change('OUT="stdo_trl_runs/${DATASET}_${MODEL_TAG}_${CONFIG_NAME}_s${SEED}${RUN_SUFFIX}"',
           'OUT="${OUT_OVERRIDE:?missing OUT_OVERRIDE}"\nRUN_NAME="${OUT##*/}"\n'
           '[[ ! -e "$OUT" ]] || { echo "Output already exists: $OUT" >&2; exit 2; }')
    change('export CUDA_VISIBLE_DEVICES\nCUDA_VISIBLE_DEVICES="$(seq -s, 0 $((NGPU - 1)))"',
           'if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then\n  export CUDA_VISIBLE_DEVICES="$(seq -s, 0 $((NGPU - 1)))"\nfi')
    begin = big.index('accelerate launch ')
    end = big.index('TRAIN_PID=$!', begin)
    args = small[small.index('LEGACY_ARGS=('):small.index('TRAIN_PID=$!')]
    args = args.replace('-m stdo_trl.scripts.train_stdo', shlex.quote(str(suite / 'train_entry.py')), 1)
    setup = 'PER_DEVICE="$PER_DEVICE_BATCH"\nDIAG_ARGS=()\nif [[ "${DISABLE_DIAG:-0}" == 1 ]]; then DIAG_ARGS+=(--disable_diagnostics); fi\n'
    big = big[:begin] + setup + args + big[end:]
    # Leave checkpoint retention to the trainer, not the historical rm loop.
    idx = big.index('  if [ "$KEEP_CHECKPOINTS" != "1" ]; then')
    return big[:idx] + 'fi\nexit "$CODE"\n'


def prepare(a):
    root = a.root.resolve()
    for rel, h in REFERENCE['hashes'].items():
        if not (root / rel).is_file() or sha(root / rel) != h:
            raise RuntimeError('Source differs from supplied audit: ' + rel)

    if not re.fullmatch('[A-Za-z0-9_-]+', a.name):
        raise RuntimeError('Invalid suite name')

    suite = root / 'analysis_out' / a.name
    if suite.exists():
        raise RuntimeError('Suite exists; use its PLAN.json, do not prepare again')
    suite.mkdir(parents=True)

    (suite / 'train_entry.py').write_text(WRAPPER)
    (suite / 'train_signsat_snapshot.py').write_bytes(
        (root / 'scripts/train_signsat.py').read_bytes()
    )

    run = (root / 'scripts/run_main.sh').read_text()
    old = '-m stdo_trl.scripts.train_stdo'
    if run.count(old) != 1 or 'OUT_OVERRIDE' not in run:
        raise RuntimeError('Small-model launcher contract changed')

    run = run.replace(old, shlex.quote(str(suite / 'train_entry.py')), 1)
    (suite / 'run_job.sh').write_text(run)
    subprocess.run(['bash', '-n', str(suite / 'run_job.sh')], check=True)

    run_8b = build_8b(root, suite)
    (suite / 'run_job_8b.sh').write_text(run_8b)
    subprocess.run(['bash', '-n', str(suite / 'run_job_8b.sh')], check=True)

    # Apply Lmod nounset fix before recording asset hashes.
    lmod_line = re.compile(
        r"^([ \t]*)(source /usr/share/lmod/lmod/init/bash(?: \|\| exit 1)?)[ \t]*$",
        re.MULTILINE,
    )
    for name in ("run_job.sh", "run_job_8b.sh"):
        launcher = suite / name
        body = launcher.read_text()
        matches = list(lmod_line.finditer(body))
        if len(matches) != 1:
            raise RuntimeError("Expected exactly one Lmod source line: " + str(launcher))
        m = matches[0]
        indent, command = m.groups()
        replacement = f"{indent}set +u\n{indent}{command}\n{indent}set -u"
        body = body[:m.start()] + replacement + body[m.end():]
        subprocess.run(["bash", "-n"], input=body, text=True, check=True)
        launcher.write_text(body)

    # Disable the Slurm early signal for this no-resubmit suite.
    launcher = suite / "run_job_8b.sh"
    body = launcher.read_text()
    body, n = re.subn(
        r"(?m)^#SBATCH[ \t]+--signal=B:USR1@900[ \t]*\n",
        "",
        body,
    )
    if n != 1:
        raise RuntimeError("Expected exactly one USR1 directive in " + str(launcher))
    subprocess.run(["bash", "-n"], input=body, text=True, check=True)
    launcher.write_text(body)

    plan = {
        'schema': 'grapo-remaining-v2',
        'root': str(root),
        'suite_dir': str(suite),
        'source_hashes': dict(REFERENCE['hashes']),
        'seeds': a.seeds,
        'transfer_seed': a.transfer_seed,
        'data_seed': 42,
        'protocol_notes': [
            'Fixed arms use top_k=50; other arms use top_k=0.',
            'SAT open retains legacy clamps from the development pilot. BRC/EQ retain legacy_compat=False.',
            'Fixed values pin BASE c, not all token curvatures. Field clamps remain unchanged.',
            'The 2999-unique-prompt/1499-step block tests data and budget jointly, not a pure data effect.',
            'Final checkpoints only; do not select a best checkpoint or hyperparameter on test.'
        ],
        'jobs': []
    }

    critical = [
        'stdo_trl/trainers/stdo_trainer.py',
        'stdo/controller/curvature_controller.py',
        'stdo_trl/data/adapters.py',
        'stdo/surrogate/log_cosh.py',
        'stdo/surrogate/tanh_gate.py'
    ]
    for rel in critical:
        if not (root / rel).is_file():
            raise RuntimeError('Missing source: ' + rel)
        plan['source_hashes'][rel] = sha(root / rel)

    for p in (root / 'stdo_trl/data').rglob('*.py'):
        plan['source_hashes'][str(p.relative_to(root))] = sha(p)

    arms = ['sat_open', 'brc_kl', 'eq_kl', 'dapo']
    if a.include_sat_seq:
        arms.insert(0, 'sat_seq')

    def add(group, model, ds, seeds, lr, steps, samples, families, fixed=None, ngpu=2):
        for seed in seeds:
            for arm in families:
                label = f"{group}_{model.split('/')[-1]}_{arm}_s{seed}"
                j = {
                    'label': label,
                    'group': group,
                    'model': model,
                    'dataset': ds,
                    'seed': seed,
                    'lr': lr,
                    'steps': steps,
                    'max_samples': samples,
                    'arm': arm,
                    'fixed_c': fixed,
                    'ngpu': ngpu,
                    'launcher': 'run_job_8b.sh' if ngpu == 4 else 'run_job.sh',
                    'walltime': '00:30:00' if steps == 4 else (
                        '06:00:00' if ngpu == 4 else (
                            '04:00:00' if group == 'long_more_data' else '03:00:00'
                        )
                    )
                }
                family = (
                    'brc' if arm.startswith('brc') else
                    'eq' if arm.startswith('eq') else
                    'dapo' if arm == 'dapo' else
                    'sat'
                )
                cfg = copy.deepcopy(REFERENCE['configs'][family])
                if family == 'sat':
                    cfg.update(
                        method='STDO',
                        ratio_level='sequence' if arm == 'sat_seq' else 'token',
                        length_norm_power=1.0,
                        num_iterations=1,
                        reuse_correction='strict',
                        surrogate_family='',
                        use_soft_ref_ema=False,
                        use_kl_loss=False,
                        beta_kl=0.0,
                        outlier_tau=0.0
                    )
                if fixed is not None:
                    cfg.update(
                        use_adaptive_c=False,
                        fixed_c_value=fixed,
                        use_ema_c=False
                    )
                directory = suite / 'jobs' / label
                directory.mkdir(parents=True)
                dump(directory / 'method.json', cfg)
                j['config'] = str(directory / 'method.json')
                j['output'] = str(root / 'stdo_trl_runs' / a.name / label)
                j['environment'] = {}

                if family in ('brc', 'eq'):
                    j['environment'] = dict(REFERENCE['field_env'])
                    j['environment']['GRAPO_EXPECT_FAMILY'] = family.upper()

                j['environment'].update(
                    STDO_GLOBAL_NORM='0',
                    STDO_SAVE_TOTAL_LIMIT='2',
                    SAT_TOKEN_C_SCALE='1.0',
                    SAT_PROBE='0',
                    SAT_RESCUE='0',
                    SAT_LINEAR='0',
                    STDO_ENT_GATE='0',
                    STDO_ENTROPY_CTRL='0',
                    STDO_ASYM_CAP='0',
                    STDO_MIN_TOKENS='0',
                    STDO_ALLOW_ABLATION='1',
                    STDO_CTRL_GATE='hold',
                    STDO_CTRL_ONE_SIDED='0',
                    STDO_DELTA_CAP='0',
                    STDO_CTRL_DELTA_CAP='0',
                    STDO_LOSS_AGG='seq',
                    STDO_ADV_NORM='all',
                    CONFIG_DIR=str(directory),
                    CONFIG_NAME='method',
                    PROJECT_DIR=str(root),
                    WS_DIR=str(root.parent),
                    VENV_DIR=str(root.parent / 'my_env'),
                    NGPU=str(ngpu),
                    MODEL=model,
                    DATASET=ds,
                    DATASET_SPLIT='train',
                    DIFFICULTY_LEVEL='5',
                    SEED=str(seed),
                    DATA_SEED='42',
                    LR=lr,
                    MAX_STEPS=str(steps),
                    MAX_SAMPLES=str(samples),
                    NUM_EPOCHS='3' if ds == 'mbpp' else '1',
                    SAVE_STEPS=str(steps) if group == 'long_more_data' else ('500' if steps >= 1000 else str(steps)),
                    LOGGING_STEPS='1',
                    NUM_GENERATIONS='8',
                    GLOBAL_COMPLETIONS='16',
                    GRAD_ACCUM_STEPS='1',
                    GEN_BS='16',
                    NUM_ITERATIONS='1',
                    REUSE_CORRECTION='strict',
                    CONTROLLER_KL_MODE='paper_sequence',
                    CONTROLLER_CADENCE='optimizer_step',
                    MAX_COMPLETION='2048',
                    USE_VLLM='1',
                    VLLM_MODE='colocate',
                    VLLM_UTIL='0.25' if ngpu == 2 else '0.30',
                    VLLM_MAXLEN='4096',
                    DISABLE_DIAG='0',
                    AUTO_RESUBMIT='0',
                    LEGACY_COMPAT='1' if family == 'sat' else '0',
                    CONTROLLER_MODE='standard' if family in ('brc', 'eq') else '',
                    GUARD='0',
                    OUTLIER_TAU='0',
                    OUTLIER_SCALE='0.25',
                    VLLM_IS='off',
                    MODEL_DTYPE='float32',
                    MIXED_PRECISION='bf16',
                    FP32_COMPUTE='0',
                    TEMPERATURE='1.0',
                    TOP_P='1.0',
                    TOP_K='50' if fixed is not None else '0',
                    LR_SCHEDULER='cosine',
                    WARMUP_RATIO='0.03',
                    WEIGHT_DECAY='0.01',
                    PROMPT_STYLE='legacy',
                    OUT_OVERRIDE=j['output'],
                    RESUME_CHECKPOINT='auto',
                    RUN_TAG=a.name,
                    SIGN_C_POS='0.75' if arm == 'sat_open' else '1',
                    SIGN_C_NEG='0.75' if arm == 'sat_open' else '1',
                    GRAPO_SUITE_PLAN=str(suite / 'PLAN.json'),
                    GRAPO_SUITE_JOB=str(directory / 'job.json')
                )
                dump(directory / 'job.json', j)
                plan['jobs'].append(j)

    small = 'Qwen/Qwen2.5-0.5B-Instruct'
    main = 'Qwen/Qwen2.5-Math-1.5B'

    add('smoke', main, 'math', [a.long_seed], '1e-5', 4, 2000,
        ['sat_open', 'brc_kl', 'eq_kl', 'dapo'])
    add('smoke_fixed', main, 'math', [a.long_seed], '3e-5', 4, 2000,
        ['brc_kl', 'eq_kl'], fixed=2.0)

    for c in (1.15, 2.0, 4.0):
        add('fixed_c' + str(c).replace('.', 'p'), main, 'math', [60],
            '3e-5', 1000, 2000, ['brc_kl', 'eq_kl'], c)

    add('small', small, 'math', [a.transfer_seed], '1e-5', 1000, 2000, arms)

    for model, ds, steps, samples in [
        ('Qwen/Qwen2.5-Math-7B', 'math', 1000, 2000),
        ('meta-llama/Llama-3.1-8B-Instruct', 'math', 1000, 2000),
        ('Qwen/Qwen2.5-7B-Instruct', 'mbpp', 561, 374)
    ]:
        add('transfer', model, ds, [a.transfer_seed], '1e-6', steps, samples,
            [arm for arm in arms if arm not in ('dapo', 'sat_seq')], ngpu=4)

    add('smoke_8b', 'Qwen/Qwen2.5-Math-7B', 'math', [a.transfer_seed], '1e-6', 4, 2000, ['sat_open', 'brc_kl'], ngpu=4)
    add('long_more_data', main, 'math', [a.long_seed], '1e-5', 1499, 2999, ['sat_open', 'brc_kl', 'eq_kl', 'dapo'])

    for j in plan['jobs']:
        accel = f"configs/accelerate_fsdp_{j['ngpu']}gpu.yaml"
        if (root / accel).is_file():
            plan['source_hashes'][accel] = sha(root / accel)
        if not (root / accel).is_file():
            raise RuntimeError('Missing Accelerate config for ' + str(j['ngpu']) + ' GPUs')

    plan['asset_hashes'] = {
        str(p): sha(p)
        for p in [
            suite / 'train_entry.py',
            suite / 'run_job.sh',
            suite / 'run_job_8b.sh',
            suite / 'train_signsat_snapshot.py'
        ]
    }
    for j in plan['jobs']:
        for p in (Path(j['config']), Path(j['config']).parent / 'job.json'):
            plan['asset_hashes'][str(p)] = sha(p)

    dump(suite / 'PLAN.json', plan)
    (suite / 'PLAN.sha256').write_text(sha(suite / 'PLAN.json'))

    print('Prepared', len(plan['jobs']), 'jobs; ZERO submitted.')
    counts = {}
    for j in plan['jobs']:
        counts[j['group']] = counts.get(j['group'], 0) + 1
    print(json.dumps(counts, indent=2))
    print('PLAN:', suite / 'PLAN.json')


def load_plan(p):
    p = p.resolve()
    plan = read(p)
    if sha(p) != (p.parent / 'PLAN.sha256').read_text().strip():
        raise RuntimeError('PLAN was edited')
    for rel, h in plan['source_hashes'].items():
        if sha(Path(plan['root']) / rel) != h:
            raise RuntimeError('Source changed: ' + rel)
    for path, h in plan['asset_hashes'].items():
        if sha(path) != h:
            raise RuntimeError('Prepared asset changed: ' + path)
    return plan


def selected(plan, a):
    return [
        j for j in plan['jobs']
        if (not a.groups or j['group'] in a.groups)
        and (not a.arms or j['arm'] in a.arms)
        and (not a.seed_filter or j['seed'] in a.seed_filter)
    ]


def launch(a):
    plan = load_plan(a.plan)
    root = Path(plan['root'])
    suite = Path(plan['suite_dir'])
    jobs = selected(plan, a)

    skipped = []
    active = []
    for job in jobs:
        existing = _newonly_prior(plan, job)
        if existing:
            skipped.append({'label': job['label'], **existing})
            print('SKIP prior equivalent:', job['label'], existing['kind'], existing['output'])
        else:
            active.append(job)

    jobs = active
    if skipped:
        dump(suite / 'NEW_ONLY_SKIP_REPORT.json', skipped)

    if not jobs:
        print('No new jobs remain for these filters; nothing submitted.')
        return

    if a.submit:
        (root / 'logs').mkdir(exist_ok=True)
        if not a.groups:
            raise RuntimeError('Choose --groups explicitly before submitting')
        if not (suite / 'CPU_TEST.json').is_file():
            raise RuntimeError('Run cpu-test first')
        if any(j['group'] not in ('smoke', 'smoke_fixed', 'smoke_8b') for j in jobs):
            for smoke in [j for j in plan['jobs'] if j['group'] in ('smoke', 'smoke_fixed') or (j['group'] == 'smoke_8b' and any(x['group'] == 'transfer' for x in jobs))]:
                prior = _newonly_prior(plan, smoke)
                out = Path((prior or {}).get('output', smoke['output']))
                final = out / 'final/FINAL_CHECKPOINT.json'
                if not final.is_file() or not read(final).get('checkpoint_is_final_step'):
                    raise RuntimeError('Complete required smoke job first: ' + smoke['label'])
                if read(final).get('checkpoint_step') != 4:
                    raise RuntimeError('Wrong smoke step')

    ledger = suite / 'SUBMISSIONS.json'
    state = read(ledger) if ledger.exists() else {'jobs': []}
    submitted = {x['label'] for x in state['jobs']}

    for j in jobs:
        out = Path(j['output'])
        if j['label'] in submitted:
            raise RuntimeError('Already submitted; inspect ledger: ' + j['label'])
        if out.exists() and any(out.iterdir()):
            raise RuntimeError('Nonempty output; no implicit resume: ' + str(out))

    slots = [None] * a.slots
    print('MODE:', 'SUBMIT' if a.submit else 'DRY RUN')

    for i, j in enumerate(jobs):
        slot = i % a.slots
        env = {
            k: v for k, v in os.environ.items()
            if not k.startswith(('GRAPO_', 'STDO_', 'SAT_', 'SIGN_', 'REVISION_'))
        }
        env.update(j['environment'])

        cmd = [
            'sbatch',
            '--parsable',
            '--chdir=' + str(root),
            '--export=ALL',
            f"--gres=gpu:{j['ngpu']}",
            '--time=' + j['walltime'],
            '--job-name=' + j['label'][:110]
        ]
        if slots[slot]:
            cmd += ['--dependency=afterok:' + slots[slot]]
        cmd += [str(suite / j['launcher'])]

        print(
            j['label'],
            'LR=' + j['lr'],
            'steps=' + str(j['steps']),
            'n=' + str(j['max_samples']),
            'walltime=' + j['walltime'],
            flush=True
        )
        if not a.submit:
            continue

        lock = suite / '.submit.lock'
        lock.mkdir(exist_ok=False)
        try:
            live = read(ledger) if ledger.exists() else {'jobs': []}
            if any(x['label'] == j['label'] for x in live['jobs']):
                raise RuntimeError('Concurrent duplicate')

            entry = {
                'label': j['label'],
                'state': 'SUBMITTING',
                'command': cmd,
                'output': j['output']
            }
            live['jobs'].append(entry)
            dump(ledger, live)

            p = subprocess.run(cmd, env=env, cwd=root, text=True, capture_output=True)
            entry.update(stdout=p.stdout, stderr=p.stderr, returncode=p.returncode)

            ids = re.findall(r'^([0-9]+)(?:;[^\s]+)?\s*$', p.stdout, re.M)
            if p.returncode or len(ids) != 1:
                entry['state'] = 'FAILED_OR_UNKNOWN'
                dump(ledger, live)
                raise RuntimeError('Submission uncertain; inspect ledger, do not retry blindly')

            entry.update(state='SUBMITTED', job_id=ids[0])
            dump(ledger, live)
            slots[slot] = ids[0]
            print(' JOB', ids[0], flush=True)
        finally:
            lock.rmdir()

    print(len(jobs), 'jobs selected. Concurrency slots apply to THIS invocation only.')


def cpu_test(a):
    import importlib.util
    import torch
    from types import SimpleNamespace

    plan = load_plan(a.plan)
    root = Path(plan['root'])
    sys.path.insert(0, str(root))
    from stdo.configs.base import STDOConfig

    source = (root / 'stdo/controller/reward_vector.py').read_text()
    old = "if not reward_mode() and (not bool(getattr(cfg,'use_adaptive_c',False)) or getattr(cfg,'fixed_c_value',None) is not None):"
    new = "if not reward_mode() and (not bool(getattr(cfg,'use_adaptive_c',False)) or getattr(cfg,'fixed_c_value',None) is not None) and not (m == 'vector_kl' and getattr(cfg,'fixed_c_value',None) is not None and not bool(getattr(cfg,'use_adaptive_c',True))):"
    if source.count(old) != 1:
        raise RuntimeError('Runtime contract changed')

    ns = {'__name__': '_isolated_rv_test'}
    exec(compile(source.replace(old, new, 1), '<fixed-runtime-test>', 'exec'), ns)

    class Dummy:
        def __init__(self, cfg):
            self.stdo_config = cfg
            self.accelerator = SimpleNamespace(register_for_checkpointing=lambda obj: None)

        def _save_checkpoint(self, model, trial):
            pass

        def _load_optimizer_and_scheduler(self, checkpoint):
            pass

    oldenv = dict(os.environ)
    results = []
    try:
        for k in list(os.environ):
            if k.startswith(('GRAPO_', 'STDO_')):
                del os.environ[k]
        os.environ.update(
            GRAPO_CONTROL='vector_kl',
            GRAPO_VECTOR_STRENGTH='0.5',
            GRAPO_VECTOR_DELTA_SCALE='0.5'
        )

        configs = {
            j['arm'] + str(j['fixed_c']): j
            for j in plan['jobs']
            if j['arm'] in ('brc_kl', 'eq_kl')
        }

        for key, j in configs.items():
            cfg = STDOConfig.from_json_file(j['config'])
            os.environ['GRAPO_EXPECT_FAMILY'] = (
                'BRC' if j['arm'] == 'brc_kl' else 'EQ'
            )
            ns['install_runtime'](Dummy(cfg))

            if j['fixed_c'] is not None:
                assert not cfg.use_adaptive_c
                assert cfg.c_bar == j['fixed_c']

            x = torch.tensor([[-2.0, -0.1, 0.0, 0.2, 2.0]], dtype=torch.float64, requires_grad=True)
            adv = torch.tensor([[0.8, -0.8, 0.0, 0.4, -0.4]], dtype=torch.float64)
            c = ns['token_curvature'](x, torch.tensor(cfg.c_bar, dtype=x.dtype), cfg)
            assert not c.requires_grad

            surrogate = ns['tensor_surrogate'](x, adv, c, cfg)
            actual = torch.autograd.grad(surrogate.sum(), x)[0]

            s = adv.abs() + cfg.stdo_epsilon
            expected = (
                adv - s * torch.tanh(c * x.detach())
                if j['arm'] == 'brc_kl'
                else adv - s * c * torch.tanh(x.detach())
            )
            torch.testing.assert_close(actual, expected, rtol=1e-8, atol=1e-8)
            assert torch.isfinite(actual).all()
            results.append({
                'arm': j['arm'],
                'fixed_base': j['fixed_c'],
                'gradient_identity': 'PASS',
                'runtime_install': 'PASS',
                'field_detached': True
            })

        x = torch.tensor([-0.5, 0.0, 0.5], dtype=torch.float64, requires_grad=True)
        c = 4.5 * 0.75
        g = torch.autograd.grad((torch.tanh(c * x) / c).sum(), x)[0]
        torch.testing.assert_close(g, 1 - torch.tanh(c * x.detach()).square())
    finally:
        os.environ.clear()
        os.environ.update(oldenv)

    dump(
        Path(plan['suite_dir']) / 'CPU_TEST.json',
        {
            'tests': results,
            'sat_scaled_derivative': 'PASS',
            'scope': 'CPU runtime-adapter/config/derivative checks; not a distributed training validation.'
        }
    )
    print('CPU checks passed for', len(results), 'BRC/EQ configurations and SAT derivative. GPU smoke still required.')


def _newonly_signature(job):
    config = read(job['config'])
    config = {
        k: v for k, v in config.items()
        if not k.startswith('_') and k not in ('description', 'seed')
    }
    env = job['environment']
    excluded = {'GRAPO_SUITE_PLAN', 'GRAPO_SUITE_JOB', 'STDO_ROLLOUT_LOG_PROB'}
    keys = {
        'MODEL', 'DATASET', 'DATASET_SPLIT', 'DIFFICULTY_LEVEL', 'SEED', 'DATA_SEED',
        'LR', 'MAX_STEPS', 'MAX_SAMPLES', 'NUM_EPOCHS', 'NUM_GENERATIONS',
        'GLOBAL_COMPLETIONS', 'GRAD_ACCUM_STEPS', 'GEN_BS', 'NUM_ITERATIONS',
        'REUSE_CORRECTION', 'CONTROLLER_KL_MODE', 'CONTROLLER_CADENCE',
        'MAX_COMPLETION', 'LEGACY_COMPAT', 'CONTROLLER_MODE', 'GUARD',
        'OUTLIER_TAU', 'OUTLIER_SCALE', 'VLLM_IS', 'MODEL_DTYPE',
        'MIXED_PRECISION', 'FP32_COMPUTE', 'TEMPERATURE', 'TOP_P', 'TOP_K',
        'LR_SCHEDULER', 'WARMUP_RATIO', 'WEIGHT_DECAY', 'PROMPT_STYLE'
    }
    settings = {
        k: str(v) for k, v in env.items()
        if k not in excluded
        and (k in keys or k.startswith(('STDO_', 'GRAPO_', 'SAT_', 'SIGN_')))
    }
    settings.pop('STDO_SAVE_TOTAL_LIMIT', None)
    return json.dumps({'config': config, 'settings': settings}, sort_keys=True)


def _newonly_prior(plan, job):
    root = Path(plan['root'])
    signature = _newonly_signature(job)
    own = Path(plan['suite_dir']).resolve()

    for path in (root / 'analysis_out').glob('*/PLAN.json'):
        if path.parent.resolve() == own:
            continue
        try:
            prior = read(path)
            if Path(prior.get('root', '')).resolve() != root.resolve():
                continue
            common = set(plan['source_hashes']) & set(prior.get('source_hashes', {}))
            if not common or any(
                plan['source_hashes'][k] != prior['source_hashes'][k]
                for k in common
            ):
                continue
            ledger = path.parent / 'SUBMISSIONS.json'
            records = read(ledger).get('jobs', []) if ledger.is_file() else []

            for previous in prior.get('jobs', []):
                if _newonly_signature(previous) != signature:
                    continue
                out = Path(previous['output'])
                final = out / 'final/FINAL_CHECKPOINT.json'

                if final.is_file() and read(final).get('checkpoint_is_final_step'):
                    return {
                        'kind': 'completed',
                        'output': str(out),
                        'plan': str(path),
                        'label': previous['label']
                    }

                record = next(
                    (r for r in records if r.get('label') == previous['label']),
                    None
                )
                # Retry only the two confirmed failed v4 four-GPU smoke jobs.
                retry_ids = {
                    "smoke_8b_Qwen2.5-Math-7B_sat_open_s42": "4636903",
                    "smoke_8b_Qwen2.5-Math-7B_brc_kl_s42": "4636904",
                }
                retry_id = retry_ids.get(job["label"])
                if (
                    own.name == "RemainingNewOnly-v5"
                    and path.parent.name == "RemainingNewOnly-v4"
                    and job["group"] == "smoke_8b"
                    and previous["label"] == job["label"]
                    and retry_id is not None
                    and record is not None
                    and str(record.get("job_id")) == retry_id
                ):
                    continue
                if record is not None:
                    return {
                        'kind': 'previous_submission_do_not_repeat',
                        'output': str(out),
                        'plan': str(path),
                        'label': previous['label'],
                        'state': record.get('state')
                    }

                if out.exists() and any(out.iterdir()):
                    return {
                        'kind': 'partial_output_do_not_repeat',
                        'output': str(out),
                        'plan': str(path),
                        'label': previous['label']
                    }
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action', required=True)

    q = sub.add_parser('prepare')
    q.add_argument('--root', type=Path, default=Path.cwd())
    q.add_argument('--name', default='RemainingNewOnly_v3')
    q.add_argument('--seeds', type=int, nargs='+', default=[60])
    q.add_argument('--transfer-seed', type=int, default=42)
    q.add_argument('--long-seed', type=int, default=60)
    q.add_argument('--include-sat-seq', action='store_true')

    q = sub.add_parser('cpu-test')
    q.add_argument('--plan', type=Path, required=True)

    q = sub.add_parser('launch')
    q.add_argument('--plan', type=Path, required=True)
    q.add_argument('--groups', nargs='+')
    q.add_argument('--arms', nargs='+')
    q.add_argument('--seed-filter', type=int, nargs='+')
    q.add_argument('--slots', type=int, default=2)
    q.add_argument('--submit', action='store_true')

    a = p.parse_args()

    if a.action == 'prepare':
        if len(set(a.seeds)) != len(a.seeds):
            p.error('Duplicate seeds')
        prepare(a)
    elif a.action == 'cpu-test':
        cpu_test(a)
    else:
        if a.slots < 1:
            p.error('slots must be positive')
        launch(a)


if __name__ == '__main__':
    try:
        main()
    except (OSError, RuntimeError, ValueError, KeyError) as e:
        raise SystemExit('STOP: ' + str(e))