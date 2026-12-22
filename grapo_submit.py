#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Audited GRAPO training suite for Linux / Slurm.

Dependencies:
  login node: Python >= 3.9, bash, Slurm client
  numerical test: project venv with torch + project dependencies
  training: same dependencies as scripts/run_main.sh

Never deletes, overwrites, or resumes an existing training output.
"""
import argparse
import collections
import fcntl
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile


Q15 = "Qwen/Qwen2.5-Math-1.5B"
Q7 = "Qwen/Qwen2.5-Math-7B"
Q05 = "Qwen/Qwen2.5-0.5B-Instruct"
L8 = "meta-llama/Llama-3.1-8B-Instruct"

RV = "stdo/controller/reward_vector.py"
CTRL = "stdo/controller/curvature_controller.py"
CORE = "stdo_trl/losses/stdo_core.py"
TRAIN = "stdo_trl/scripts/train_stdo.py"

PREFIXES = ("GRAPO_", "STDO_", "SAT_", "SIGN_", "REVISION_")

COMMON = {
    "STDO_ALLOW_ABLATION": "1",
    "STDO_ALLOW_GEN_BS_MISMATCH": "0",
    "STDO_GLOBAL_NORM": "0",
    "STDO_LOSS_AGG": "seq",
    "STDO_ADV_NORM": "all",
    # Keep TRL's own advantage convention across all arms.
    # Do not silently rescale only the STDO arms.
    "STDO_ADV_POP_SCALE": "0",
    "STDO_PAPER_METRICS": "1",
    "STDO_SAVE_TOTAL_LIMIT": "2",
    "STDO_ENT_GATE": "0",
    "STDO_ENTROPY_CTRL": "0",
    "STDO_ASYM_CAP": "0",
    "STDO_MIN_TOKENS": "0",
    "STDO_CTRL_GATE": "auto",
    "STDO_CTRL_ONE_SIDED": "0",
    "STDO_DELTA_CAP": "0",
    "STDO_CTRL_DELTA_CAP": "0",
    "DATASET_SPLIT": "train",
    "DIFFICULTY_LEVEL": "5",
    "NUM_GENERATIONS": "8",
    "GLOBAL_COMPLETIONS": "16",
    "GEN_BS": "16",
    "GRAD_ACCUM_STEPS": "1",
    "NUM_ITERATIONS": "1",
    "NUM_EPOCHS": "1",
    "REUSE_CORRECTION": "strict",
    "CONTROLLER_KL_MODE": "paper_sequence",
    "CONTROLLER_CADENCE": "optimizer_step",
    "CONTROLLER_MODE": "standard",
    "MAX_COMPLETION": "2048",
    "USE_VLLM": "1",
    "VLLM_MODE": "colocate",
    "VLLM_MAXLEN": "4096",
    "DISABLE_DIAG": "0",
    "AUTO_RESUBMIT": "0",
    "MODEL_DTYPE": "float32",
    "MIXED_PRECISION": "bf16",
    "FP32_COMPUTE": "0",
    "TEMPERATURE": "1.0",
    "TOP_P": "1.0",
    "TOP_K": "50",
    "LR_SCHEDULER": "cosine",
    "WARMUP_RATIO": "0.03",
    "WEIGHT_DECAY": "0.01",
    "PROMPT_STYLE": "legacy",
    "LEGACY_COMPAT": "0",
    "GUARD": "0",
    "VLLM_IS": "off",
    "VLLM_IS_CAP": "2.0",
    "VLLM_IS_MASK": "0.5",
    "OUTLIER_TAU": "0",
    "OUTLIER_SCALE": "0.25",
    "LOGGING_STEPS": "1",
    # Fresh-directory guard in launcher makes auto equivalent to no checkpoint.
    "RESUME_CHECKPOINT": "auto",
    "DATA_SEED": "42",
}


def stop(msg):
    raise RuntimeError(msg)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, obj):
    """Atomic JSON replace; used for metadata, never for training checkpoints."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=p.parent, delete=False
    ) as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
        tmp = f.name
    os.replace(tmp, p)


def expect(ok, msg):
    if not ok:
        stop(msg)


def replace_once(text, old, new, desc):
    expect(text.count(old) == 1, f"Unsupported source layout: {desc}")
    return text.replace(old, new, 1)


def sub_once(text, pattern, replacement, desc):
    text, count = re.subn(pattern, lambda _: replacement, text, flags=re.M)
    expect(count == 1, f"Expected exactly one {desc}; found {count}")
    return text


def vector_arm(arm):
    return arm.startswith(("brc_", "eq_"))


def field_env(arm):
    if not vector_arm(arm):
        return {}
    return {
        "GRAPO_CONTROL": "vector_kl",
        "GRAPO_EXPECT_FAMILY": arm.split("_")[0].upper(),
        "GRAPO_VECTOR_STRENGTH": "0.5" if arm.endswith("_field") else "0",
        "GRAPO_VECTOR_DELTA_SCALE": "0.5",
        "GRAPO_SAT_FIELD_UP": "0",
    }


def method_cfg(arm, fixed=None):
    base = dict(
        method="STDO", use_kl_loss=False, beta_kl=0.0,
        use_adaptive_c=True, use_signal_gate=True,
        use_tanh_gate=True, use_log_cosh=False,
        use_ema_kl=False, use_ema_c=False, use_soft_ref_ema=False,
        ratio_level="sequence", length_norm_power=1.0,
        num_iterations=1, reuse_correction="strict",
        controller_kl_mode="paper_sequence",
        controller_cadence="optimizer_step",
        target_kl=0.02, target_adv_std=0.3, tau_ctrl=6.154,
        u_c_init=-1.0, c_min=1.5, c_max=12.0, delta_c=10.5,
        stdo_epsilon=0.01, num_responses=8, max_new_tokens=2048,
    )

    if arm in {"dapo", "grpo_kl", "grpo_nokl", "gspo", "sapo_nokl"}:
        method = {
            "dapo": "DAPO", "grpo_kl": "GRPO", "grpo_nokl": "GRPO",
            "gspo": "GSPO", "sapo_nokl": "SAPO",
        }[arm]
        # Only enable separately confirmed GSPO/SAPO configs; not scheduled here.
        return dict(
            method=method,
            use_kl_loss=(arm == "grpo_kl"),
            beta_kl=0.02 if arm == "grpo_kl" else 0.0,
            use_adaptive_c=False, use_signal_gate=False,
            use_tanh_gate=False, use_log_cosh=False,
            epsilon_low=0.2, epsilon_high=0.28 if arm == "dapo" else 0.2,
            mask_truncated_completions=(arm == "dapo"),
            num_responses=8, max_new_tokens=2048,
        )

    if arm == "sat_adapt":
        return base
    if arm == "sat_fixed_4p5":
        return dict(base, use_adaptive_c=False, fixed_c_value=4.5)
    if arm == "linear_seq":
        return dict(base, use_adaptive_c=False, fixed_c_value=1.0,
                    use_signal_gate=False, use_tanh_gate=False)

    permitted = {
        "brc_kl", "brc_kl_field", "eq_kl", "eq_kl_field",
        "brc_fixed", "eq_fixed", "brc_tau4", "brc_tau10", "brc_no_gate",
    }
    expect(arm in permitted, f"Unknown arm: {arm}")
    x = dict(base, use_tanh_gate=False, use_log_cosh=True,
             log_cosh_mode=arm.split("_")[0], ratio_level="token",
             c_min=1.15, c_max=4.0, delta_c=2.85)
    if arm.endswith("_fixed"):
        expect(fixed is not None and 1.15 <= fixed <= 4.0, "Bad fixed c")
        x.update(use_adaptive_c=False, fixed_c_value=float(fixed))
    if arm == "brc_tau4":
        x["tau_ctrl"] = 4.0
    if arm == "brc_tau10":
        x["tau_ctrl"] = 10.0
    if arm == "brc_no_gate":
        x["use_signal_gate"] = False
    return x


def matrix():
    jobs = []

    def add(group, priority, arm, seeds, *, model=Q15, gpu=2,
            lr="1e-5", steps=1000, fixed=None):
        for seed in seeds:
            tag = arm if fixed is None else f"{arm}_c{str(fixed).replace('.', 'p')}"
            jobs.append(dict(
                label=f"{group}_{tag}_s{seed}", group=group, priority=priority,
                arm=arm, seed=seed, model=model, ds="math", ngpu=gpu,
                lr=lr, steps=steps, max_samples=2000, fixed=fixed,
            ))

    s5, s3, stress = range(42, 47), range(42, 45), range(60, 63)
    add("R1", "P0", "brc_kl", s5)
    add("R2", "P0", "eq_kl", s5)
    add("R5", "P0", "linear_seq", s5)
    for arm in ("dapo", "sat_fixed_4p5", "sat_adapt",
                "grpo_kl", "grpo_nokl", "linear_seq"):
        add("R11", "P0", arm, stress, lr="3e-5")
    add("T3a", "P0", "sat_adapt", [42], model=Q05)

    add("R3", "P1", "brc_kl_field", s5)
    add("R4", "P1", "eq_kl_field", s5)
    for c in (1.15, 2.0, 4.0):
        add("R7", "P1", "brc_fixed", s3, fixed=c)
        add("R8", "P1", "eq_fixed", s3, fixed=c)
    for arm in ("brc_tau4", "brc_tau10"):
        add("R9", "P1", arm, s3)
    add("R10", "P1", "brc_no_gate", s3)
    for arm in ("dapo", "sat_adapt", "brc_kl"):
        add("T1", "P1", arm, [43, 44], model=Q7, gpu=4, lr="1e-6")
    for arm in ("grpo_kl", "dapo", "sat_adapt"):
        add("T2", "P1", arm, [43, 44], model=L8, gpu=4, lr="1e-6")

    # Descriptive group name instead of assigning an ambiguous PDF row number.
    for arm in ("sat_adapt", "brc_kl", "eq_kl"):
        add("LONG1500", "P2", arm, s3, steps=1500)

    expect(len({j["label"] for j in jobs}) == len(jobs), "Duplicate labels")
    return jobs


def snapshot(root, dst):
    """Patch the exact code supplied by the user, never the working tree."""
    for pkg in ("stdo", "stdo_trl"):
        shutil.copytree(root/pkg, dst/pkg,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"))

    def edit(rel, old, new):
        p = dst/rel
        p.write_text(replace_once(p.read_text(), old, new, rel))

    old_guard = (
        "    if not reward_mode() and (not bool(getattr(cfg,'use_adaptive_c',False)) "
        "or getattr(cfg,'fixed_c_value',None) is not None):\n"
        "        raise ValueError('KL comparison arms require adaptive c and no fixed_c_value')"
    )
    new_guard = """    if not reward_mode():
        fixed = getattr(cfg, 'fixed_c_value', None)
        adaptive = bool(getattr(cfg, 'use_adaptive_c', False))
        fixed_ok = (
            m == 'vector_kl' and actual in {'BRC', 'EQ'}
            and not adaptive and fixed is not None
            and math.isfinite(float(fixed))
            and float(cfg.c_min) <= float(fixed) <= float(cfg.c_max)
            and number('GRAPO_VECTOR_STRENGTH', 0.5) == 0.0
        )
        if fixed_ok:
            cfg.c_bar = float(fixed)
        elif not (adaptive and fixed is None):
            raise ValueError('Expected adaptive KL control or field-off fixed-c BRC/EQ')"""
    edit(RV, old_guard, new_guard)

    # In standard mode with STDO_CTRL_GATE=auto: clip the error first,
    # gate the error (not the whole state update), then clip the state.
    edit(CTRL,
         "    u_candidate = gamma * u_c + eta * error\n"
         "    u_new = u_c + signal * (u_candidate - u_c)",
         "    u_new = gamma * u_c + eta * signal * error")

    # Keep beta=1e-8 for STDO ref tensors; remove it ONLY for no-KL baselines.
    edit(TRAIN,
         "float(stdo_config.beta_kl) if stdo_config.use_kl_loss else 1e-8",
         "float(stdo_config.beta_kl) if stdo_config.use_kl_loss else 0.0")

    # Equal outer weight per valid completion across *all* ranks.
    # reduce_fn is the trainer's rank MEAN. FSDP/DDP averages gradients:
    # local numerator / mean(rank valid counts) gives the desired gradient.
    edit(CORE,
         "        policy_loss = weighted_mean(-surrogate)",
         """        if reduce_fn is None:
            policy_loss = weighted_mean(-surrogate)
        else:
            den = float(reduce_fn(float(weights.detach().sum().item())))
            policy_loss = (-surrogate * weights).sum() / max(den, 1e-12)""")

    # Empty ranks must not add a fictitious valid completion.
    edit(CORE, "            kl_weights.sum().clamp_min(1.0),",
         "            kl_weights.sum(),")
    edit(CORE, "    n = max(float(count.item()), 1.0)",
         "    n = max(float(count.item()), 1e-12)")


def make_launcher(src, dst, worker, jobfile, planfile, env):
    text = src.read_text()
    # SBATCH directives stay at the top; assignments run after them.
    exports = "\n".join(f"export {k}={shlex.quote(str(v))}" for k, v in env.items())
    init = """set -Eeuo pipefail
# Strip inherited experimental switches, including switches injected at job start.
for k in $(compgen -e); do
    case "$k" in GRAPO_*|STDO_*|SAT_*|SIGN_*|REVISION_*) unset "$k";; esac
done
"""
    text = sub_once(text, r"^set -Eeuo pipefail[ \t]*$", init + exports, "shell init")

    text = sub_once(text, r'^[ \t]*OUT="[^"\n]*"[ \t]*$',
                    'OUT="${OUT_OVERRIDE:?missing OUT_OVERRIDE}"\n'
                    'mkdir -p -- "$(dirname -- "$OUT")"\n'
                    'mkdir -- "$OUT" || { echo "Refusing existing OUT: $OUT" >&2; exit 2; }',
                    "active OUT assignment")
    text = sub_once(text, r'^[ \t]*RUN_NAME="[^"\n]*"[ \t]*$',
                    'RUN_NAME="${OUT##*/}"', "active RUN_NAME assignment")
    text = sub_once(text, r"^[ \t]*source /usr/share/lmod/lmod/init/bash(?: \|\| exit 1)?[ \t]*$",
                    "set +u\nsource /usr/share/lmod/lmod/init/bash || exit 1\nset -u",
                    "lmod initialization")

    # Use the same snapshot for launcher config preflight and training.
    text = sub_once(text, r'^export PYTHONPATH=.*$',
                    'export PYTHONPATH="${SUITE_SNAPSHOT}:$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}"',
                    "PYTHONPATH")
    call = shlex.join([str(worker), "_worker", "--plan", str(planfile),
                       "--job", str(jobfile), "--"])
    text = replace_once(text, "-m stdo_trl.scripts.train_stdo", call,
                        "accelerate Python entry point")
    dst.write_text(text)
    subprocess.run(["bash", "-n", str(dst)], check=True)


def prepare(a):
    root = a.root.resolve()
    expect(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,60}", a.name),
           "Unsafe or oversized suite name")
    suite = root/"analysis_out"/a.name
    expect(not suite.exists(), f"Suite exists: {suite}. Choose a NEW name.")
    expect(not (root/"stdo_trl_runs"/a.name).exists(),
           "Training namespace already exists; choose a NEW name.")
    jobs = select(matrix(), a)
    if a.smoke:
        for j in jobs:
            j["steps"] = 2
            j["label"] = "SMOKE_" + j["label"]
    suite.mkdir(parents=True, exist_ok=False)
    (root/"logs").mkdir(exist_ok=True)
    snap = suite/"src"
    snapshot(root, snap)
    worker = suite/"suite_worker.py"
    shutil.copyfile(Path(__file__).resolve(), worker)
    planfile = suite/"PLAN.json"
    venv = (a.venv or root.parent/"my_env").resolve()

    assets = [worker] + [p for p in snap.rglob("*") if p.is_file()]
    records = []
    for j in jobs:
        jd = suite/"jobs"/j["label"]
        jd.mkdir(parents=True)
        jp, cp, lp = jd/"job.json", jd/"method.json", jd/"run.sh"
        src = root/"scripts"/("run_main_8b.sh" if j["ngpu"] == 4 else "run_main.sh")
        acc = root/"configs"/f"accelerate_fsdp_{j['ngpu']}gpu.yaml"
        expect(acc.is_file(), f"Missing {acc}")
        write(cp, method_cfg(j["arm"], j["fixed"]))
        out = root/"stdo_trl_runs"/a.name/j["label"]
        env = dict(COMMON, **field_env(j["arm"]))
        env.update(
            PROJECT_DIR=str(root), WS_DIR=str(root.parent), VENV_DIR=str(venv),
            SUITE_SNAPSHOT=str(snap), CONFIG_DIR=str(jd), CONFIG_NAME="method",
            OUT_OVERRIDE=str(out), RUN_TAG=a.name, MODEL=j["model"], DATASET=j["ds"],
            SEED=str(j["seed"]), LR=j["lr"], MAX_STEPS=str(j["steps"]),
            MAX_SAMPLES=str(j["max_samples"]), NGPU=str(j["ngpu"]),
            SAVE_STEPS=str(min(j["steps"], 500)),
            VLLM_UTIL="0.30" if j["ngpu"] == 4 else "0.25",
        )
        # Unique Slurm name even when multiple suites have identical arm labels.
        prefix = hashlib.sha256(str(suite).encode()).hexdigest()[:10]
        j.update(config=str(cp), output=str(out), launcher=str(lp), env=env,
                 slurm_name=f"gp_{prefix}_{j['label']}",
                 walltime="07:00:00" if j["ngpu"] == 4 else "03:30:00")
        write(jp, j)
        make_launcher(src, lp, worker, jp, planfile, env)
        assets.extend([jp, cp, lp, acc])
        records.append(str(jp))

    locks = {str(p): sha(p) for p in set(assets)}
    write(planfile, dict(schema=1, root=str(root), suite=str(suite), snapshot=str(snap),
                         jobs=records, locks=locks, smoke=a.smoke))
    (suite/"PLAN.sha256").write_text(sha(planfile) + "\n")
    write(suite/"SUBMISSIONS.json", {})
    (suite/"submit.lock").touch(exist_ok=False)
    print("PLAN:", planfile)
    print("Jobs:", len(records), dict(collections.Counter(j["group"] for j in jobs)))


def load_plan(p):
    p = Path(p).resolve()
    expect(sha(p) == (p.parent/"PLAN.sha256").read_text().strip(), "PLAN changed")
    plan = read(p)
    expect(Path(plan["suite"]) == p.parent, "PLAN moved")
    for name, digest in plan["locks"].items():
        expect(Path(name).is_file() and sha(name) == digest, f"Locked asset changed: {name}")
    return plan


def select(jobs, a):
    jobs = list(jobs)
    for name, key in (("groups", "group"), ("priorities", "priority"),
                      ("arms", "arm"), ("seeds", "seed")):
        values = getattr(a, name, None)
        if values:
            missing = set(values) - {j[key] for j in jobs}
            expect(not missing, f"Unknown/unavailable {name} in selection: {missing}")
            jobs = [j for j in jobs if j[key] in values]
    expect(jobs, "Empty selection")
    return jobs


def finished(j):
    out = Path(j["output"])
    manifest = out/"final"/"FINAL_CHECKPOINT.json"
    try:
        m = read(manifest)
        ck = out/f"checkpoint-{j['steps']}"
        return (m["checkpoint_is_final_step"] is True
                and int(m["global_step"]) == int(m["checkpoint_step"]) == j["steps"]
                and Path(m["final_checkpoint"]).resolve() == ck.resolve()
                and ck.is_dir())
    except (OSError, ValueError, KeyError, TypeError):
        return False


def queue():
    # Fail closed. One query per invocation, not one per job.
    p = subprocess.run(["squeue", "--me", "-h", "-o", "%220j"], check=True,
                       text=True, stdout=subprocess.PIPE)
    return {line.strip() for line in p.stdout.splitlines() if line.strip()}


def state(j, ledger, running):
    if j["slurm_name"] in running:
        return "RUNNING_OR_PENDING"
    if finished(j):
        return "COMPLETE"
    out = Path(j["output"])
    if out.exists() or out.is_symlink():
        return "EXISTING_OUTPUT_PRESERVED"
    if j["label"] in ledger:
        return "ALREADY_RECORDED"
    return "READY"


def dispatch(a):
    plan = load_plan(a.plan)
    suite = Path(plan["suite"])
    jobs = select([read(p) for p in plan["jobs"]], a)
    live = a.action == "submit" and not a.no_submit
    slots_n = getattr(a, "slots", 0)
    expect(slots_n >= 0, "--slots must be >= 0")
    slots = [None] * slots_n
    ledger_file = suite/"SUBMISSIONS.json"
    with (suite/"submit.lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX if live else fcntl.LOCK_SH)
        ledger = read(ledger_file)
        running = queue()
        n = 0
        for j in jobs:
            label = j["label"]
            s = state(j, ledger, running)
            print(f"{s:27s} {label}", flush=True)
            if s != "READY" or a.action != "submit":
                continue
            cmd = ["sbatch", "--parsable", "--export=ALL",
                   f"--chdir={plan['root']}", f"--gres=gpu:{j['ngpu']}",
                   f"--time={j['walltime']}", f"--job-name={j['slurm_name']}"]
            if slots and slots[n % slots_n]:
                # A failed earlier run must not strand the remaining chain.
                cmd.append("--dependency=afterany:" + slots[n % slots_n])
            cmd.append(j["launcher"])
            print(" ", shlex.join(cmd), flush=True)
            if not live:
                continue

            # Record intent BEFORE sbatch. If interrupted, never guess whether
            # Slurm accepted the job and never silently submit a duplicate.
            ledger[label] = {"state": "INTENT", "cmd": cmd}
            write(ledger_file, ledger)
            env = {k: v for k, v in os.environ.items()
                   if not k.startswith(PREFIXES + ("SBATCH_",))}
            p = subprocess.run(cmd, cwd=plan["root"], env=env,
                               capture_output=True, text=True)
            m = re.fullmatch(r"(\d+)(?:;[^\s]+)?", p.stdout.strip())
            ok = p.returncode == 0 and m is not None
            jid = m.group(1) if ok else None
            ledger[label].update(state="SUBMITTED" if ok else "UNCERTAIN",
                                 job_id=jid, stdout=p.stdout, stderr=p.stderr)
            write(ledger_file, ledger)
            expect(ok, f"Uncertain submission for {label}: {p.stderr}. Inspect ledger/sacct.")
            if slots:
                slots[n % slots_n] = jid
            n += 1


def clean_experiment_env():
    for k in tuple(os.environ):
        if k.startswith(PREFIXES):
            del os.environ[k]


def check_cfg(cfg, expected):
    for k, v in expected.items():
        actual = getattr(cfg, k, None)
        if isinstance(v, float):
            ok = actual is not None and math.isclose(float(actual), v, rel_tol=1e-8,
                                                      abs_tol=1e-10)
        elif k == "method":
            ok = str(actual).upper() == v
        else:
            ok = actual == v
        expect(ok, f"Config mismatch: {k} got={actual!r} expected={v!r}")


def initialize(cfg, expected):
    """Set derived controller parameters explicitly on a fresh run."""
    if expected["method"] != "STDO":
        return
    if cfg.use_adaptive_c:
        gamma = math.exp(-1.0 / expected["tau_ctrl"])
        # base.py may implement these as derived read-only properties.
        for k, v in (("gamma_curv", gamma), ("eta_c", 1.0-gamma),
                     ("kappa", expected["target_kl"])):
            old = getattr(cfg, k, None)
            if old is None or not math.isclose(float(old), v, rel_tol=1e-7, abs_tol=1e-10):
                setattr(cfg, k, v)
            expect(math.isclose(float(getattr(cfg, k)), v, rel_tol=1e-7,
                                abs_tol=1e-10), f"Wrong derived controller value: {k}")
        cfg.u_c = -1.0
        cfg.c_bar = cfg.c_min + (cfg.c_max-cfg.c_min)/(1.0+math.exp(1.0))
        for key in ("controller_error_clip", "controller_state_clip"):
            value = getattr(cfg, key, 10.0 if key == "controller_error_clip" else 20.0)
            expect(value is not None and math.isfinite(float(value)) and float(value)>0,
                   f"Missing/invalid {key}")
    else:
        cfg.c_bar = float(expected["fixed_c_value"])


def numerical_test(cfg, arm):
    """Actual core loss AND backward vs independent short-tensor reference."""
    import copy
    import torch
    from stdo_trl.losses.stdo_core import stdo_loss_from_trl_tensors

    c = copy.deepcopy(cfg)
    c.c_bar = float(getattr(c, "fixed_c_value", None) or 2.0)
    base = c.c_bar
    ref = torch.full((2, 3), -3.0)
    delta = torch.tensor([[0.0, 1.0, 1.7], [-0.4, 0.2, 0.8]])
    cur = (ref + delta).requires_grad_()
    mask = torch.tensor([[1., 1., 0.], [1., 1., 1.]])
    adv = torch.tensor([1., -0.7])
    loss, metrics = stdo_loss_from_trl_tensors(
        current_logprobs=cur, old_logprobs=ref, reference_logprobs=ref,
        advantages=adv, completion_mask=mask, config=c, update_controller=False)
    g, = torch.autograd.grad(loss, cur)

    x = (cur.detach()-ref).requires_grad_()
    lengths = mask.sum(1)
    if vector_arm(arm):
        lam = float(os.environ["GRAPO_VECTOR_STRENGTH"])
        ct = (base/(1+lam*x.detach().abs()/0.5)).clamp(c.c_min, c.c_max)
        a = adv[:, None]
        s = a.abs()+0.01
        if arm.startswith("brc"):
            terms = a*x - s*torch.log(torch.cosh(ct*x))/ct
        else:
            terms = a*x - s*ct*torch.log(torch.cosh(x))
        want = -((terms*mask).sum(1)/lengths).mean()
        expect("rv_c_mean" in metrics, "Expected actual vector diagnostics")
    else:
        z = (x*mask).sum(1)/lengths
        obj = adv*z if arm == "linear_seq" else adv*torch.tanh(base*z)/base
        want = -obj.mean()
    gw, = torch.autograd.grad(want, x)
    torch.testing.assert_close(loss.detach(), want.detach(), rtol=3e-5, atol=2e-6)
    torch.testing.assert_close(g, gw, rtol=3e-5, atol=2e-6)


def import_snapshot(plan):
    sys.path.insert(0, plan["snapshot"])
    from stdo_trl.scripts import train_stdo as tr
    from stdo.controller import reward_vector as rv
    from stdo_trl.losses import stdo_core as core
    for mod in (tr, rv, core):
        expect(Path(mod.__file__).resolve().is_relative_to(Path(plan["snapshot"])),
               f"Imported working tree instead of snapshot: {mod.__file__}")
    return tr


def selftest(a):
    plan = load_plan(a.plan)
    tr = import_snapshot(plan)
    for arm in ("sat_adapt", "sat_fixed_4p5", "linear_seq", "brc_kl",
                "brc_kl_field", "eq_kl", "eq_kl_field", "brc_fixed", "eq_fixed"):
        clean_experiment_env()
        os.environ.update(COMMON)
        os.environ.update(field_env(arm))
        exp = method_cfg(arm, 2.0 if arm.endswith("_fixed") else None)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/"method.json"
            write(p, exp)
            cfg = tr.STDOConfig.from_json_file(str(p))
            cfg.legacy_compat = False
            cfg.controller_mode = "standard"
            check_cfg(cfg, exp)
            initialize(cfg, exp)
            numerical_test(cfg, arm)
            if cfg.use_adaptive_c:
                from stdo.controller.curvature_controller import update_curvature
                _, u = update_curvature(cfg.kappa, -1.0, cfg, signal=0.0)
                expect(math.isclose(u, -cfg.gamma_curv, abs_tol=1e-7),
                       "Controller froze instead of decaying at signal zero")
        print("PASS", arm)
    print("CPU loss/backward checks passed. This is not a distributed GPU smoke test.")


def worker(a):
    plan = load_plan(a.plan)
    jp = str(a.job.resolve())
    expect(jp in plan["jobs"], "Job not in locked plan")
    j = read(jp)
    exp = read(j["config"])
    arm = j["arm"]
    # Check effective job environment, not just values written during prepare.
    for k, v in j["env"].items():
        expect(os.environ.get(k) == v, f"Environment mismatch: {k}")
    if not vector_arm(arm):
        expect("GRAPO_CONTROL" not in os.environ, "Unexpected vector control")

    tr = import_snapshot(plan)
    rank0 = int(os.environ.get("RANK", "0")) == 0
    out = Path(j["output"])
    orig_ds, orig_cfg, orig_trainer = tr.build_dataset, tr.build_stdo_config, tr.STDOTrainer

    def audited_dataset(args):
        ds = orig_ds(args)
        expect(len(ds) == j["max_samples"],
               f"Expected {j['max_samples']} dataset rows; got {len(ds)}")
        h = hashlib.sha256()
        unique = set()
        for row in ds:
            b = json.dumps(row["prompt"], ensure_ascii=False,
                           sort_keys=True, separators=(",", ":")).encode()
            h.update(len(b).to_bytes(8, "big"))
            h.update(b)
            unique.add(hashlib.sha256(b).digest())
        if rank0:
            write(out/"dataset_audit.json",
                  dict(rows=len(ds), unique_prompts=len(unique),
                       ordered_prompt_sha256=h.hexdigest(),
                       data_seed=args.data_seed, training_seed=args.seed))
        return ds

    def audited_cfg(args):
        cfg = orig_cfg(args)
        check_cfg(cfg, exp)
        expect(not cfg.legacy_compat, "Unexpected legacy loss")
        initialize(cfg, exp)
        return cfg

    class AuditedTrainer(orig_trainer):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            cfg, ta = self.stdo_config, self.args
            check_cfg(cfg, exp)
            expect(self._effective_train_batch_size() == 16, "Effective batch != 16")
            expect(self._generation_batch_size() == 16, "Generation batch != 16")
            for k, v in dict(top_k=50, num_generations=8, max_steps=j["steps"],
                             seed=j["seed"], max_completion_length=2048,
                             max_prompt_length=1024, max_grad_norm=1.0).items():
                expect(getattr(ta, k, None) == v, f"Effective trainer arg mismatch: {k}")
            if exp["method"] == "STDO":
                expect(not cfg.use_kl_loss and not cfg.use_soft_ref_ema,
                       "Unexpected KL loss or moving reference")
                if vector_arm(arm):
                    expect(hasattr(self, "_rv_checkpoint"), "Vector hook did not install")
                numerical_test(cfg, arm)
            else:
                expect(ta.loss_type == exp["method"].lower(), "Wrong TRL baseline")
                expect(math.isclose(float(ta.beta), exp["beta_kl"]), "Wrong TRL beta")
                expect(math.isclose(float(ta.epsilon), exp["epsilon_low"]), "Wrong clip low")
                expect(math.isclose(float(ta.epsilon_high), exp["epsilon_high"]),
                       "Wrong clip high")
            if rank0:
                write(out/"effective_method.json", {
                    "arm": arm, "method": cfg.method,
                    "ratio_level": getattr(cfg, "ratio_level", None),
                    "vector": field_env(arm), "legacy_compat": cfg.legacy_compat,
                    "loss_type_arg": ta.loss_type, "trl_beta": float(ta.beta),
                    "actual_stdo_kl_penalty": bool(cfg.use_kl_loss)
                        if exp["method"] == "STDO" else None,
                    "controller_error_clip": getattr(cfg, "controller_error_clip", 10.0),
                    "controller_state_clip": getattr(cfg, "controller_state_clip", 20.0),
                    "top_k": ta.top_k, "plan_sha256": sha(a.plan),
                    "reduction": "per-valid-completion" if exp["method"] == "STDO"
                                 else "TRL baseline",
                })

    tr.build_dataset = audited_dataset
    tr.build_stdo_config = audited_cfg
    tr.STDOTrainer = AuditedTrainer
    argv = a.training[1:] if a.training[:1] == ["--"] else a.training
    sys.argv = [str(Path(plan["snapshot"])/TRAIN), *argv]
    tr.main()
    if rank0:
        expect(finished(j), "Training returned without the expected final checkpoint")


def filters(p):
    p.add_argument("--groups", nargs="+")
    p.add_argument("--priorities", nargs="+", choices=["P0", "P1", "P2"])
    p.add_argument("--arms", nargs="+")
    p.add_argument("--seeds", nargs="+", type=int)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="action", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--name", required=True)
    p.add_argument("--venv", type=Path)
    p.add_argument("--smoke", action="store_true", help="Only 2 optimizer steps")
    filters(p)
    for action in ("dry_run", "submit", "selftest", "_worker"):
        p = sub.add_parser(action)
        p.add_argument("--plan", required=True, type=Path)
        if action in ("dry_run", "submit"):
            filters(p)
        if action == "submit":
            p.add_argument("--no_submit", "--no-submit", action="store_true")
            p.add_argument("--slots", type=int, default=0,
                           help="0: no chaining; >0: chains within THIS submit call")
        if action == "_worker":
            p.add_argument("--job", required=True, type=Path)
            p.add_argument("training", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    if a.action == "prepare":
        prepare(a)
    elif a.action == "selftest":
        selftest(a)
    elif a.action == "_worker":
        worker(a)
    else:
        dispatch(a)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ValueError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"STOP: {exc}")
