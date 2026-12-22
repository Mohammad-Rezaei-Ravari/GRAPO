#!/usr/bin/env python3
"""GRAPO Slurm suite: explicit HOLD, immutable plan, fresh retries.

Python >= 3.9, Linux, Slurm, shared storage, working flock/sacct.
Run from the project root, or pass --root to prepare.
"""
import argparse
import contextlib
import copy
import fcntl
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
import uuid

Q15 = "Qwen/Qwen2.5-Math-1.5B"
Q05 = "Qwen/Qwen2.5-0.5B-Instruct"
Q7 = "Qwen/Qwen2.5-Math-7B"
L8 = "meta-llama/Llama-3.1-8B-Instruct"
SAT = {"sat_adapt", "sat_fixed_4p5", "sat_fixed_grid"}
PREFIXES = ("STDO_", "GRAPO_", "SAT_", "SIGN_", "REVISION_")
SCHEMA = "grapo-hold-v1"
TERMINAL = {
    "COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY",
    "NODE_FAIL", "BOOT_FAIL", "PREEMPTED", "DEADLINE", "REVOKED",
    "SPECIAL_EXIT",
}
ENV = {
    "STDO_CTRL_GATE": "hold",
    "STDO_CTRL_ONE_SIDED": "0",
    "STDO_ALLOW_ABLATION": "1",
    "STDO_ALLOW_GEN_BS_MISMATCH": "0",
    "STDO_LOSS_AGG": "seq",
    "STDO_ADV_NORM": "all",
    "STDO_ADV_POP_SCALE": "0",
    "STDO_GLOBAL_NORM": "0",
    "STDO_PAPER_METRICS": "1",
    "STDO_MIN_TOKENS": "0",
    "STDO_ENT_GATE": "0",
    "STDO_ENTROPY_CTRL": "0",
    "STDO_ASYM_CAP": "0",
    "STDO_DELTA_CAP": "0",
    "STDO_CTRL_DELTA_CAP": "0",
    "STDO_SAVE_TOTAL_LIMIT": "2",
    "STDO_PATCH_TRL_FSDP": "1",
}
BATCH = """#!/bin/bash
set -Eeuo pipefail
venv="$1"
release="$2"
cuda="$3"
shift 3
if [[ -n "$release" || -n "$cuda" ]]; then
    set +u
    source /usr/share/lmod/lmod/init/bash
    if [[ -n "$release" ]]; then module load "$release"; fi
    if [[ -n "$cuda" ]]; then module load "$cuda"; fi
    set -u
fi
exec "$venv/bin/python" "$@"
"""


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, data):
    path = Path(path)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
        tmp = f.name
    os.replace(tmp, path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def is_vector(arm):
    return arm.startswith(("brc_", "eq_"))


def job_env(j):
    env = ENV.copy()
    if is_vector(j["arm"]):
        env.update(
            GRAPO_CONTROL="vector_kl",
            GRAPO_EXPECT_FAMILY=j["arm"].split("_")[0].upper(),
            GRAPO_VECTOR_STRENGTH="0.5" if j["arm"].endswith("_field") else "0",
            GRAPO_VECTOR_DELTA_SCALE="0.5",
            GRAPO_SAT_FIELD_UP="0",
        )
    return env


def matrix():
    # DELTA ONLY: no jobs from the previous 92-run matrix.
    return [
        {'label': 'REV_MAIN_sat_adapt_s42', 'group': 'REV_MAIN', 'arm': 'sat_adapt', 'seed': 42, 'fixed': None, 'lr': '1e-5', 'steps': 1000, 'tokens': 2048, 'samples': 2000, 'phase': 'main', 'gpu': 2, 'model': 'Qwen/Qwen2.5-Math-1.5B'},
        {'label': 'REV_MAIN_sat_adapt_s43', 'group': 'REV_MAIN', 'arm': 'sat_adapt', 'seed': 43, 'fixed': None, 'lr': '1e-5', 'steps': 1000, 'tokens': 2048, 'samples': 2000, 'phase': 'main', 'gpu': 2, 'model': 'Qwen/Qwen2.5-Math-1.5B'},
        {'label': 'REV_MAIN_sat_adapt_s44', 'group': 'REV_MAIN', 'arm': 'sat_adapt', 'seed': 44, 'fixed': None, 'lr': '1e-5', 'steps': 1000, 'tokens': 2048, 'samples': 2000, 'phase': 'main', 'gpu': 2, 'model': 'Qwen/Qwen2.5-Math-1.5B'},
        {'label': 'REV_MAIN_sat_fixed_4p5_s42', 'group': 'REV_MAIN', 'arm': 'sat_fixed_4p5', 'seed': 42, 'fixed': None, 'lr': '1e-5', 'steps': 1000, 'tokens': 2048, 'samples': 2000, 'phase': 'main', 'gpu': 2, 'model': 'Qwen/Qwen2.5-Math-1.5B'},
        {'label': 'REV_MAIN_sat_fixed_4p5_s43', 'group': 'REV_MAIN', 'arm': 'sat_fixed_4p5', 'seed': 43, 'fixed': None, 'lr': '1e-5', 'steps': 1000, 'tokens': 2048, 'samples': 2000, 'phase': 'main', 'gpu': 2, 'model': 'Qwen/Qwen2.5-Math-1.5B'},
        {'label': 'REV_MAIN_sat_fixed_4p5_s44', 'group': 'REV_MAIN', 'arm': 'sat_fixed_4p5', 'seed': 44, 'fixed': None, 'lr': '1e-5', 'steps': 1000, 'tokens': 2048, 'samples': 2000, 'phase': 'main', 'gpu': 2, 'model': 'Qwen/Qwen2.5-Math-1.5B'},
        {'label': 'REV_MAIN_grpo_nokl_s42', 'group': 'REV_MAIN', 'arm': 'grpo_nokl', 'seed': 42, 'fixed': None, 'lr': '1e-5', 'steps': 1000, 'tokens': 2048, 'samples': 2000, 'phase': 'main', 'gpu': 2, 'model': 'Qwen/Qwen2.5-Math-1.5B'},
        {'label': 'REV_MAIN_grpo_nokl_s43', 'group': 'REV_MAIN', 'arm': 'grpo_nokl', 'seed': 43, 'fixed': None, 'lr': '1e-5', 'steps': 1000, 'tokens': 2048, 'samples': 2000, 'phase': 'main', 'gpu': 2, 'model': 'Qwen/Qwen2.5-Math-1.5B'},
        {'label': 'REV_MAIN_grpo_nokl_s44', 'group': 'REV_MAIN', 'arm': 'grpo_nokl', 'seed': 44, 'fixed': None, 'lr': '1e-5', 'steps': 1000, 'tokens': 2048, 'samples': 2000, 'phase': 'main', 'gpu': 2, 'model': 'Qwen/Qwen2.5-Math-1.5B'},
        {'label': 'REV_MAIN_dapo_s42', 'group': 'REV_MAIN', 'arm': 'dapo', 'seed': 42, 'fixed': None, 'lr': '1e-5', 'steps': 1000, 'tokens': 2048, 'samples': 2000, 'phase': 'main', 'gpu': 2, 'model': 'Qwen/Qwen2.5-Math-1.5B'},
        {'label': 'REV_MAIN_dapo_s43', 'group': 'REV_MAIN', 'arm': 'dapo', 'seed': 43, 'fixed': None, 'lr': '1e-5', 'steps': 1000, 'tokens': 2048, 'samples': 2000, 'phase': 'main', 'gpu': 2, 'model': 'Qwen/Qwen2.5-Math-1.5B'},
        {'label': 'REV_MAIN_dapo_s44', 'group': 'REV_MAIN', 'arm': 'dapo', 'seed': 44, 'fixed': None, 'lr': '1e-5', 'steps': 1000, 'tokens': 2048, 'samples': 2000, 'phase': 'main', 'gpu': 2, 'model': 'Qwen/Qwen2.5-Math-1.5B'},
        {'label': 'REV_GRID_sat_fixed_grid_c2p0_s42', 'group': 'REV_GRID', 'arm': 'sat_fixed_grid', 'seed': 42, 'fixed': 2.0, 'lr': '1e-5', 'steps': 1000, 'tokens': 2048, 'samples': 2000, 'phase': 'main', 'gpu': 2, 'model': 'Qwen/Qwen2.5-Math-1.5B'},
        {'label': 'REV_GRID_sat_fixed_grid_c2p0_s43', 'group': 'REV_GRID', 'arm': 'sat_fixed_grid', 'seed': 43, 'fixed': 2.0, 'lr': '1e-5', 'steps': 1000, 'tokens': 2048, 'samples': 2000, 'phase': 'main', 'gpu': 2, 'model': 'Qwen/Qwen2.5-Math-1.5B'},
        {'label': 'REV_GRID_sat_fixed_grid_c2p0_s44', 'group': 'REV_GRID', 'arm': 'sat_fixed_grid', 'seed': 44, 'fixed': 2.0, 'lr': '1e-5', 'steps': 1000, 'tokens': 2048, 'samples': 2000, 'phase': 'main', 'gpu': 2, 'model': 'Qwen/Qwen2.5-Math-1.5B'},
        {'label': 'REV_GRID_sat_fixed_grid_c8p0_s42', 'group': 'REV_GRID', 'arm': 'sat_fixed_grid', 'seed': 42, 'fixed': 8.0, 'lr': '1e-5', 'steps': 1000, 'tokens': 2048, 'samples': 2000, 'phase': 'main', 'gpu': 2, 'model': 'Qwen/Qwen2.5-Math-1.5B'},
        {'label': 'REV_GRID_sat_fixed_grid_c8p0_s43', 'group': 'REV_GRID', 'arm': 'sat_fixed_grid', 'seed': 43, 'fixed': 8.0, 'lr': '1e-5', 'steps': 1000, 'tokens': 2048, 'samples': 2000, 'phase': 'main', 'gpu': 2, 'model': 'Qwen/Qwen2.5-Math-1.5B'},
        {'label': 'REV_GRID_sat_fixed_grid_c8p0_s44', 'group': 'REV_GRID', 'arm': 'sat_fixed_grid', 'seed': 44, 'fixed': 8.0, 'lr': '1e-5', 'steps': 1000, 'tokens': 2048, 'samples': 2000, 'phase': 'main', 'gpu': 2, 'model': 'Qwen/Qwen2.5-Math-1.5B'},
    ]


def _delta_original_config_for(j, sat_template):
    arm = j["arm"]
    size = dict(num_responses=8, max_new_tokens=j["tokens"])
    if arm in {"grpo_kl", "grpo_nokl", "dapo"}:
        return dict(
            method="DAPO" if arm == "dapo" else "GRPO",
            use_kl_loss=arm == "grpo_kl",
            beta_kl=0.02 if arm == "grpo_kl" else 0.0,
            use_adaptive_c=False, use_signal_gate=False,
            use_tanh_gate=False, use_log_cosh=False,
            epsilon_low=0.2, epsilon_high=0.28 if arm == "dapo" else 0.2,
            mask_truncated_completions=arm == "dapo",
            **size,
        )

    cfg = dict(
        method="STDO", use_kl_loss=False, beta_kl=0.0,
        use_adaptive_c=True, use_signal_gate=True,
        use_tanh_gate=True, use_log_cosh=False,
        use_ema_kl=False, use_ema_c=False, use_soft_ref_ema=False,
        ratio_level="sequence", length_norm_power=1.0,
        target_kl=0.02, target_adv_std=0.3, tau_ctrl=6.154,
        c_min=1.5, c_max=12.0, delta_c=10.5,
        fixed_c_value=None, stdo_epsilon=0.0 if arm in SAT else 0.01,
        **size,
    )
    if arm in SAT:
        # Keep additional parameters from the same config path as job 4472605.
        cfg = {**sat_template, **cfg}
        if arm == "sat_fixed_4p5":
            cfg.update(use_adaptive_c=False, fixed_c_value=4.5)
    elif arm == "linear_seq":
        cfg.update(use_adaptive_c=False, fixed_c_value=1.0,
                   use_signal_gate=False, use_tanh_gate=False)
    elif is_vector(arm):
        cfg.update(use_tanh_gate=False, use_log_cosh=True,
                   log_cosh_mode=arm.split("_")[0], ratio_level="token",
                   c_min=1.15, c_max=4.0, delta_c=2.85)
        if j["fixed"] is not None:
            cfg.update(use_adaptive_c=False, fixed_c_value=j["fixed"])
        if arm == "brc_tau4":
            cfg["tau_ctrl"] = 4.0
        if arm == "brc_tau10":
            cfg["tau_ctrl"] = 10.0
        if arm == "brc_no_gate":
            cfg["use_signal_gate"] = False
    else:
        raise RuntimeError(f"Unsupported arm: {arm}")
    return cfg


def config_for(j, sat_template):
    if j["arm"] != "sat_fixed_grid":
        return _delta_original_config_for(j, sat_template)
    c = float(j["fixed"])
    if c not in (2.0, 8.0):
        raise ValueError(f"Unexpected SAT grid c: {c}")
    same = dict(j, arm="sat_fixed_4p5", fixed=None)
    cfg = _delta_original_config_for(same, sat_template)
    if cfg.get("use_adaptive_c") is not False or cfg.get("fixed_c_value") != 4.5:
        raise RuntimeError("Unexpected original fixed-SAT config")
    if not float(cfg["c_min"]) <= c <= float(cfg["c_max"]):
        raise ValueError(f"SAT curvature outside configured range: {c}")
    return dict(cfg, fixed_c_value=c)



def snapshot(root, dst):
    for pkg in ("stdo", "stdo_trl"):
        shutil.copytree(
            root / pkg, dst / pkg,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"),
        )

    def replace(path, old, new):
        p = dst / path
        text = p.read_text(encoding="utf-8")
        need(text.count(old) == 1, f"Unexpected source layout: {path}")
        p.write_text(text.replace(old, new, 1), encoding="utf-8")

    # Only fixed-c, field-off BRC/EQ may use this exception.
    replace(
        "stdo/controller/reward_vector.py",
        """    if not reward_mode() and (not bool(getattr(cfg,'use_adaptive_c',False)) or getattr(cfg,'fixed_c_value',None) is not None):
        raise ValueError('KL comparison arms require adaptive c and no fixed_c_value')""",
        """    if not reward_mode():
        adaptive = bool(getattr(cfg, 'use_adaptive_c', False))
        fixed = getattr(cfg, 'fixed_c_value', None)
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
            raise ValueError('Expected adaptive KL control or field-off fixed-c BRC/EQ')""",
    )
    # The separate STDO beta=1e-8 branch is deliberately NOT changed.
    replace(
        "stdo_trl/scripts/train_stdo.py",
        "float(stdo_config.beta_kl) if stdo_config.use_kl_loss else 1e-8",
        "float(stdo_config.beta_kl) if stdo_config.use_kl_loss else 0.0",
    )
    # No change to the controller or to stdo_core.py.


def prepare(a):
    root = a.root.resolve()
    need(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,60}", a.name),
         "Invalid suite name")
    suite = root / "analysis_out" / a.name
    output = root / "stdo_trl_runs" / a.name
    for path in (suite, output):
        need(not path.exists() and not path.is_symlink(), f"Already exists: {path}")

    venv = (a.venv or root.parent / "my_env").resolve()
    for exe in ("python", "accelerate"):
        need(os.access(venv / "bin" / exe, os.X_OK), f"Missing executable: {venv}/bin/{exe}")
    sat_file = root / "ablation_configs/final/grapo_sat.json"
    sat_template = read(sat_file)
    need(isinstance(sat_template, dict), f"Expected JSON object: {sat_file}")
    yaml_files = {
        n: root / "configs" / f"accelerate_fsdp_{n}gpu.yaml" for n in (2, 4)
    }
    for p in yaml_files.values():
        need(p.is_file(), f"Missing Accelerate config: {p}")

    suite.mkdir(parents=True, exist_ok=False)
    for dirname in ("configs", "logs"):
        (suite / dirname).mkdir()
    snap = suite / "src"
    snapshot(root, snap)

    shutil.copyfile(Path(__file__).resolve(), suite / "worker.py")
    (suite / "batch.sh").write_text(BATCH, encoding="utf-8")
    for n, path in yaml_files.items():
        shutil.copyfile(path, suite / "configs" / f"accelerate-{n}.yaml")
    shutil.copyfile(sat_file, suite / "configs" / "sat-template.json")

    jobs = matrix()
    for j in jobs:
        cp = suite / "configs" / (j["label"] + ".json")
        write(cp, config_for(j, sat_template))
        j["config"] = str(cp)

    locks = {
        str(p): sha(p) for p in suite.rglob("*")
        if p.is_file() and p.parent != suite / "logs"
    }
    pp = suite / "PLAN.json"
    write(pp, dict(
        schema=SCHEMA, root=str(root), suite=str(suite), snapshot=str(snap),
        output=str(output), venv=str(venv), jobs=jobs, locks=locks,
        smoke_minutes=a.smoke_minutes, mem=a.mem, cpus=a.cpus,
        license=a.license, partition=a.partition, account=a.account,
        release_module=a.release_module, cuda_module=a.cuda_module,
    ))
    write(suite / "attempts.json", {})
    (suite / "submit.lock").touch(exist_ok=False)
    output.mkdir(parents=True, exist_ok=False)
    # Written last: a partially prepared plan cannot be submitted.
    (suite / "PLAN.sha256").write_text(sha(pp) + "\n", encoding="utf-8")
    print(f"PLAN: {pp}")
    print(f"main={sum(j['phase'] == 'main' for j in jobs)} "
          f"smoke={sum(j['phase'] == 'smoke' for j in jobs)}")


def load_plan(path):
    path = path.resolve()
    need(sha(path) == (path.parent / "PLAN.sha256").read_text().strip(), "PLAN changed")
    p = read(path)
    need(p["schema"] == SCHEMA and p["suite"] == str(path.parent),
         "Wrong plan version or plan moved")
    for file, digest in p["locks"].items():
        need(Path(file).is_file() and sha(file) == digest, f"Locked file changed: {file}")
    return p


def attempt_dir(p, j, num):
    return Path(p["output"]) / j["label"] / f"attempt-{num:03d}"


def good_final(out, j):
    try:
        m = read(out / "final" / "FINAL_CHECKPOINT.json")
        ck = out / f"checkpoint-{j['steps']}"
        return (
            m["checkpoint_is_final_step"] is True
            and int(m["global_step"]) == int(m["checkpoint_step"]) == j["steps"]
            and Path(m["final_checkpoint"]).resolve() == ck.resolve()
            and ck.is_dir() and any(ck.iterdir())
            and (out / "effective.json").is_file()
        )
    except (OSError, ValueError, TypeError, KeyError):
        return False


def complete(p, j, record, plan_hash):
    out = attempt_dir(p, j, record["num"])
    try:
        marker = read(out / "SUITE_SUCCESS.json")
        return (
            marker["token"] == record["token"] and marker["label"] == j["label"]
            and marker["plan_hash"] == plan_hash and good_final(out, j)
        )
    except (OSError, ValueError, TypeError, KeyError):
        return False


@contextlib.contextmanager
def ledger_lock(suite, exclusive):
    with (suite / "submit.lock").open("r") as f:
        fcntl.flock(f, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        yield


def slurm_text(cmd):
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    need(proc.returncode == 0, f"{shlex.join(cmd)} failed: {proc.stderr.strip()}")
    return proc.stdout


def scheduler(records):
    if not records:
        return {}, {}

    live = {}
    for line in slurm_text(["squeue", "--me", "-h", "-o", "%i|%j|%T"]).splitlines():
        f = [x.strip() for x in line.split("|")]
        if len(f) == 3:
            live[f[0]] = (f[1], f[2])

    ids = sorted({r["jid"] for r in records if r.get("jid") and r["jid"] not in live})
    acct = {}
    for start in range(0, len(ids), 100):
        chunk = ids[start:start + 100]
        text = slurm_text([
            "sacct", "-X", "-n", "-P", "-j", ",".join(chunk),
            "-o", "JobIDRaw,JobName%100,State%40",
        ])
        for line in text.splitlines():
            f = [x.strip() for x in line.split("|")]
            if len(f) >= 3 and f[0] in chunk and f[2]:
                acct[f[0]] = (f[1], f[2].split()[0].rstrip("+"))
    return live, acct


def job_state(record, done, live, acct):
    if not record:
        return "READY"
    if done:
        return "COMPLETE"
    jid = record.get("jid")
    source = live.get(jid) or acct.get(jid)
    if not jid:
        return "UNKNOWN_SUBMISSION"
    if not source:
        return "UNKNOWN_ACCOUNTING"
    name, state = source
    if name != record["name"]:
        return "UNKNOWN_ID"
    if jid not in live and state in TERMINAL:
        return "INCOMPLETE:" + state
    return "ACTIVE_OR_TRANSITION:" + state


def eligible_jobs(p, a):
    jobs = [j for j in p["jobs"] if j["phase"] == a.phase]
    for attr, field in (("groups", "group"), ("seeds", "seed"), ("labels", "label")):
        wanted = getattr(a, attr)
        if wanted:
            missing = set(wanted) - {j[field] for j in jobs}
            need(not missing, f"Unknown {attr} in this selection: {missing}")
            jobs = [j for j in jobs if j[field] in wanted]
    need(jobs, "Empty selection")
    return jobs


def sbatch_cmd(a, p, j, r):
    suite = Path(p["suite"])
    label, num = j["label"], r["num"]
    cmd = [
        "sbatch", "--parsable", "--no-requeue", "--export=ALL",
        "--nodes=1", "--ntasks=1", f"--cpus-per-task={p['cpus']}",
        f"--gres=gpu:{j['gpu']}", f"--mem={p['mem']}", f"--time={r['minutes']}",
        f"--job-name={r['name']}", f"--chdir={p['root']}",
        f"--output={suite}/logs/{label}_a{num}_%j.out",
        f"--error={suite}/logs/{label}_a{num}_%j.err",
    ]
    for name, key in (("licenses", "license"), ("partition", "partition"),
                      ("account", "account")):
        if p[key]:
            cmd.append(f"--{name}={p[key]}")
    return cmd + [
        str(suite / "batch.sh"), p["venv"], p["release_module"], p["cuda_module"],
        str(suite / "worker.py"), "_run", "--plan", str(a.plan),
        "--label", label, "--num", str(num), "--token", r["token"],
    ]


def dispatch(a, p):
    suite = Path(p["suite"])
    af = suite / "attempts.json"
    plan_hash = sha(a.plan)
    jobs = eligible_jobs(p, a)
    submission = a.action in {"submit", "retry"}
    live_submit = submission and not a.dry

    with ledger_lock(suite, live_submit):
        ledger = read(af)

        def last(j):
            attempts = ledger.get(j["label"], [])
            return attempts[-1] if attempts else None

        def done(j, r):
            return bool(r and complete(p, j, r, plan_hash))

        if a.action == "results":
            result = {}
            for j in jobs:
                r = last(j)
                if done(j, r):
                    result[j["label"]] = str(attempt_dir(p, j, r["num"]))
            print(json.dumps(result, indent=2))
            return

        if submission and a.phase == "main" and not a.skip_smoke:
            missing = [
                j["label"] for j in p["jobs"]
                if j["phase"] == "smoke" and not done(j, last(j))
            ]
            need(not missing, "Smoke not complete: " + ", ".join(missing))

        previous = [(j, last(j)) for j in jobs]
        completed = {j["label"]: done(j, r) for j, r in previous}
        live, acct = scheduler([r for j, r in previous if r and not completed[j["label"]]])

        for j, r in previous:
            label = j["label"]
            state = job_state(r, completed[label], live, acct)
            target = "-" if r is None else str(attempt_dir(p, j, r["num"]))
            print(f"{state:28s} {label}  {target}", flush=True)
            send = (
                (a.action == "submit" and state == "READY")
                or (a.action == "retry" and state.startswith("INCOMPLETE:"))
            )
            if not send:
                continue

            num = 1 if r is None else r["num"] + 1
            dest = attempt_dir(p, j, num)
            need(not dest.exists() and not dest.is_symlink(),
                 f"Refusing to overwrite: {dest}")
            token = uuid.uuid4().hex
            minutes = a.minutes or (
                p["smoke_minutes"] if j["phase"] == "smoke" else
                420 if j["gpu"] == 4 else
                315 if j["steps"] == 1500 else 210
            )
            record = dict(
                num=num, token=token, name="gp_" + token[:18], jid=None,
                minutes=minutes, output=str(dest),
            )
            cmd = sbatch_cmd(a, p, j, record)
            print(" ", shlex.join(cmd), flush=True)
            if not live_submit:
                continue

            # Commit intent before sbatch; a lost response cannot create a duplicate.
            ledger.setdefault(label, []).append(record)
            write(af, ledger)
            env = {k: v for k, v in os.environ.items()
                   if not k.startswith(PREFIXES + ("SBATCH_",))}
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
            m = re.fullmatch(r"(\d+)(?:;[^\s]+)?", proc.stdout.strip())
            record.update(stdout=proc.stdout, stderr=proc.stderr, returncode=proc.returncode)
            if proc.returncode == 0 and m:
                record["jid"] = m.group(1)
            write(af, ledger)
            need(record["jid"], f"{label}: submission uncertain; check {af} and Slurm. "
                 f"sbatch stderr: {proc.stderr.strip()}")
            print(f"  job id: {record['jid']}", flush=True)


def reconcile(a, p):
    suite = Path(p["suite"])
    af = suite / "attempts.json"
    need(re.fullmatch(r"\d+", a.job_id), "Invalid Slurm job ID")
    with ledger_lock(suite, True):
        ledger = read(af)
        records = ledger.get(a.label, [])
        need(records and not records[-1].get("jid"), "No uncertain attempt")
        record = records[-1]
        live, acct = scheduler([{**record, "jid": a.job_id}])
        info = live.get(a.job_id) or acct.get(a.job_id)
        need(info and info[0] == record["name"], "Slurm ID/name not confirmed")
        record["jid"] = a.job_id
        write(af, ledger)
    print(f"Recovered {a.label}: {a.job_id}")


def training_argv(j, out):
    is_sat = j["arm"] in SAT
    save_steps = j["steps"] if is_sat else min(500, j["steps"])
    argv = [
        "--config", j["config"], "--model_name", j["model"],
        "--dataset_type", "math", "--dataset_split", "train",
        "--max_samples", str(j["samples"]), "--difficulty_level", "5",
        "--data_seed", "42", "--seed", str(j["seed"]),
        "--output_dir", str(out), "--run_name", f"{j['label']}_{out.name}",
        "--per_device_train_batch_size", str(16 // j["gpu"]),
        "--gradient_accumulation_steps", "1",
        "--num_generations", "8", "--generation_batch_size", "16",
        "--num_iterations", "1", "--reuse_correction", "strict",
        "--controller_mode", "standard", "--controller_kl_mode", "paper_sequence",
        "--controller_cadence", "optimizer_step",
        "--max_completion_length", str(j["tokens"]),
        "--learning_rate", j["lr"], "--num_train_epochs", "1",
        "--max_steps", str(j["steps"]),
        "--save_steps", str(save_steps), "--logging_steps", "1",
        "--use_vllm", "--vllm_mode", "colocate",
        "--vllm_gpu_memory_utilization", "0.30" if j["gpu"] == 4 else "0.25",
        "--vllm_max_model_length", "1152" if j["phase"] == "smoke" else "4096",
        "--vllm_is_mode", "off", "--vllm_is_cap", "2.0", "--vllm_is_mask", "0.5",
        "--model_dtype", "float32", "--temperature", "1.0",
        "--top_p", "1.0", "--top_k", "50",
        "--lr_scheduler", "cosine", "--warmup_ratio", "0.03",
        "--weight_decay", "0.01", "--prompt_style", "legacy",
        "--outlier_tau", "0",
    ]
    if is_sat:
        argv.append("--legacy_compat")
    # No --resume_from_checkpoint: every attempt must start at step zero.
    return argv


def find_job(p, label):
    j = next((j for j in p["jobs"] if j["label"] == label), None)
    need(j is not None, f"Unknown job: {label}")
    return j


def run_job(a, p):
    suite = Path(p["suite"])
    j = find_job(p, a.label)
    records = read(suite / "attempts.json").get(a.label, [])
    need(records, "Attempt was not registered")
    r = records[-1]
    need((r["num"], r["token"], r["name"]) ==
         (a.num, a.token, os.getenv("SLURM_JOB_NAME")), "Wrong attempt or Slurm job")
    if r.get("jid"):
        need(r["jid"] == os.getenv("SLURM_JOB_ID"), "Wrong Slurm job ID")

    out = attempt_dir(p, j, a.num)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir(exist_ok=False)
    env = {k: v for k, v in os.environ.items() if not k.startswith(PREFIXES)}
    env.update(job_env(j))
    env.update(
        PYTHONPATH=os.pathsep.join((p["snapshot"], p["root"])),
        PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    cmd = [
        str(Path(p["venv"]) / "bin" / "accelerate"), "launch",
        "--config_file", str(suite / "configs" / f"accelerate-{j['gpu']}.yaml"),
        "--num_processes", str(j["gpu"]), "--mixed_precision", "bf16",
        "--main_process_port", "0",
        str(suite / "worker.py"), "_train", "--plan", str(a.plan),
        "--label", a.label, "--num", str(a.num),
    ]
    write(out / "attempt.json", dict(
        token=a.token, slurm_id=os.getenv("SLURM_JOB_ID"), command=cmd,
    ))
    subprocess.run(cmd, cwd=p["root"], env=env, check=True)
    need(good_final(out, j), "Expected final-step checkpoint or effective.json is missing")
    write(out / "SUITE_SUCCESS.json", dict(
        label=j["label"], token=a.token, plan_hash=sha(a.plan),
    ))


def test_hold(cfg, label):
    from stdo.controller.curvature_controller import update_curvature

    u = -1.0
    k = float(cfg.kappa)
    _, frozen = update_curvature(k, u, copy.deepcopy(cfg), signal=0.0)
    _, opened = update_curvature(2.0 * k, u, copy.deepcopy(cfg), signal=1.0)
    _, half = update_curvature(2.0 * k, u, copy.deepcopy(cfg), signal=0.5)
    need(math.isclose(frozen, u, rel_tol=0.0, abs_tol=1e-12),
         f"{label}: HOLD did not freeze at signal=0: {frozen}")
    need(not math.isclose(opened, u, rel_tol=0.0, abs_tol=1e-12)
         and math.isclose(half, u + 0.5 * (opened - u), abs_tol=1e-12),
         f"{label}: HOLD interpolation check failed")
    return {"u_signal_0": frozen, "u_signal_half": half, "u_signal_1": opened}


def train(a, p):
    j = find_job(p, a.label)
    out = attempt_dir(p, j, a.num)
    need(out.is_dir(), "Attempt directory missing")
    expected_env = job_env(j)
    for k, v in expected_env.items():
        need(os.getenv(k) == v, f"Environment mismatch: {k}")
    if not is_vector(j["arm"]):
        need("GRAPO_CONTROL" not in os.environ, "Unexpected vector control")

    sys.path.insert(0, p["snapshot"])
    from stdo.controller import curvature_controller, reward_vector
    from stdo_trl.losses import stdo_core
    from stdo_trl.scripts import train_stdo as tr

    for mod in (tr, curvature_controller, reward_vector, stdo_core):
        need(Path(mod.__file__).resolve().is_relative_to(Path(p["snapshot"])),
             f"Imported outside snapshot: {mod.__file__}")

    orig_cfg, orig_ds, orig_trainer = tr.build_stdo_config, tr.build_dataset, tr.STDOTrainer
    exp = read(j["config"])
    legacy = j["arm"] in SAT
    method = str(exp["method"]).upper()
    rank0 = int(os.getenv("RANK", "0")) == 0

    def build_cfg(args):
        cfg = orig_cfg(args)
        need(bool(cfg.legacy_compat) == legacy, "Wrong legacy_compat")
        need(str(cfg.controller_mode).lower() == "standard", "Wrong controller mode")
        return cfg

    def build_ds(args):
        data = orig_ds(args)
        need(len(data) == j["samples"],
             f"Expected {j['samples']} dataset rows; got {len(data)}")
        if rank0:
            h = hashlib.sha256()
            for row in data:
                b = json.dumps(row["prompt"], sort_keys=True, ensure_ascii=False).encode()
                h.update(len(b).to_bytes(8, "big"))
                h.update(b)
            write(out / "dataset_audit.json", dict(
                rows=len(data), prompt_hash=h.hexdigest(), data_seed=args.data_seed,
            ))
        return data

    class CheckedTrainer(orig_trainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            cfg, ta = self.stdo_config, self.args
            need(str(cfg.method).upper() == method, "Wrong method")
            need(bool(cfg.legacy_compat) == legacy, "Wrong effective legacy_compat")
            need(self._effective_train_batch_size() == 16, "Wrong effective train batch")
            need(self._generation_batch_size() == 16, "Wrong generation batch")
            for name, want in {
                "top_k": 50, "num_generations": 8, "max_steps": j["steps"],
                "seed": j["seed"], "max_completion_length": j["tokens"],
            }.items():
                need(getattr(ta, name, None) == want, f"Wrong trainer argument: {name}")

            probe = None
            if method == "STDO":
                for name in (
                    "ratio_level", "length_norm_power", "use_adaptive_c",
                    "use_signal_gate", "use_tanh_gate", "use_log_cosh",
                    "use_kl_loss", "fixed_c_value", "tau_ctrl", "target_kl",
                ):
                    need(getattr(cfg, name, None) == exp[name], f"Wrong STDO setting: {name}")
                need(not cfg.guard_enabled and not cfg.use_soft_ref_ema,
                     "Unexpected guard or moving reference")
                need(not bool(getattr(cfg, "use_entropy_ctrl", False)),
                     "Unexpected entropy controller")
                need(math.isclose(float(ta.beta), 1e-8, rel_tol=1e-7),
                     "STDO needs reference log-probs")
                if is_vector(j["arm"]):
                    need(reward_vector.mode() == "vector_kl"
                         and hasattr(self, "_rv_checkpoint"), "Missing vector hook")
                if cfg.use_adaptive_c:
                    probe = test_hold(cfg, j["label"])
                else:
                    cfg.c_bar = float(exp["fixed_c_value"])
            else:
                need(ta.loss_type == method.lower(), "Wrong baseline loss")
                for key, want in (
                    ("beta", exp["beta_kl"]), ("epsilon", exp["epsilon_low"]),
                    ("epsilon_high", exp["epsilon_high"]),
                ):
                    need(math.isclose(float(getattr(ta, key)), want, abs_tol=1e-12),
                         f"Wrong baseline {key}")

            if rank0:
                write(out / "effective.json", dict(
                    label=j["label"], method=method, arm=j["arm"],
                    legacy_compat=bool(cfg.legacy_compat),
                    controller_mode=cfg.controller_mode, hold_probe=probe,
                    ratio_level=getattr(cfg, "ratio_level", None),
                    initial_u=float(cfg.u_c) if method == "STDO" else None,
                    initial_c=float(cfg.c_bar) if method == "STDO" else None,
                    trl_beta=float(ta.beta), env=expected_env, plan_hash=sha(a.plan),
                ))
                if probe is not None:
                    print(f"[HOLD CHECK] {j['label']}: {probe}", flush=True)

    tr.build_stdo_config, tr.build_dataset, tr.STDOTrainer = build_cfg, build_ds, CheckedTrainer
    sys.argv = [tr.__file__, *training_argv(j, out)]
    tr.main()


def positive(text):
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return n


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    q = sub.add_parser("prepare")
    q.add_argument("--root", type=Path, default=Path.cwd())
    q.add_argument("--name", required=True)
    q.add_argument("--venv", type=Path)
    q.add_argument("--smoke-minutes", type=positive, default=10)
    q.add_argument("--cpus", type=positive, default=14)
    q.add_argument("--mem", default="360G")
    q.add_argument("--license", default="cat")
    q.add_argument("--partition", default="")
    q.add_argument("--account", default="")
    q.add_argument("--release-module", default="release/25.06")
    q.add_argument("--cuda-module", default="CUDA/12.1")

    for action in ("submit", "retry", "status", "results", "reconcile", "_run", "_train"):
        q = sub.add_parser(action)
        q.add_argument("--plan", type=Path, required=True)
        if action in {"submit", "retry", "status", "results"}:
            q.add_argument("--phase", choices=("smoke", "main"), default="main")
            q.add_argument("--groups", nargs="+")
            q.add_argument("--seeds", nargs="+", type=int)
            q.add_argument("--labels", nargs="+")
        if action in {"submit", "retry"}:
            q.add_argument("--dry", "--no-submit", "--no_submit", action="store_true")
            q.add_argument("--minutes", type=positive)
            q.add_argument("--skip-smoke", action="store_true")
        if action in {"reconcile", "_run", "_train"}:
            q.add_argument("--label", required=True)
        if action in {"_run", "_train"}:
            q.add_argument("--num", type=positive, required=True)
        if action == "_run":
            q.add_argument("--token", required=True)
        if action == "reconcile":
            q.add_argument("--job-id", required=True)

    a = parser.parse_args()
    if a.action == "prepare":
        prepare(a)
        return
    a.plan = a.plan.resolve()
    p = load_plan(a.plan)
    if a.action == "reconcile":
        reconcile(a, p)
    elif a.action == "_run":
        run_job(a, p)
    elif a.action == "_train":
        train(a, p)
    else:
        dispatch(a, p)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ValueError, KeyError, subprocess.CalledProcessError) as e:
        raise SystemExit(f"STOP: {e}")
