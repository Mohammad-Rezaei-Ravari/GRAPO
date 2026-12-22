#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path
import subprocess


def stop(message):
    raise SystemExit(f"STOP: {message}")


def read_json(path):
    return json.loads(path.read_text())


p = argparse.ArgumentParser()
p.add_argument("--submit", action="store_true")
p.add_argument("--only", nargs="+", metavar="LABEL")
p.add_argument("--time", default="04:00:00")
p.add_argument("--venv", type=Path, default=Path(
    "/data/cat/ws/more570g-agpo/my_env"
))
args = p.parse_args()

root = Path.cwd().resolve()
suite_name = "RemainingNewOnly-newloss-3bc0f58"
suite = root / "analysis_out" / suite_name
tag = "transfer-newloss-3bc0f58-pass1-v1"

plan = read_json(suite / "PLAN.json")
if Path(plan["root"]).resolve() != root:
    stop("run from the project root recorded in PLAN.json")

jobs = [j for j in plan["jobs"] if j["group"] == "transfer"]
if len(jobs) != 9:
    stop(f"expected 9 transfer jobs, found {len(jobs)}")
if sorted(j["dataset"] for j in jobs) != ["math"] * 6 + ["mbpp"] * 3:
    stop("unexpected transfer benchmark mix")

if args.only:
    unknown = set(args.only) - {j["label"] for j in jobs}
    if unknown:
        stop(f"unknown labels: {sorted(unknown)}")
    jobs = [j for j in jobs if j["label"] in args.only]

if not (args.venv / "bin" / "activate").is_file():
    stop(f"missing virtual environment: {args.venv}")

workspace = root.parent
result_root = root / "eval_results" / tag
export_root = root / "exported_models" / tag
journal_root = root / "analysis_out" / tag

ready = []
for job in jobs:
    label = job["label"]
    is_mbpp = job["dataset"] == "mbpp"
    expected_step = 561 if is_mbpp else 1000
    if job["steps"] != expected_step:
        stop(f"{label}: expected target step {expected_step}")

    original = Path(job["output"]).resolve()
    candidates = [
        original,
        *sorted(original.parent.glob(f"{original.name}_retry*")),
    ]
    valid = []
    for run in candidates:
        manifest = run / "final" / "FINAL_CHECKPOINT.json"
        if not manifest.is_file():
            continue
        m = read_json(manifest)
        if (
            m.get("checkpoint_is_final_step") is True
            and m.get("checkpoint_step") == expected_step
        ):
            valid.append(run)

    if len(valid) != 1:
        stop(f"{label}: expected one final run at step {expected_step}; found {valid}")
    run = valid[0]

    launcher = root / "scripts" / (
        "run_eval_code.sh" if is_mbpp else "run_eval.sh"
    )
    if not launcher.is_file():
        stop(f"missing launcher: {launcher}")

    output = result_root / label
    export = export_root / label
    journal = journal_root / f"{label}.jsonl"
    if any(path.exists() for path in (output, export, journal)):
        print(f"SKIP {label}: existing output, export, or submission journal")
        continue

    env = os.environ.copy()
    env.update(
        PROJECT_DIR=str(root),
        WS_DIR=str(workspace),
        VENV_DIR=str(args.venv.resolve()),
        CUDA_MODULE="CUDA/12.1.1",
        HF_HOME=str(workspace / "huggingface"),
        HF_DATASETS_CACHE=str(workspace / "datasets_cache"),
        RUN_DIR=str(run),
        BASE_MODEL=job["model"],
        EXPORT_DIR=str(export),
        OUTPUT_DIR=str(output),
        DRY_RUN="0",
        DATASETS="math500",
        SPLIT="test",
        SEEDS="11 29",
        NUM_SAMPLES="1",
        PASS_K="1",
        TEMPERATURE="0.7",
        TOP_P="0.95",
        MAX_TOKENS="1024" if is_mbpp else "2048",
        MAX_MODEL_LEN="4096",
        MAX_EXAMPLES="0",
        GPU_MEMORY_UTILIZATION="0.85",
        TRUST_REMOTE_CODE="0",
        USE_CHAT_TEMPLATE="0",
        TIMEOUT_SEC="3.0",
        MEMORY_MB="512",
    )
    cmd = [
        "sbatch", "--parsable", "--export=ALL",
        f"--chdir={root}", f"--time={args.time}",
        f"--job-name=eval_{label}", str(launcher),
    ]
    benchmark = "MBPP/test" if is_mbpp else "MATH500"
    print(f"{benchmark:10} step={expected_step:<4} {label}")
    print(f"  RUN_DIR: {run}")
    print(f"  OUTPUT:  {output}")
    ready.append((label, cmd, env, journal))

print(f"{len(ready)} ready / {len(jobs)} selected")
if not args.submit:
    raise SystemExit(0)

(root / "logs").mkdir(exist_ok=True)
journal_root.mkdir(parents=True, exist_ok=True)

for label, cmd, env, journal in ready:
    with journal.open("x") as f:
        print(json.dumps({
            "state": "SUBMITTING",
            "command": cmd,
            "run_dir": env["RUN_DIR"],
            "output": env["OUTPUT_DIR"],
        }), file=f, flush=True)

        r = subprocess.run(cmd, env=env, text=True, capture_output=True)
        job_id = r.stdout.strip().split(";", 1)[0]
        ok = r.returncode == 0 and job_id.isdecimal()
        print(json.dumps({
            "state": "SUBMITTED" if ok else "UNKNOWN",
            "job_id": job_id,
            "stdout": r.stdout,
            "stderr": r.stderr,
        }), file=f, flush=True)

    if not ok:
        stop(f"submission uncertain for {label}; inspect {journal} before retry")
    print(f"SUBMITTED {job_id} {label}", flush=True)