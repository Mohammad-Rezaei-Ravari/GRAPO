import argparse
import json
import os
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument("--submit", action="store_true")
a = parser.parse_args()

root = Path.cwd().resolve()
launcher = root / "scripts/run_eval.sh"
tag = "math500-pass1-final14-v1"
journal = root / "analysis_out" / f"{tag}.jsonl"

if not launcher.is_file():
    raise SystemExit(f"STOP: not found: {launcher}")
if journal.exists():
    raise SystemExit(f"STOP: submission journal already exists: {journal}")

spec = [
    ("RemainingNewOnly-v4", "fixed_c1p15", 1000, 2),
    ("RemainingNewOnly-v4", "fixed_c2p0", 1000, 2),
    ("RemainingNewOnly-v4", "fixed_c4p0", 1000, 2),
    ("RemainingNewOnly-v4", "small", 1000, 4),
    ("RemainingNewOnly-v6-long1499", "long_more_data", 1499, 4),
]
queue = []

for suite, group, step, expected in spec:
    plan = json.loads((root / "analysis_out" / suite / "PLAN.json").read_text())
    jobs = [j for j in plan["jobs"] if j["group"] == group]
    if len(jobs) != expected:
        raise SystemExit(f"STOP: {suite}/{group}: expected {expected}, got {len(jobs)}")

    for j in jobs:
        if j["steps"] != step:
            raise SystemExit(f"STOP: unexpected target step for {j['label']}")
        original = Path(j["output"])
        candidates = [original]
        if group == "small" and j["arm"] in {"sat_open", "dapo"}:
            old_id = {"sat_open": "4637125", "dapo": "4637128"}[j["arm"]]
            candidates.append(original.with_name(f"{original.name}_retry{old_id}"))

        valid = []
        for run in candidates:
            manifest = run / "final" / "FINAL_CHECKPOINT.json"
            if not manifest.is_file():
                continue
            m = json.loads(manifest.read_text())
            if (m.get("checkpoint_is_final_step") is True
                    and m.get("checkpoint_step") == step
                    and m.get("global_step", step) == step):
                valid.append(run)
        if len(valid) != 1:
            raise SystemExit(
                f"STOP: {j['label']}: expected one verified final run, got {valid}"
            )

        run = valid[0]
        out = root / "eval_results" / tag / suite / run.name
        export = root / "exported_models" / tag / suite / run.name
        if out.exists() or export.exists():
            raise SystemExit(f"STOP: evaluation or export path already exists: {run.name}")

        env = dict(os.environ)
        env.update(
            PROJECT_DIR=str(root), WS_DIR=str(root.parent),
            VENV_DIR=str(root.parent / "my_env"),
            HF_HOME=str(root.parent / "huggingface"),
            HF_DATASETS_CACHE=str(root.parent / "datasets_cache"),
            TRITON_CACHE_DIR=str(root.parent / "triton_cache"),
            FPATH=env.get("FPATH", ""),
            RUN_DIR=str(run), BASE_MODEL=j["model"],
            OUTPUT_DIR=str(out), EXPORT_DIR=str(export),
            DRY_RUN="0", DATASETS="math500", SEEDS="11 29",
            NUM_SAMPLES="1", PASS_K="1", TEMPERATURE="0.7", TOP_P="0.95",
            MAX_TOKENS="2048", MAX_MODEL_LEN="4096", MAX_EXAMPLES="0",
            USE_CHAT_TEMPLATE="0", TRUST_REMOTE_CODE="0",
        )
        cmd = [
            "sbatch", "--parsable", "--export=ALL", f"--chdir={root}",
            f"--job-name=eval_{run.name}", str(launcher),
        ]
        queue.append((cmd, env))
        print(f"{suite} | step={step} | {run.name} -> {out}")

if not a.submit:
    print(f"DRY RUN: {len(queue)} evaluation jobs; nothing submitted")
    raise SystemExit(0)

(root / "logs").mkdir(exist_ok=True)
with journal.open("x") as log:
    for cmd, env in queue:
        record = {"run": env["RUN_DIR"], "output": env["OUTPUT_DIR"]}
        print(json.dumps(dict(record, state="SUBMITTING")), file=log, flush=True)
        r = subprocess.run(cmd, env=env, text=True, capture_output=True)
        jid = r.stdout.strip().split(";", 1)[0]
        ok = r.returncode == 0 and jid.isdecimal()
        print(json.dumps(dict(record, state="SUBMITTED" if ok else "UNKNOWN",
                              job_id=jid, stderr=r.stderr)),
              file=log, flush=True)
        if not ok:
            raise SystemExit(f"STOP: inspect {journal} before retrying")
        print(f"SUBMITTED {jid} {Path(env['RUN_DIR']).name}")
