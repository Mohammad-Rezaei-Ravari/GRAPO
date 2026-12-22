#!/usr/bin/env python3
"""Plan (dry-run by default) and submit evaluations so that every selected run is evaluated under ONE target protocol.

A result counts as 'already evaluated' only if its folder's evaluation_config.json matches the target protocol
(temperature, top_p, num_samples, seeds, max_tokens, max_model_len, chat template, prompt style when recorded) and,
when both are recorded, the evaluated checkpoint step equals the run's final step. Anything else is planned again
under a NEW folder (<run><suffix>); existing results are never overwritten.

Default target = the modal protocol RECORDED in the existing MATH-500 evaluations:
  temperature 1.0, top_p 1.0, 16 samples, seeds 11 29 37, 2048 tokens, max_model_len 4096, plain prompt.
The evaluate_reasoning.py / run_eval.sh defaults (0.7 / 0.95) are NOT the recorded protocol. Choose deliberately:
all runs you compare must share one target. MBPP keeps its own settings and its own (looser) existing-result check.

    python scripts/submit_missing_evaluations.py                              # dry run, plan only
    python scripts/submit_missing_evaluations.py --reeval-from analysis_out/eval_protocol_audit/reeval_needed.csv
    python scripts/submit_missing_evaluations.py --submit --limit 4           # submit the first 4 planned jobs
"""
import argparse
import hashlib
import json
import math
import os
import re
import subprocess
from collections import Counter
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--submit", action="store_true")
ap.add_argument("--runs", default="stdo_trl_runs")
ap.add_argument("--evals", default="eval_results")
ap.add_argument("--pattern", default="main_*", help="glob of run directories (default excludes cross-model runs)")
ap.add_argument("--models", nargs="+", default=["Qwen/Qwen2.5-Math-1.5B"],
                help="only runs whose recorded args.model_name is listed; add others deliberately (large, costly)")
ap.add_argument("--only", default=None, help="regex on run name")
ap.add_argument("--reeval-from", default=None, help="CSV with a 'run' column (e.g. reeval_needed.csv); restricts the plan")
ap.add_argument("--datasets", nargs="+", default=["math500", "amc23", "aime24"])
ap.add_argument("--temperature", type=float, default=0.7)
ap.add_argument("--top-p", type=float, default=0.95)
ap.add_argument("--num-samples", type=int, default=16)
ap.add_argument("--seeds", nargs="+", type=int, default=[11, 29, 37])
ap.add_argument("--max-tokens", type=int, default=2048)
ap.add_argument("--max-model-len", type=int, default=4096)
ap.add_argument("--out-suffix", default=None, help="folder suffix for new evaluations (default derived from the protocol)")
ap.add_argument("--code-temperature", type=float, default=0.7, help="MBPP only; recorded MBPP protocol not verified")
ap.add_argument("--code-top-p", type=float, default=0.95)
ap.add_argument("--math-time", default="02:00:00")
ap.add_argument("--code-time", default="02:00:00")
ap.add_argument("--mem", default="128G")
ap.add_argument("--cpus", type=int, default=8)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--skip-queue-check", action="store_true", help="dry-run only")
ap.add_argument("--yes-protocol-verified", action="store_true", help="required with --submit: you checked the target protocol against analysis_out/eval_config_audit")
a = ap.parse_args()
if a.submit and not a.yes_protocol_verified:
    raise SystemExit("--submit requires --yes-protocol-verified (check the target protocol first)")
if a.skip_queue_check and a.submit:
    raise SystemExit("--skip-queue-check is allowed only in a dry run")

root = Path.cwd()
runs_root, eval_root = Path(a.runs), Path(a.evals)
Path("logs").mkdir(exist_ok=True)
Path("analysis_out").mkdir(exist_ok=True)
records_file = Path("analysis_out/eval_submission_records.jsonl")
seeds_sorted = sorted(a.seeds)
suffix = a.out_suffix or "_p{n}x{s}_t{t}_top{p}".format(
    n=a.num_samples, s=len(a.seeds), t=str(a.temperature).replace(".", "p"), p=str(a.top_p).replace(".", "p"))
PRIO = [("grpo", 1), ("sapo", 1), ("dapo", 1), ("gspo", 1), ("grapo_brc", 2), ("grapo_eq", 2), ("grapo_sat_fixed", 3)]


def readj(p):
    try:
        j = json.loads(Path(p).read_text())
        return j if isinstance(j, dict) else {}
    except (OSError, ValueError):
        return {}


def finite(x):
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def resolve_ckpt(run, manifest):
    raw = manifest.get("final_checkpoint")
    if not raw:
        return None
    p = Path(raw).expanduser()
    candidates = [p] if p.is_absolute() else [root / p, run / p, run / p.name]
    for c in candidates:
        if not c.is_dir():
            continue
        if (c / "pytorch_model_fsdp.bin").is_file():
            return c.resolve()
        for index in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
            ip = c / index
            if ip.is_file():
                shards = set(readj(ip).get("weight_map", {}).values())
                if shards and all((c / s).is_file() for s in shards):
                    return c.resolve()
        if any((c / f).is_file() for f in ("model.safetensors", "pytorch_model.bin")):
            return c.resolve()
    return None


def eval_config(folder):
    cfg = readj(folder / "evaluation_config.json")
    return cfg or (readj(folder / "evaluation_all.json").get("evaluation_config") or {})


def protocol_check(cfg, target, final_step):
    """(matches, reason). Missing keys never count as a match."""
    if not cfg:
        return False, "no_evaluation_config"
    for k in ("temperature", "top_p", "num_samples", "max_tokens", "max_model_len"):
        v = cfg.get(k)
        if not finite(v):
            return False, f"{k}_not_recorded"
        if abs(float(v) - float(target[k])) > 1e-9:
            return False, f"{k}_differs({v}!={target[k]})"
    seeds = cfg.get("seeds")
    if not isinstance(seeds, list) or sorted(seeds) != target["seeds"]:
        return False, f"seeds_differ({seeds})"
    if bool(cfg.get("use_chat_template")) != bool(target["use_chat_template"]):
        return False, "chat_template_differs"
    ps = cfg.get("prompt_style")
    if ps is not None and str(ps) != str(target["prompt_style"]):
        return False, f"prompt_style_differs({ps})"
    ck = cfg.get("checkpoint_step")
    if finite(ck) and finite(final_step) and int(float(ck)) != int(float(final_step)):
        return False, f"checkpoint_differs({ck}!={final_step})"
    return True, "ok"


def math_status(run, ds, target, final_step):
    """Return ('ok', path) if a valid result under the target protocol exists, else ('todo', reason)."""
    folders = [eval_root / run.name]
    if eval_root.is_dir():
        folders += [d for d in sorted(eval_root.iterdir()) if d.is_dir() and d.name.startswith(run.name + "_")]
    reasons = []
    for d in folders:
        r = readj(d / (ds + "_summary.json"))
        if not r:
            continue
        ag = r.get("aggregate", {})
        p1 = (ag.get("pass_at_k") or {}).get("1") or {}
        valid = r.get("num_examples", 0) > 0 and finite((ag.get("greedy_acc") or {}).get("mean")) and finite(p1.get("mean"))
        if not valid:
            reasons.append(f"{d.name}:invalid_summary")
            continue
        ok, why = protocol_check(eval_config(d), target, final_step)
        if ok:
            return "ok", str(d / (ds + "_summary.json"))
        reasons.append(f"{d.name}:{why}")
    return "todo", ";".join(reasons) if reasons else "no_result"


def code_has_result(run, ds):
    folders = [eval_root / run.name]
    if eval_root.is_dir():
        folders += [d for d in eval_root.iterdir() if d.is_dir() and d.name.startswith(run.name + "_")]
    for d in folders:
        r = readj(d / (ds + "_summary.json"))
        ag = r.get("aggregate", {})
        p1 = (ag.get("pass_at_k") or {}).get("1") or {}
        if r.get("num_examples", 0) > 0 and finite((ag.get("greedy_acc") or {}).get("mean")) and finite(p1.get("mean")):
            return True
    return False


active_ids, active_names = set(), set()
if not a.skip_queue_check:
    try:
        q = subprocess.run(["squeue", "-u", os.environ["USER"], "-h", "-o", "%i|%j"], check=True, capture_output=True, text=True)
        for line in q.stdout.splitlines():
            jid, name = line.split("|", 1)
            active_ids.add(jid.split("_")[0])
            active_names.add(name.strip())
    except Exception as e:
        raise SystemExit(f"Cannot check Slurm queue safely: {e}")

active_recorded = set()
if records_file.exists():
    for line in records_file.read_text().splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if str(r.get("job_id", "")) in active_ids:
            active_recorded.add((r.get("run"), r.get("suffix", "")))

restrict = None
if a.reeval_from:
    import csv
    with open(a.reeval_from, newline="", encoding="utf-8") as f:
        restrict = {row["run"] for row in csv.DictReader(f)}

plan, audit = [], []
for run in sorted(runs_root.glob(a.pattern)):
    if not run.is_dir():
        continue
    if restrict is not None and run.name not in restrict:
        continue
    if a.only and not re.search(a.only, run.name):
        continue
    metas = sorted(run.glob("run_meta_*.json"), key=lambda p: p.stat().st_mtime)
    if not metas:
        audit.append({"run": run.name, "status": "NO_METADATA"})
        continue
    meta = readj(metas[-1])
    args = meta.get("args") or {}
    model, task = args.get("model_name"), args.get("dataset_type")
    if not model or task not in ("math", "mbpp"):
        audit.append({"run": run.name, "status": "UNKNOWN_MODEL_OR_TASK"})
        continue
    if model not in a.models:
        audit.append({"run": run.name, "status": "MODEL_NOT_SELECTED", "model": model})
        continue
    man = readj(run / "final/FINAL_CHECKPOINT.json")
    if man.get("checkpoint_is_final_step") is not True:
        audit.append({"run": run.name, "status": "FINAL_NOT_VERIFIED"})
        continue
    checkpoint = resolve_ckpt(run, man)
    if checkpoint is None:
        audit.append({"run": run.name, "status": "FINAL_WEIGHTS_MISSING"})
        continue
    final_step = man.get("checkpoint_step")
    style = str(args.get("prompt_style") or "legacy")
    if task == "mbpp":
        datasets, reasons = ["mbpp"], {}
        missing = [d for d in datasets if not code_has_result(run, d)]
        for d in missing:
            reasons[d] = "no_result"
    else:
        target = dict(temperature=a.temperature, top_p=a.top_p, num_samples=a.num_samples, seeds=seeds_sorted,
                      max_tokens=a.max_tokens, max_model_len=a.max_model_len, use_chat_template=False, prompt_style=style)
        missing, reasons = [], {}
        for d in a.datasets:
            st, info = math_status(run, d, target, final_step)
            if st == "todo":
                missing.append(d)
                reasons[d] = info
    if not missing:
        audit.append({"run": run.name, "status": "EVALUATED_UNDER_TARGET"})
        continue
    out_suffix = "" if task == "mbpp" else suffix
    jobname = "ME_" + hashlib.sha256((run.name + out_suffix).encode()).hexdigest()[:12]
    if jobname in active_names or (str(run), out_suffix) in active_recorded:
        audit.append({"run": run.name, "status": "QUEUED_OR_RUNNING"})
        continue
    export_suffix = hashlib.sha256(str(checkpoint).encode()).hexdigest()[:10]
    env = {
        "RUN_DIR": str(run), "BASE_MODEL": model,
        "OUTPUT_DIR": str(eval_root / (run.name + out_suffix)),
        "EXPORT_DIR": str(Path("exported_models") / (run.name + "_eval_" + export_suffix)),
        "SEEDS": "11 29 37" if task == "mbpp" else " ".join(map(str, a.seeds)),
        "NUM_SAMPLES": "8" if task == "mbpp" else str(a.num_samples),
        "PASS_K": "1 4 8" if task == "mbpp" else "1 5 10 16",
        "TEMPERATURE": str(a.code_temperature if task == "mbpp" else a.temperature),
        "TOP_P": str(a.code_top_p if task == "mbpp" else a.top_p),
        "MAX_TOKENS": "1024" if task == "mbpp" else str(a.max_tokens),
        "MAX_MODEL_LEN": str(a.max_model_len),
        "MAX_EXAMPLES": "0", "USE_CHAT_TEMPLATE": "0", "DRY_RUN": "0",
        "EVAL_PROMPT_STYLE": style,
        "HF_HOME": "/data/cat/ws/more570g-agpo/huggingface",
    }
    if task == "mbpp":
        env["SPLIT"] = "test"
    else:
        env["DATASETS"] = " ".join(missing)
    script = "scripts/run_eval_code.sh" if task == "mbpp" else "scripts/run_eval.sh"
    cmd = ["sbatch", "--parsable", "--export=ALL", "--gpus-per-node=1", f"--cpus-per-task={a.cpus}", f"--mem={a.mem}",
           "--time=" + (a.code_time if task == "mbpp" else a.math_time), "--job-name=" + jobname, script]
    prio = next((p for k, p in PRIO if re.search(r"^main_[^_]+_" + k, run.name)), 4)
    plan.append({"priority": prio, "run": str(run), "suffix": out_suffix, "missing": missing, "reasons": reasons, "env": env, "cmd": cmd})
    audit.append({"run": run.name, "status": "TODO", "datasets": missing, "reasons": reasons})

plan.sort(key=lambda p: (p["priority"], p["run"]))
Path("analysis_out/evaluation_inventory_v2.json").write_text(json.dumps(audit, indent=2))
Path("analysis_out/missing_evaluation_plan_v2.json").write_text(json.dumps(plan, indent=2))

print("Target protocol (math): temperature={} top_p={} samples={} seeds={} max_tokens={} max_model_len={} suffix={}".format(
    a.temperature, a.top_p, a.num_samples, seeds_sorted, a.max_tokens, a.max_model_len, suffix))
print("Inventory:", dict(Counter(r["status"] for r in audit)))
print("Planned jobs:", len(plan))
for p in plan:
    print(f"P{p['priority']}", Path(p["run"]).name, "->", ", ".join(p["missing"]), "|",
          "; ".join(f"{k}: {v[:90]}" for k, v in p["reasons"].items()))
if not a.submit:
    print("\nDRY-RUN: no jobs submitted.")
    raise SystemExit(0)

selected = plan[:a.limit] if a.limit > 0 else plan
for p in selected:
    env = os.environ.copy()
    env.update(p["env"])
    env.pop("CUDA_VISIBLE_DEVICES", None)
    r = subprocess.run(p["cmd"], env=env, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"Submission failed for {p['run']}:\n{r.stderr}")
    jid = r.stdout.strip().split(";")[0]
    with records_file.open("a") as f:
        f.write(json.dumps({"run": p["run"], "job_id": jid, "suffix": p["suffix"], "datasets": p["missing"],
                            "environment": p["env"]}) + "\n")
    print("SUBMITTED", jid, Path(p["run"]).name, p["missing"])
print("Submitted jobs:", len(selected))
