#!/usr/bin/env python3
# Python 3.10+, Linux/Slurm
from __future__ import annotations

import argparse
import collections
import fcntl
import getpass
import hashlib
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path

CHECKPOINT = re.compile(r"checkpoint-(\d+)")
DATASET = re.compile(r"[A-Za-z0-9_-]+")
ENV_NAME = re.compile(r"[A-Z][A-Z0-9_]*")
TOL = 1e-10

REQUIRED_ENV = set("""
    DRY_RUN MAX_EXAMPLES USE_CHAT_TEMPLATE SEEDS NUM_SAMPLES PASS_K
    TEMPERATURE TOP_P MAX_TOKENS MAX_MODEL_LEN SPLIT EVAL_PROMPT_STYLE
""".split())

RESERVED_ENV = {
    "PROJECT_DIR", "RUN_DIR", "BASE_MODEL", "DATASETS",
    "OUTPUT_DIR", "EXPORT_DIR", "CUDA_VISIBLE_DEVICES",
}

# Exclude per-run identity and fields intentionally changed by a backfill.
# Seeds and num_samples are checked separately.
PER_RUN_FIELDS = set("""
    model_path model_revision revision checkpoint_dir checkpoint_metadata
    checkpoint_step checkpoint_hash weights_sha256 is_base_model
    datasets seeds num_samples output_dir run_name
""".split())

PRUNE = {
    "final", "eval_result", "eval_results", "eval_results_organized",
    "eval_results_backfill", "exported_models", "wandb", ".git",
}


def read_json(path):
    with path.open(encoding="utf-8-sig") as f:
        doc = json.load(f)
    if not isinstance(doc, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return doc


def read_optional(path):
    try:
        return read_json(path)
    except (OSError, ValueError):
        return {}


def obj(x):
    return x if isinstance(x, dict) else {}


def positive_int(x):
    return type(x) is int and x > 0


def path_without_links(x):
    return Path(os.path.abspath(os.path.expanduser(str(x))))


def remap(path, mappings):
    path = path_without_links(path)
    for old, new in mappings:
        if path.is_relative_to(old):
            return (new / path.relative_to(old)).resolve()
    return path.resolve()


def checkpoint_identity(cfg, mappings):
    meta = obj(cfg.get("checkpoint_metadata"))
    fields = [cfg.get("checkpoint_dir"), meta.get("checkpoint_dir")]

    model = cfg.get("model_path")
    if isinstance(model, str) and CHECKPOINT.fullmatch(Path(model).name):
        fields.append(model)

    paths = set()
    for raw in fields:
        if raw is None or raw == "":
            continue
        if not isinstance(raw, str) or not Path(raw).is_absolute():
            return None
        paths.add(remap(raw, mappings))

    return next(iter(paths)) if len(paths) == 1 else None


def checkpoint_signature(path):
    """Return a lightweight snapshot, or None for missing/incomplete weights."""
    try:
        def stamp(p):
            stat = p.stat()
            if not p.is_file() or stat.st_size == 0:
                raise ValueError(f"not a nonempty file: {p}")
            return (p.name, stat.st_size, stat.st_mtime_ns, stat.st_ino)

        if not path.is_dir():
            return None

        fsdp = path / "pytorch_model_fsdp.bin"
        if fsdp.is_file():
            return [stamp(fsdp)]

        config = stamp(path / "config.json")

        for name in ("model.safetensors", "pytorch_model.bin"):
            p = path / name
            if p.is_file() and p.stat().st_size:
                return [config, stamp(p)]

        for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
            index = path / name
            weights = obj(read_optional(index).get("weight_map"))
            if not weights:
                continue
            names = list(weights.values())
            if any(
                not isinstance(n, str) or Path(n).name != n or n in {"", ".", ".."}
                for n in names
            ):
                continue
            try:
                return [config, stamp(index)] + [
                    stamp(path / n) for n in sorted(set(names))
                ]
            except (OSError, ValueError):
                continue
    except (OSError, ValueError):
        pass
    return None


def read_protocols(file):
    profiles = read_json(file)
    if not profiles:
        raise ValueError("no profiles in --protocols")

    for task, profile in profiles.items():
        match = obj(obj(profile).get("match"))
        env = obj(obj(profile).get("env"))
        if not match:
            raise ValueError(f"{task}: missing or empty match")
        if overlap := (set(match) & PER_RUN_FIELDS):
            raise ValueError(f"{task}: remove these fields from match: {sorted(overlap)}")
        required_env = REQUIRED_ENV - {"SPLIT", "EVAL_PROMPT_STYLE"} if task == "math" else REQUIRED_ENV
        if missing := required_env - set(env):

            raise ValueError(f"{task}: missing env keys: {sorted(missing)}")
        if any(
            not ENV_NAME.fullmatch(k) or k in RESERVED_ENV
            or not isinstance(v, str) or "\0" in v or not v.strip()
            for k, v in env.items()
        ):
            raise ValueError(f"{task}: invalid env key/value")
        if env["DRY_RUN"] != "0":
            raise ValueError(f"{task}: DRY_RUN must be '0'")

        try:
            seeds = [int(s) for s in env["SEEDS"].split()]
            samples = int(env["NUM_SAMPLES"])
            pass_k = [int(s) for s in env["PASS_K"].split()]
        except ValueError:
            raise ValueError(f"{task}: invalid SEEDS, NUM_SAMPLES or PASS_K") from None

        if (
            not seeds or len(seeds) != len(set(seeds))
            or samples < 1 or 1 not in pass_k
            or any(not 1 <= k <= samples for k in pass_k)
        ):
            raise ValueError(f"{task}: invalid SEEDS, NUM_SAMPLES or PASS_K")

    return profiles


def eval_index(roots, mappings):
    index = collections.defaultdict(list)
    issues = []
    seen = set()

    for root in roots:
        for path in sorted(root.rglob("evaluation_all.json")):
            parts = path.relative_to(root).parts[:-1]
            if any(
                p.endswith("_archive") or p in {"archive", "needs_review"}
                for p in parts
            ):
                continue
            path = path.resolve()
            if path in seen:
                continue
            seen.add(path)

            try:
                doc = read_json(path)
                cfg = obj(doc.get("evaluation_config"))
                ck = checkpoint_identity(cfg, mappings)
                if ck is None:
                    # Base models may not have checkpoint_dir.
                    if not cfg.get("is_base_model") and not path.parent.name.startswith("base_"):
                        issues.append({
                            "file": str(path), "status": "UNRESOLVED_EVAL_CHECKPOINT"
                        })
                    continue
                if not isinstance(doc.get("datasets"), list):
                    raise ValueError("datasets is not a list")
            except (OSError, ValueError, RuntimeError) as exc:
                issues.append({"file": str(path), "status": "BAD_EVAL", "detail": str(exc)})
                continue

            index[ck].append((path, cfg, doc["datasets"]))

    return index, issues


def rate(x):
    if isinstance(x, dict):
        x = x.get("mean")
    return x if type(x) in (float, int) and 0 <= x <= 1 else None


def coverage(index, ck, dataset, profile):
    env = profile["env"]
    wanted = {int(s) for s in env["SEEDS"].split()}
    samples = int(env["NUM_SAMPLES"])
    observations = collections.defaultdict(list)
    complete = []
    rejected = []

    for path, cfg, entries in index.get(ck, []):
        ds_entries = [
            x for x in entries
            if isinstance(x, dict) and x.get("dataset_alias") == dataset
        ]
        if len(ds_entries) != 1:
            if ds_entries:
                rejected.append({"file": str(path), "reason": "DUPLICATE_DATASET"})
            continue

        diff = [
            k for k, v in profile["match"].items()
            if k not in cfg or cfg[k] != v
        ]
        if diff or cfg.get("num_samples") != samples:
            rejected.append({
                "file": str(path), "reason": "PROFILE_MISMATCH",
                "fields": sorted(set(diff) | (
                    {"num_samples"} if cfg.get("num_samples") != samples else set()
                )),
            })
            continue

        ds = ds_entries[0]
        n = ds.get("num_examples")
        rows = ds.get("per_seed")
        declared = ds.get("seeds", cfg.get("seeds"))
        if (
            not positive_int(n) or not isinstance(rows, list)
            or (
                declared is not None and (
                    not isinstance(declared, list)
                    or any(type(s) is not int for s in declared)
                    or len(declared) != len(set(declared))
                    or not set(declared).issubset(wanted)
                )
            )
        ):
            rejected.append({"file": str(path), "reason": "INVALID_DATASET_METADATA"})
            continue

        by_seed = collections.defaultdict(list)
        for row in rows:
            if isinstance(row, dict) and type(row.get("seed")) is int:
                by_seed[row["seed"]].append(row)

        valid = set()
        for seed in wanted:
            copies = by_seed.get(seed, [])
            for row in copies:
                if row.get("num_samples", samples) != samples:
                    continue
                if row.get("num_examples", n) != n:
                    continue
                greedy = rate(row.get("greedy_acc"))
                pass1 = rate(obj(row.get("pass_at_k")).get("1"))
                if greedy is None or pass1 is None:
                    continue
                observations[seed].append((n, greedy, pass1, str(path)))
                if len(copies) == 1:
                    valid.add(seed)

        declared_complete = declared is None or set(declared) == wanted
        if valid == wanted and len(rows) == len(wanted) and declared_complete:
            complete.append(str(path))
        else:
            rejected.append({
                "file": str(path), "reason": "INCOMPLETE_PER_SEED",
                "missing_or_invalid_seeds": sorted(wanted - valid),
            })

    conflicts = {}
    for seed, obs in observations.items():
        ns, greedy, pass1, _ = zip(*obs)
        if (
            len(set(ns)) > 1 or max(greedy) - min(greedy) > TOL
            or max(pass1) - min(pass1) > TOL
        ):
            conflicts[str(seed)] = sorted({x[3] for x in obs})

    if conflicts:
        return {"status": "CONFLICT", "seeds": conflicts, "rejected": rejected}
    if complete:
        return {"status": "COMPLETE", "source": complete[0], "rejected": rejected}
    return {"status": "MISSING_OR_INCOMPLETE", "rejected": rejected}


def run_metadata(run, filenames):
    candidates = []
    for name in filenames:
        if name.startswith("run_meta_") and name.endswith(".json"):
            p = run / name
            try:
                candidates.append((p.stat().st_mtime_ns, p))
            except OSError:
                continue
    for _, p in sorted(candidates, reverse=True):
        args = obj(read_optional(p).get("args"))
        if args:
            return args, str(p)
    return {}, None


def targets_for_run(run, children, run_args, manifest, args, mappings):
    if args.step is not None:
        return [(run / f"checkpoint-{args.step}", args.step, "explicit_step")]

    if args.all_checkpoints:
        return [
            (run / name, int(CHECKPOINT.fullmatch(name)[1]), "on_disk")
            for name in children if CHECKPOINT.fullmatch(name)
        ]

    if manifest.get("checkpoint_is_final_step") is True:
        step = manifest.get("checkpoint_step")
        raw = manifest.get("final_checkpoint")

        if isinstance(raw, str) and raw.strip():
            p = Path(raw)
            # Absolute paths can be relocated. Relative paths can be run-
            # relative or project-relative, but must resolve inside this run.
            if p.is_absolute():
                probes = [remap(p, mappings)]
            else:
                # A manifest can store a path relative to the project
                # that originally created it, e.g. stdo_trl_runs/<run>/...
                probes = [remap(Path.cwd() / p, mappings)]
                for old, _ in mappings:
                    if p.parts and p.parts[0] == old.name:
                        probes.append(remap(old.parent / p, mappings))

                # Only interpret actual run-local forms as relative to run.
                # Do not prepend run to stdo_trl_runs/<run>/checkpoint-N.
                if len(p.parts) == 1 or (p.parts and p.parts[0] == "final"):
                    probes.append(remap(run / p, mappings))

            inside = list(dict.fromkeys(
                q for q in probes if q.is_relative_to(run) and q != run
            ))
            live = [q for q in inside if q.is_dir()]
            chosen = live if live else inside

            if len(chosen) == 1:
                ck = chosen[0]
                token = CHECKPOINT.fullmatch(ck.name)
                named_step = int(token[1]) if token else None
                if positive_int(step) and named_step not in (None, step):
                    return []
                step = step if positive_int(step) else named_step
                if positive_int(step):
                    return [(ck, step, "final_manifest")]

        # The manifest may refer to a path no longer accessible on this host.
        # Use the recorded step, never a different step.
        if positive_int(step):
            return [(run / f"checkpoint-{step}", step, "final_manifest_step")]

    step = run_args.get("max_steps")
    if positive_int(step):
        return [(run / f"checkpoint-{step}", step, "planned_final_step")]
    return []


def scan_runs(roots, prune_paths, pattern):
    seen = set()
    for root in roots:
        for here, dirs, files in os.walk(root, followlinks=False):
            run = Path(here)
            if run in seen:
                dirs[:] = []
                continue
            seen.add(run)

            if re.search(r"(^|[_.-])smoke", run.name, re.I):
                dirs[:] = []
                continue

            children = [
                name for name in sorted(dirs)
                if not (run / name).is_symlink()
            ]
            dirs[:] = [
                name for name in children
                if name not in PRUNE and not CHECKPOINT.fullmatch(name)
                and not name.endswith("_archive")
                and (run / name).resolve() not in prune_paths
            ]

            if pattern and not pattern.search(str(run)):
                continue

            train, meta_file = run_metadata(run, files)
            manifest = read_optional(run / "final" / "FINAL_CHECKPOINT.json")
            if meta_file or manifest or any(CHECKPOINT.fullmatch(n) for n in children):
                yield run, children, train, meta_file, manifest


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:20]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", type=Path, default=[Path("stdo_trl_runs1")])
    ap.add_argument("--existing-evals", nargs="+", type=Path,
                    default=[Path("eval_results_organized")])
    ap.add_argument("--evals", type=Path, default=Path("eval_results_backfill"))
    ap.add_argument("--protocols", type=Path, default=Path("eval_protocols.json"))
    ap.add_argument("--root-map", action="append", default=[], metavar="OLD=NEW")
    ap.add_argument("--datasets", nargs="+", default=["math500", "amc23", "aime24"])
    ap.add_argument("--only", help="regex on the current run path")
    selection = ap.add_mutually_exclusive_group()
    selection.add_argument("--step", type=int)
    selection.add_argument("--all-checkpoints", action="store_true")
    ap.add_argument("--plan", type=Path,
                    default=Path("analysis_out/missing_evaluations_general.json"))
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="max submitted jobs; 0 = no limit")
    ap.add_argument("--time", default="02:00:00")
    ap.add_argument("--mem", default="128G")
    ap.add_argument("--cpus", type=int, default=8)
    args = ap.parse_args()

    if args.limit < 0 or args.cpus < 1 or (args.step is not None and args.step < 0):
        ap.error("invalid --limit, --cpus, or --step")
    if any(not DATASET.fullmatch(x) for x in args.datasets):
        ap.error("invalid dataset alias")

    project = Path.cwd().resolve()
    eval_root = args.evals.resolve()
    run_roots = sorted({p.resolve() for p in args.runs})
    old_evals = sorted({p.resolve() for p in args.existing_evals})
    if any(not p.is_dir() for p in [*run_roots, *old_evals]):
        ap.error("all --runs and --existing-evals directories must exist")
    if any(p == eval_root or p.is_relative_to(eval_root) or eval_root.is_relative_to(p)
           for p in old_evals):
        ap.error("--evals must be separate from --existing-evals")

    mappings = []
    try:
        pattern = re.compile(args.only) if args.only else None
        profiles = read_protocols(args.protocols)
        for spec in args.root_map:
            old, sep, new = spec.partition("=")
            if not sep or not old or not new:
                raise ValueError("--root-map needs OLD=NEW")
            dest = Path(new).expanduser().resolve()
            if not dest.is_dir():
                raise ValueError(f"root-map destination does not exist: {dest}")
            mappings.append((path_without_links(old), dest))
        if len({old for old, _ in mappings}) != len(mappings):
            raise ValueError("repeated OLD path in --root-map")
        mappings.sort(key=lambda pair: len(pair[0].parts), reverse=True)
    except (ValueError, OSError, re.error) as exc:
        ap.error(str(exc))

    roots = [*old_evals, eval_root]
    index, eval_issues = eval_index(roots, mappings)
    audit, jobs = [], []
    seen_checkpoints = set()

    for run, children, train, meta_file, manifest in scan_runs(
        run_roots, set(roots), pattern
    ):
        base = {"run": str(run), "run_meta": meta_file}
        targets = targets_for_run(run, children, train, manifest, args, mappings)
        if not targets:
            audit.append({
                **base, "status": (
                    "NO_ON_DISK_CHECKPOINTS" if args.all_checkpoints
                    else "NO_VERIFIABLE_TARGET_STEP"
                ),
            })
            continue

        task = train.get("dataset_type")
        model = train.get("model_name")

        for ck, step, kind in targets:
            ck = ck.resolve()
            row = {**base, "checkpoint": str(ck), "checkpoint_step": step,
                   "checkpoint_kind": kind, "task": task, "model": model}

            if not ck.is_relative_to(run):
                audit.append({**row, "status": "CHECKPOINT_OUTSIDE_RUN"})
                continue
            if ck in seen_checkpoints:
                continue
            seen_checkpoints.add(ck)

            profile = profiles.get(task) if isinstance(task, str) else None
            if task not in ("math", "mbpp") or profile is None:
                audit.append({**row, "status": "NO_APPROVED_PROTOCOL"})
                continue

            datasets = ["mbpp"] if task == "mbpp" else list(dict.fromkeys(args.datasets))
            checks = {ds: coverage(index, ck, ds, profile) for ds in datasets}
            missing = [ds for ds, r in checks.items() if r["status"] == "MISSING_OR_INCOMPLETE"]
            conflicts = [ds for ds, r in checks.items() if r["status"] == "CONFLICT"]
            sig = checkpoint_signature(ck)
            row.update(coverage=checks, missing=missing, conflicts=conflicts,
                       weights_available=sig is not None)

            if not missing:
                status = "NEEDS_REVIEW" if conflicts else "HAVE_RESULTS"
            elif sig is None:
                status = "CHECKPOINT_UNUSABLE" if ck.is_dir() else "CHECKPOINT_MISSING"
            elif not isinstance(model, str) or not model.strip():
                status = "UNKNOWN_MODEL"
            else:
                status = "TODO"
            audit.append({**row, "status": status})
            if status != "TODO":
                continue

            env = {
                **profile["env"], "PROJECT_DIR": str(project),
                "RUN_DIR": str(ck), "BASE_MODEL": model,
            }
            key = digest([str(ck), step, env, profile["match"], sig])
            jobs.append({
                **row, "key": key, "env": env, "weight_signature": sig,
                "script": "scripts/run_eval_code.sh" if task == "mbpp" else "scripts/run_eval.sh",
                "dest": str(eval_root / key),
            })

    args.plan.parent.mkdir(parents=True, exist_ok=True)
    args.plan.write_text(
        json.dumps(
            {"audit": audit, "jobs": jobs, "eval_index_issues": eval_issues},
            ensure_ascii=False, indent=2,
        ) + "\n", encoding="utf-8",
    )
    print(dict(collections.Counter(r["status"] for r in audit)), flush=True)
    print(f"Plan: {args.plan} | jobs: {len(jobs)} | eval issues: {len(eval_issues)}")
    if not args.submit or not jobs:
        return

    for script in {p["script"] for p in jobs}:
        if not (project / script).is_file():
            ap.error(f"run from project root; missing {script}")

    eval_root.mkdir(parents=True, exist_ok=True)
    (project / "logs").mkdir(exist_ok=True)
    with (eval_root / ".grapo_eval_submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)

        try:
            active = set(subprocess.check_output(
                ["squeue", "-u", getpass.getuser(), "-h", "-o", "%100j"],
                text=True,
            ).split())
        except (OSError, subprocess.CalledProcessError) as exc:
            raise SystemExit(f"Cannot check Slurm queue; nothing submitted: {exc}")

        # Results may have arrived while waiting for the lock.
        index, _ = eval_index(roots, mappings)
        sent = 0

        for job in jobs:
            ck = Path(job["checkpoint"])
            name = "GE_" + job["key"]
            if name in active:
                print("[SKIP active]", name)
                continue

            profile = profiles[job["task"]]
            missing = [
                ds for ds in job["missing"]
                if coverage(index, ck, ds, profile)["status"] == "MISSING_OR_INCOMPLETE"
            ]
            if not missing:
                continue

            # The checkpoint may have been deleted or changed after planning.
            current_sig = checkpoint_signature(ck)
            if current_sig is None or current_sig != job["weight_signature"]:
                print("[SKIP checkpoint missing or changed]", ck)
                continue

            attempt = Path(job["dest"]) / f"attempt-{time.time_ns()}"
            env = dict(os.environ)
            env.pop("CUDA_VISIBLE_DEVICES", None)
            # Avoid inheriting a stale optional override from the submit shell.
            env.pop("SBATCH_EXPORT", None)
            env.update(job["env"])
            env.update(
                DATASETS=" ".join(missing),
                OUTPUT_DIR=str(attempt),
                EXPORT_DIR=str(project / "exported_models" / "grapo_missing"
                               / job["key"] / attempt.name),
            )
            cmd = [
                "sbatch", "--parsable", "--export=ALL",
                f"--job-name={name}", f"--time={args.time}",
                f"--mem={args.mem}", f"--cpus-per-task={args.cpus}",
                job["script"],
            ]
            try:
                job_id = subprocess.check_output(cmd, env=env, text=True).strip()
            except (OSError, subprocess.CalledProcessError) as exc:
                raise SystemExit(f"Submission failed for {ck}; stopping: {exc}")

            active.add(name)
            with (eval_root / "grapo_eval_submissions.jsonl").open(
                "a", encoding="utf-8"
            ) as f:
                f.write(json.dumps({
                    "job_id": job_id, "checkpoint": str(ck),
                    "checkpoint_step": job["checkpoint_step"],
                    "datasets": missing, "output": str(attempt),
                    "protocol_env": job["env"],
                }) + "\n")
            print(job_id, ck, missing, flush=True)

            sent += 1
            if args.limit and sent >= args.limit:
                break


if __name__ == "__main__":
    main()
