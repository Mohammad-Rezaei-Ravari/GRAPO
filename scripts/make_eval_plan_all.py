#!/usr/bin/env python3
"""
Plan a one-dataset / one-seed / one-sample MATH-500 evaluation of EVERY run.

  python scripts/make_eval_plan_all.py --runs_dir stdo_trl_runs --eval_dir eval_results \
      --out_dir eval_plan --shard_size 8
Writes eval_plan/all.tsv and eval_plan/shard_000.txt, shard_001.txt, ...
Each shard line: run <TAB> checkpoint_dir <TAB> base_model <TAB> checkpoint_step
Runs that already have math500 results (any earlier eval folder) are skipped unless --redo.
Runs without a final checkpoint use the latest checkpoint-N (disable with --no_latest).
"""
import argparse, glob, json, math, os, re
from pathlib import Path


def read_json(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def usable(d):
    d = Path(d)
    return d.is_dir() and ((d / "pytorch_model_fsdp.bin").exists() or (d / "config.json").exists())


def final_checkpoint(run):
    m = read_json(run / "final" / "FINAL_CHECKPOINT.json")
    v = m.get("final_checkpoint")
    if not v:
        return None
    raw = Path(v).expanduser()
    cands = [raw] if raw.is_absolute() else [Path.cwd() / raw, run / raw, run.parent.parent / raw, run / raw.name]
    for c in cands:
        if usable(c):
            return c.resolve()
    return None


def latest_checkpoint(run):
    best = None
    for d in run.glob("checkpoint-*"):
        m = re.match(r"checkpoint-(\d+)$", d.name)
        if m and usable(d) and (best is None or int(m.group(1)) > best[0]):
            best = (int(m.group(1)), d.resolve())
    return best[1] if best else None


def has_math500(eval_dir, run):
    ed = Path(eval_dir)
    if not ed.is_dir():
        return None
    for d in ed.iterdir():
        if d.is_dir() and (d.name == run or d.name.startswith(run + "_")) and (d / "math500_summary.json").exists():
            return str(d)
    return None


def step_of(ckpt):
    m = re.search(r"checkpoint-(\d+)", str(ckpt))
    if m:
        return int(m.group(1))
    s = read_json(Path(ckpt) / "trainer_state.json").get("global_step")
    return int(s) if isinstance(s, (int, float)) else -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", default="stdo_trl_runs")
    ap.add_argument("--eval_dir", default="eval_results")
    ap.add_argument("--out_dir", default="eval_plan")
    ap.add_argument("--pattern", default="main_*")
    ap.add_argument("--model_filter", default="1.5B", help="substring of base model name (single-GPU 1.5B by default)")
    ap.add_argument("--shard_size", type=int, default=8)
    ap.add_argument("--no_latest", action="store_true")
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, counts = [], {}
    for run in sorted(Path(a.runs_dir).glob(a.pattern)):
        if not run.is_dir():
            continue
        metas = sorted(run.glob("run_meta_*.json"), key=lambda p: p.stat().st_mtime)
        base = (read_json(metas[-1]).get("args", {}) if metas else {}).get("model_name")
        status = "ok"
        ckpt = final_checkpoint(run)
        kind = "final"
        if ckpt is None and not a.no_latest:
            ckpt, kind = latest_checkpoint(run), "latest"
        if not base:
            status = "no_base_model"
        elif a.model_filter and a.model_filter not in str(base):
            status = "other_model"
        elif ckpt is None:
            status = "no_checkpoint"
        elif not a.redo and has_math500(a.eval_dir, run.name):
            status = "have_eval"
        counts[status] = counts.get(status, 0) + 1
        rows.append((run.name, status, str(ckpt or ""), kind, base or "", step_of(ckpt) if ckpt else ""))
    with open(out / "all.tsv", "w") as f:
        f.write("run\tstatus\tcheckpoint\tkind\tbase_model\tstep\n")
        for r in rows:
            f.write("\t".join(map(str, r)) + "\n")
    todo = [r for r in rows if r[1] == "ok"]
    n_shards = math.ceil(len(todo) / a.shard_size) if todo else 0
    for old in out.glob("shard_*.txt"):
        old.unlink()
    for i in range(n_shards):
        with open(out / ("shard_%03d.txt" % i), "w") as f:
            for r in todo[i * a.shard_size:(i + 1) * a.shard_size]:
                f.write("\t".join([r[0], r[2], r[4], str(r[5])]) + "\n")
    print("status counts:", counts)
    print("to evaluate: %d runs in %d shards -> sbatch --array=0-%d scripts/run_eval_shard.sh" % (len(todo), n_shards, max(n_shards - 1, 0)))


if __name__ == "__main__":
    main()
