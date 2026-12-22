#!/usr/bin/env python3
"""
Length-bias analysis for GRAPO / STDO (reviewer B: "could sequence averaging bias the
policy toward longer or shorter reasoning?"; checklist L2 / L3).

Inputs (any mix; all optional except --run):
  --run LABEL=EVAL_DIR       directory written by evaluate_reasoning.py / evaluate_code.py,
                             containing <dataset>_seed<S>_examples.json files
  --train_run LABEL=RUN_DIR  training run directory (train_log.jsonl) for length trends

Outputs (in --out_dir):
  length_overall.csv        mean / median / p90 tokens, truncation, accuracy per run
  length_buckets.csv        accuracy, truncation and mean length per response-length bucket
                            (bucket edges shared by all runs; 95% CI = bootstrap over PROMPTS)
  length_within_prompt.csv  within-prompt association between length and correctness
                            (removes prompt difficulty): mean point-biserial r,
                            mean (len_correct - len_incorrect), share of prompts where
                            correct answers are shorter, with bootstrap CIs over prompts
  length_trend.csv          training-time mean completion length and the logged
                            length-advantage / length-delta correlations, binned by step
  length_analysis.json, length_report.md
"""
import argparse
import csv
import glob
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


# ───────────────────────── loading ─────────────────────────
def parse_labeled(items):
    out = []
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"expected LABEL=PATH, got {item!r}")
        label, path = item.split("=", 1)
        out.append((label, path))
    return out


def load_eval_run(directory, dataset):
    """-> {example_id: {"tokens": [...], "correct": [...], "truncated": [...]}} pooled over seeds."""
    pattern = str(Path(directory) / f"{dataset}_seed*_examples.json")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"no files match {pattern}")
    pooled = defaultdict(lambda: {"tokens": [], "correct": [], "truncated": []})
    for path in files:
        with open(path, encoding="utf-8") as file:
            data = json.load(file)
        for example in data["examples"]:
            slot = pooled[str(example["example_id"])]
            for sample in example["samples"]:
                slot["tokens"].append(float(sample["tokens"]))
                slot["correct"].append(float(sample["correct"]))
                slot["truncated"].append(float(sample.get("truncated", 0)))
    return dict(pooled), len(files)


# ───────────────────────── statistics ─────────────────────────
def choose_edges(runs, explicit, quantiles=(0.25, 0.5, 0.75)):
    if explicit:
        edges = sorted(set(float(e) for e in explicit))
    else:
        pooled = np.concatenate([np.asarray(slot["tokens"]) for run in runs.values() for slot in run.values()])
        edges = sorted(set(float(round(q)) for q in np.quantile(pooled, quantiles)))
    return [-math.inf] + edges + [math.inf]


def bucket_label(lo, hi):
    if lo == -math.inf:
        return f"<= {int(hi)}"
    if hi == math.inf:
        return f"> {int(lo)}"
    return f"({int(lo)}, {int(hi)}]"


def per_prompt_bucket_arrays(run, edges):
    """Arrays of shape (n_buckets, n_prompts): sum correct, count, sum truncated, sum tokens."""
    nb, ids = len(edges) - 1, sorted(run)
    shape = (nb, len(ids))
    S, C, T, L = (np.zeros(shape) for _ in range(4))
    for p, example_id in enumerate(ids):
        slot = run[example_id]
        tokens = np.asarray(slot["tokens"])
        bucket = np.searchsorted(np.asarray(edges[1:-1]), tokens, side="left")  # (lo, hi]
        for b in range(nb):
            sel = bucket == b
            if sel.any():
                S[b, p] = np.asarray(slot["correct"])[sel].sum()
                T[b, p] = np.asarray(slot["truncated"])[sel].sum()
                L[b, p] = tokens[sel].sum()
                C[b, p] = sel.sum()
    return S, C, T, L


def bootstrap_ratio(num, den, n_boot, rng):
    """Cluster bootstrap over prompts of sum(num)/sum(den) per bucket -> (est, lo, hi)."""
    nb, P = num.shape
    est = np.where(den.sum(1) > 0, num.sum(1) / np.maximum(den.sum(1), 1), np.nan)
    if P < 2 or n_boot <= 0:
        return est, np.full(nb, np.nan), np.full(nb, np.nan)
    idx = rng.integers(0, P, size=(n_boot, P))
    n_s = num[:, idx].sum(axis=2)
    d_s = den[:, idx].sum(axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratios = np.where(d_s > 0, n_s / d_s, np.nan)
    lo = np.nanpercentile(ratios, 2.5, axis=1)
    hi = np.nanpercentile(ratios, 97.5, axis=1)
    return est, lo, hi


def within_prompt(run):
    """Per prompt with BOTH correct and incorrect samples and varying length."""
    r_list, d_list = [], []
    for slot in run.values():
        tokens = np.asarray(slot["tokens"])
        correct = np.asarray(slot["correct"])
        if correct.sum() == 0 or correct.sum() == len(correct) or tokens.std() == 0:
            continue
        r_list.append(float(np.corrcoef(tokens, correct)[0, 1]))
        d_list.append(float(tokens[correct == 1].mean() - tokens[correct == 0].mean()))
    return np.asarray(r_list), np.asarray(d_list)


def boot_mean_ci(values, n_boot, rng):
    values = np.asarray(values, dtype=float)
    if len(values) < 2 or n_boot <= 0:
        return (float(values.mean()) if len(values) else float("nan")), float("nan"), float("nan")
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ───────────────────────── training trend ─────────────────────────
def load_trend(run_dir, bin_size):
    path = Path(run_dir) / "train_log.jsonl"
    by_step = {}
    with open(path, encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("event") == "step_log" and "step" in row and ("reward" in row or "grad_norm" in row):
                by_step[int(row["step"])] = row
    bins = defaultdict(list)
    for step in sorted(by_step):
        bins[(step - 1) // bin_size].append(by_step[step])
    keys = {
        "mean_length": ("completions/mean_length", "cmp_seq_len"),
        "reward": ("reward",),
        "corr_len_adv": ("cmp_corr_len_adv",),
        "corr_len_delta": ("cmp_corr_len_delta",),
        "delta_abs_short": ("cmp_delta_abs_short",),
        "delta_abs_long": ("cmp_delta_abs_long",),
    }
    rows = []
    for b in sorted(bins):
        rec = {"step_start": b * bin_size + 1, "step_end": (b + 1) * bin_size, "n_steps": len(bins[b])}
        for name, candidates in keys.items():
            vals = []
            for row in bins[b]:
                for key in candidates:
                    v = row.get(key)
                    if isinstance(v, (int, float)) and math.isfinite(v):
                        vals.append(float(v))
                        break
            rec[name] = float(np.mean(vals)) if vals else None
        rows.append(rec)
    return rows


# ───────────────────────── main ─────────────────────────
def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", default=[], help="LABEL=EVAL_DIR (repeatable)")
    p.add_argument("--dataset", default="math500")
    p.add_argument("--train_run", action="append", default=[], help="LABEL=RUN_DIR (repeatable)")
    p.add_argument("--out_dir", default="length_analysis")
    p.add_argument("--edges", nargs="*", type=float, default=None,
                   help="bucket edges in tokens (default: pooled quartiles, shared by all runs)")
    p.add_argument("--n_boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--trend_bin", type=int, default=50)
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    runs, n_files = {}, {}
    for label, directory in parse_labeled(a.run):
        runs[label], n_files[label] = load_eval_run(directory, a.dataset)

    result = {"dataset": a.dataset, "overall": [], "buckets": [], "within_prompt": [], "trend": []}

    if runs:
        edges = choose_edges(runs, a.edges)
        result["edges"] = [None if not math.isfinite(e) else e for e in edges]

        for label, run in runs.items():
            tokens = np.concatenate([np.asarray(s["tokens"]) for s in run.values()])
            correct = np.concatenate([np.asarray(s["correct"]) for s in run.values()])
            trunc = np.concatenate([np.asarray(s["truncated"]) for s in run.values()])
            result["overall"].append({
                "run": label, "n_prompts": len(run), "n_samples": int(len(tokens)),
                "n_seed_files": n_files[label], "mean_tokens": float(tokens.mean()),
                "median_tokens": float(np.median(tokens)), "p90_tokens": float(np.quantile(tokens, 0.9)),
                "truncated_fraction": float(trunc.mean()), "accuracy": float(correct.mean()),
                "mean_tokens_correct": float(tokens[correct == 1].mean()) if (correct == 1).any() else None,
                "mean_tokens_incorrect": float(tokens[correct == 0].mean()) if (correct == 0).any() else None,
            })

            S, C, T, L = per_prompt_bucket_arrays(run, edges)
            acc, acc_lo, acc_hi = bootstrap_ratio(S, C, a.n_boot, rng)
            tr, _, _ = bootstrap_ratio(T, C, 0, rng)
            ml, _, _ = bootstrap_ratio(L, C, 0, rng)
            for b in range(len(edges) - 1):
                result["buckets"].append({
                    "run": label, "bucket": bucket_label(edges[b], edges[b + 1]),
                    "n_samples": int(C[b].sum()), "share_of_samples": float(C[b].sum() / C.sum()),
                    "accuracy": None if np.isnan(acc[b]) else float(acc[b]),
                    "acc_ci95_lo": None if np.isnan(acc_lo[b]) else float(acc_lo[b]),
                    "acc_ci95_hi": None if np.isnan(acc_hi[b]) else float(acc_hi[b]),
                    "truncated_fraction": None if np.isnan(tr[b]) else float(tr[b]),
                    "mean_tokens": None if np.isnan(ml[b]) else float(ml[b]),
                })

            r_vals, d_vals = within_prompt(run)
            r_m, r_lo, r_hi = boot_mean_ci(r_vals, a.n_boot, rng)
            d_m, d_lo, d_hi = boot_mean_ci(d_vals, a.n_boot, rng)
            result["within_prompt"].append({
                "run": label, "n_mixed_prompts": int(len(r_vals)),
                "mean_point_biserial_r": r_m, "r_ci95_lo": r_lo, "r_ci95_hi": r_hi,
                "mean_len_correct_minus_incorrect": d_m, "d_ci95_lo": d_lo, "d_ci95_hi": d_hi,
                "share_correct_shorter": float((d_vals < 0).mean()) if len(d_vals) else float("nan"),
            })

    for label, directory in parse_labeled(a.train_run):
        for rec in load_trend(directory, a.trend_bin):
            result["trend"].append({"run": label, **rec})

    write_csv(out / "length_overall.csv", result["overall"],
              ["run", "n_prompts", "n_samples", "n_seed_files", "mean_tokens", "median_tokens", "p90_tokens",
               "truncated_fraction", "accuracy", "mean_tokens_correct", "mean_tokens_incorrect"])
    write_csv(out / "length_buckets.csv", result["buckets"],
              ["run", "bucket", "n_samples", "share_of_samples", "accuracy", "acc_ci95_lo", "acc_ci95_hi",
               "truncated_fraction", "mean_tokens"])
    write_csv(out / "length_within_prompt.csv", result["within_prompt"],
              ["run", "n_mixed_prompts", "mean_point_biserial_r", "r_ci95_lo", "r_ci95_hi",
               "mean_len_correct_minus_incorrect", "d_ci95_lo", "d_ci95_hi", "share_correct_shorter"])
    write_csv(out / "length_trend.csv", result["trend"],
              ["run", "step_start", "step_end", "n_steps", "mean_length", "reward", "corr_len_adv",
               "corr_len_delta", "delta_abs_short", "delta_abs_long"])
    (out / "length_analysis.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    lines = [f"# Length analysis ({a.dataset})", ""]
    if result["overall"]:
        lines += ["| run | mean tok | median | p90 | truncated | accuracy | within-prompt r [95%] | "
                  "len(correct)-len(incorrect) | correct shorter |", "|---|---|---|---|---|---|---|---|---|"]
        wp = {w["run"]: w for w in result["within_prompt"]}
        for o in result["overall"]:
            w = wp[o["run"]]
            lines.append(
                f"| {o['run']} | {o['mean_tokens']:.0f} | {o['median_tokens']:.0f} | {o['p90_tokens']:.0f} | "
                f"{o['truncated_fraction']:.3f} | {o['accuracy']:.3f} | "
                f"{w['mean_point_biserial_r']:.3f} [{w['r_ci95_lo']:.3f}, {w['r_ci95_hi']:.3f}] "
                f"(n={w['n_mixed_prompts']}) | {w['mean_len_correct_minus_incorrect']:.1f} | "
                f"{w['share_correct_shorter']:.3f} |")
        shown = ["-inf" if i == 0 else "inf" if i == len(result["edges"]) - 1 else str(int(e))
                 for i, e in enumerate(result["edges"])]
        lines += ["", "Bucket edges (tokens): " + ", ".join(shown), ""]
    Path(out / "length_report.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"runs: {len(runs)} | train runs: {len(parse_labeled(a.train_run))} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())