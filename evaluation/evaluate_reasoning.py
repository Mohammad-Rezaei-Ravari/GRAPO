#!/usr/bin/env python3
"""
Reviewer-ready reasoning evaluation.

Capabilities:
- Resolves new FSDP checkpoint-only GRAPO outputs.
- Optionally exports an FSDP checkpoint into HF/vLLM format.
- Evaluates multiple math benchmarks and multiple sampling seeds.
- Computes greedy accuracy, pass@k, majority@k (equivalence-clustered),
  response lengths, truncation rates.
- Confidence intervals are bootstrapped over EXAMPLES (not over seeds).
  The across-seed std only reflects decoding-seed variability.
- Uses the exact training prompt template (stdo_trl.data.adapters).

Examples:
  python evaluation/evaluate_reasoning.py \
    --run_dir stdo_trl_runs/math_Llama-3.1-8B-Instruct_grapo_sat_s42 \
    --base_model meta-llama/Llama-3.1-8B-Instruct \
    --export_dir exported_models/llama8b_grapo_sat_s42 \
    --datasets math500 aime24 \
    --seeds 11 29 37 \
    --num_samples 16 \
    --pass_k 1 5 10 16 \
    --temperature 0.7 \
    --output_dir eval_results/llama8b_grapo_sat_s42
"""

import argparse
import csv
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from datasets import Dataset, load_dataset
from math_verify import parse, verify
from tqdm import tqdm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.checkpoint_io import (
    copy_run_metadata,
    export_fsdp_checkpoint,
    find_training_metadata,
    resolve_checkpoint,
)

# Single source of truth: the training prompt. Failing loudly on import
# error is intentional, so eval can never silently use a different prompt.
from stdo_trl.data.adapters import MATH_PROMPT_TEMPLATE


DATASET_SPECS = {
    "math500": {
        "hf": "math-ai/math500",
        "split": "test",
        "question_cols": ("problem", "question", "Question"),
        "answer_cols": ("answer", "final_answer", "solution"),
    },
    "aime24": {
        "hf": "realtreetune/aime24",
        "split": "train",
        "question_cols": ("problem", "question", "Question"),
        "answer_cols": ("answer", "final_answer", "solution"),
    },
    "aime23_24": {
        "hf": "GY2233/AIME-2023-2024",
        "split": "train",
        "question_cols": ("problem", "question", "Question"),
        "answer_cols": ("answer", "final_answer", "solution"),
    },
    "aime25": {
        "hf": "math-ai/aime25",
        "split": "test",
        "question_cols": ("problem", "question", "Question"),
        "answer_cols": ("answer", "final_answer", "solution"),
    },
    "amc23": {
        "hf": "math-ai/amc23",
        "split": "test",
        "question_cols": ("problem", "question", "Question"),
        "answer_cols": ("answer", "final_answer", "solution"),
    },
    "olympiadbench": {
        "hf": "math-ai/olympiadbench",
        "split": "test",
        "question_cols": ("problem", "question", "Question"),
        "answer_cols": ("answer", "final_answer", "solution"),
    },
    "minervamath": {
        "hf": "math-ai/minervamath",
        "split": "test",
        "question_cols": ("problem", "question", "Question"),
        "answer_cols": ("answer", "final_answer", "solution"),
    },
}


def json_safe(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.item() if value.numel() == 1 else value.tolist()
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


# ---- provenance-v1 ----
def _checkpoint_step_from_path(path):
    m = re.search(r"checkpoint-(\d+)", str(path or ""))
    return int(m.group(1)) if m else None


def _git_commit_of(root):
    import subprocess
    try:
        return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def _package_versions():
    from importlib import metadata
    out = {}
    for name in ("vllm", "torch", "transformers", "math-verify", "datasets"):
        try:
            out[name] = metadata.version(name)
        except Exception:
            out[name] = None
    return out


def save_json(path: Path, value: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(json_safe(value), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def find_col(dataset: Dataset, candidates: Iterable[str]) -> str:
    for name in candidates:
        if name in dataset.column_names:
            return name
    raise ValueError(
        f"None of {tuple(candidates)} found. Columns: {dataset.column_names}"
    )


def load_benchmark(name: str, cache_dir: Optional[str], max_examples: Optional[int]):
    if name not in DATASET_SPECS:
        raise ValueError(
            f"Unknown dataset alias {name!r}. "
            f"Available: {sorted(DATASET_SPECS)}"
        )

    spec = DATASET_SPECS[name]

    from datasets import get_dataset_split_names

    try:
        available_splits = get_dataset_split_names(
            spec["hf"],
            cache_dir=cache_dir,
        )
        print(
            f"[eval] Available splits for {spec['hf']}: "
            f"{available_splits}"
        )
    except Exception as exc:
        print(
            f"[eval] Could not query remote split names for "
            f"{spec['hf']}: {exc!r}"
        )

    requested_split = spec["split"]
    split_candidates = [requested_split]

    for fallback in ("test", "validation", "train"):
        if fallback not in split_candidates:
            split_candidates.append(fallback)

    ds = None
    split_errors = []

    for split in split_candidates:
        try:
            ds = load_dataset(
                spec["hf"],
                split=split,
                cache_dir=cache_dir,
            )
            print(
                f"[eval] Loaded {spec['hf']} split={split} "
                f"({len(ds)} examples)"
            )
            break
        except ValueError as exc:
            message = str(exc)
            split_errors.append(f"{split}: {message}")

            if "Unknown split" not in message:
                raise
        except Exception:
            raise

    if ds is None:
        raise ValueError(
            f"Could not load any valid split for {spec['hf']}.\n"
            + "\n".join(split_errors)
        )

    # Keep compatibility with an old aggregate AIME dataset.
    if "Dataset_Source" in ds.column_names and name.startswith("aime"):
        source = "aime23" if name == "aime23_24" else None
        if source:
            ds = ds.filter(lambda row: row["Dataset_Source"] == source)

    if max_examples is not None and max_examples > 0:
        ds = ds.select(range(min(max_examples, len(ds))))

    question_col = find_col(ds, spec["question_cols"])
    answer_col = find_col(ds, spec["answer_cols"])

    rows = []
    for idx, row in enumerate(ds):
        rows.append(
            {
                "example_id": str(row.get("id", row.get("uid", idx))),
                "question": str(row[question_col]),
                "gold_answer": str(row[answer_col]),
            }
        )

    return rows, spec


def build_prompt(tokenizer, question: str, use_chat_template: bool):
    # Identical to the training prompt (stdo_trl.data.adapters).
    import os as _os
    from stdo_trl.data.adapters import _math_template
    text = _math_template(_os.environ.get("EVAL_PROMPT_STYLE", "legacy")).format(problem=question)

    # Training passes a plain string prompt to GRPOTrainer (no chat
    # template), so the default here is also no chat template.
    if not use_chat_template:
        return text

    if not hasattr(tokenizer, "apply_chat_template"):
        return text

    messages = [{"role": "user", "content": text}]

    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception:
        return text


# ----------------------------------------------------------------------
# answer parsing / correctness
# ----------------------------------------------------------------------
def parse_answer(text: str):
    try:
        parsed = list(parse(text, extraction_mode="first_match"))
        return parsed
    except Exception:
        return []


def get_gold_parsed(gold: str):
    gold_parsed = parse_answer(gold)

    if not gold_parsed:
        gold_parsed = parse_answer(f"\\boxed{{{gold}}}")

    return gold_parsed


def verify_parsed(gold_parsed, candidate_parsed) -> int:
    if not gold_parsed or not candidate_parsed:
        return 0

    try:
        verdict = verify(gold_parsed, candidate_parsed)
    except Exception:
        verdict = None

    return int(bool(verdict))


def is_correct(completion: str, gold: str, gold_parsed=None) -> int:
    if gold_parsed is None:
        gold_parsed = get_gold_parsed(gold)

    return verify_parsed(gold_parsed, parse_answer(completion))


# ----------------------------------------------------------------------
# majority voting with mathematical-equivalence clustering
# ----------------------------------------------------------------------
_BOXED_RE = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")


def extract_answer(completion: str):
    """
    Return (raw_answer, parsed_answer) used only for voting.
    Last \\boxed{} wins; otherwise fall back to math_verify's extraction.
    """
    matches = _BOXED_RE.findall(completion)

    if matches:
        raw = matches[-1].strip()
        return raw, parse_answer(f"\\boxed{{{raw}}}")

    parsed = parse_answer(completion)

    if parsed:
        return str(parsed[0]), parsed

    return None, []


def _normalize_raw(raw: str) -> str:
    return re.sub(r"\s+", "", raw)


def cluster_answers(completions: List[str]):
    """
    Group answers into equivalence classes (e.g. 1/2 and 0.5 together).

    Cluster ids are assigned in order of first occurrence, so the
    assignment of sample j depends only on samples < j. This makes one
    clustering pass valid for every prefix k.
    """
    clusters: List[Dict[str, Any]] = []
    assignment: List[Optional[int]] = []

    for text in completions:
        raw, parsed = extract_answer(text)

        if raw is None:
            assignment.append(None)
            continue

        norm = _normalize_raw(raw)
        matched = None

        for cid, cluster in enumerate(clusters):
            if norm == cluster["norm"]:
                matched = cid
                break

            if parsed and cluster["parsed"] and verify_parsed(
                cluster["parsed"], parsed
            ):
                matched = cid
                break

        if matched is None:
            clusters.append({"raw": raw, "norm": norm, "parsed": parsed})
            matched = len(clusters) - 1

        assignment.append(matched)

    return assignment, clusters


def majority_at_k(assignment, cluster_correct, clusters, k):
    counts = Counter(c for c in assignment[:k] if c is not None)

    if not counts:
        return 0.0, None

    top = max(counts.values())
    # Ties: earliest-seen answer wins (deterministic, not alphabetical).
    chosen = min(cid for cid, count in counts.items() if count == top)

    return float(cluster_correct[chosen]), clusters[chosen]["raw"]


def pass_at_k(correctness: List[int], k: int) -> float:
    n = len(correctness)
    c = int(sum(correctness))

    if n == 0:
        return 0.0

    if k <= 0:
        return 0.0

    if n < k:
        return float(c > 0)

    failures = n - c

    if failures < k:
        return 1.0

    return float(
        1.0
        - math.comb(failures, k) / math.comb(n, k)
    )


# ----------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------
def bootstrap_ci_examples(example_values, n_bootstrap, seed, chunk=200):
    """95% percentile bootstrap over EXAMPLES."""
    values = np.asarray(example_values, dtype=np.float64)
    n = len(values)

    if n < 2 or n_bootstrap <= 0:
        return None

    rng = np.random.default_rng(seed)
    means = []

    for start in range(0, n_bootstrap, chunk):
        size = min(chunk, n_bootstrap - start)
        idx = rng.integers(0, n, size=(size, n))
        means.append(values[idx].mean(axis=1))

    boot = np.concatenate(means)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return [float(lo), float(hi)]


def metric_summary(
    seed_values,
    example_matrix=None,
    bootstrap_samples=1000,
    bootstrap_seed=0,
):
    """
    seed_values:    one scalar per decoding seed.
    example_matrix: optional array (num_seeds, num_examples). The CI is a
                    bootstrap over examples of the seed-averaged score.
    std is the across-seed (decoding randomness) std, NOT a CI.
    """
    seed_values = np.asarray(seed_values, dtype=np.float64)

    ci = None
    if example_matrix is not None:
        per_example = np.asarray(example_matrix, dtype=np.float64).mean(axis=0)
        ci = bootstrap_ci_examples(
            per_example,
            bootstrap_samples,
            bootstrap_seed,
        )

    return {
        "mean": float(seed_values.mean()) if len(seed_values) else 0.0,
        "std": float(seed_values.std(ddof=0)) if len(seed_values) else 0.0,
        "n_seeds": int(len(seed_values)),
        "ci95_bootstrap": ci,
        "ci_unit": "examples" if ci is not None else None,
    }


# ----------------------------------------------------------------------
# evaluation
# ----------------------------------------------------------------------
def evaluate_seed(
    llm,
    tokenizer,
    rows,
    seed,
    num_samples,
    max_tokens,
    temperature,
    top_p,
    pass_k_values,
    use_chat_template,
):
    prompts = [
        build_prompt(tokenizer, row["question"], use_chat_template)
        for row in rows
    ]

    greedy_params = SamplingParams(
        n=1,
        temperature=0.0,
        max_tokens=max_tokens,
        seed=seed,
    )

    sample_params = SamplingParams(
        n=num_samples,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        seed=seed,
    )

    greedy_t0 = time.perf_counter()
    greedy_outputs = llm.generate(prompts, greedy_params)
    greedy_seconds = time.perf_counter() - greedy_t0

    sample_t0 = time.perf_counter()
    sampled_outputs = llm.generate(prompts, sample_params)
    sample_seconds = time.perf_counter() - sample_t0

    per_example = []
    greedy_scores = []
    lengths = []
    trunc_flags = []
    pass_values = {k: [] for k in pass_k_values}
    majority_values = {k: [] for k in pass_k_values}

    for idx, row in enumerate(tqdm(rows, desc=f"seed={seed}", leave=False)):
        gold_parsed = get_gold_parsed(row["gold_answer"])

        greedy = greedy_outputs[idx].outputs[0]
        greedy_text = greedy.text
        greedy_correct = is_correct(
            greedy_text, row["gold_answer"], gold_parsed
        )

        sampled = sampled_outputs[idx].outputs
        completions = [out.text for out in sampled]
        token_lengths = [len(out.token_ids) for out in sampled]
        finish_reasons = [out.finish_reason for out in sampled]
        correctness = [
            is_correct(text, row["gold_answer"], gold_parsed)
            for text in completions
        ]

        is_truncated = [
            int(reason == "length")
            for reason in finish_reasons
        ]

        example_pass = {
            str(k): pass_at_k(correctness, k)
            for k in pass_k_values
        }

        # One clustering pass serves every k.
        assignment, clusters = cluster_answers(completions)
        cluster_correct = [
            verify_parsed(gold_parsed, cluster["parsed"])
            for cluster in clusters
        ]

        example_majority = {}
        majority_answers = {}

        for k in pass_k_values:
            score, answer = majority_at_k(
                assignment,
                cluster_correct,
                clusters,
                k,
            )
            example_majority[str(k)] = score
            majority_answers[str(k)] = answer

        shortest_correct = None
        correct_indices = [
            j
            for j, value in enumerate(correctness)
            if value == 1
        ]

        if correct_indices:
            shortest_index = min(
                correct_indices,
                key=lambda j: token_lengths[j],
            )
            shortest_correct = {
                "index": int(shortest_index),
                "tokens": int(token_lengths[shortest_index]),
                "text": completions[shortest_index],
            }

        result = {
            **row,
            "seed": int(seed),
            "greedy": {
                "text": greedy_text,
                "tokens": int(len(greedy.token_ids)),
                "finish_reason": greedy.finish_reason,
                "correct": int(greedy_correct),
            },
            "samples": [
                {
                    "text": text,
                    "tokens": int(length),
                    "finish_reason": reason,
                    "correct": int(correct),
                    "truncated": int(truncated),
                }
                for text, length, reason, correct, truncated in zip(
                    completions,
                    token_lengths,
                    finish_reasons,
                    correctness,
                    is_truncated,
                )
            ],
            "pass_at_k": example_pass,
            "majority_at_k": example_majority,
            "majority_answers": majority_answers,
            "num_answer_clusters": int(len(clusters)),
            "shortest_correct": shortest_correct,
            "sample_avg_tokens": float(np.mean(token_lengths)),
            "sample_median_tokens": float(np.median(token_lengths)),
            "sample_truncated_fraction": float(np.mean(is_truncated)),
            "num_correct_samples": int(sum(correctness)),
        }

        per_example.append(result)
        greedy_scores.append(greedy_correct)
        lengths.extend(token_lengths)
        trunc_flags.extend(is_truncated)

        for k in pass_k_values:
            pass_values[k].append(example_pass[str(k)])
            majority_values[k].append(example_majority[str(k)])

    summary = {
        "seed": int(seed),
        "num_examples": int(len(rows)),
        "num_samples": int(num_samples),
        "greedy_acc": float(np.mean(greedy_scores)),
        "avg_tokens": float(np.mean(lengths)),
        "median_tokens": float(np.median(lengths)),
        "truncated_fraction": float(np.mean(trunc_flags)),
        "greedy_generation_seconds": float(greedy_seconds),
        "sample_generation_seconds": float(sample_seconds),
        "total_generation_seconds": float(
            greedy_seconds + sample_seconds
        ),
        "pass_at_k": {
            str(k): float(np.mean(pass_values[k]))
            for k in pass_k_values
        },
        "majority_at_k": {
            str(k): float(np.mean(majority_values[k]))
            for k in pass_k_values
        },
    }

    return summary, per_example


def aggregate_across_seeds(
    per_seed_summaries,
    per_seed_examples,
    pass_k_values,
    bootstrap_samples,
    bootstrap_seed,
):
    """
    per_seed_examples: {seed_str: [example_result, ...]} in the same
    seed order as per_seed_summaries.
    """
    seed_keys = [str(s["seed"]) for s in per_seed_summaries]

    def matrix(getter):
        return np.array(
            [
                [getter(ex) for ex in per_seed_examples[key]]
                for key in seed_keys
            ],
            dtype=np.float64,
        )

    def summarize(name, seed_values, example_getter, offset):
        return metric_summary(
            seed_values,
            example_matrix=(
                matrix(example_getter) if example_getter else None
            ),
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=bootstrap_seed + offset,
        )

    aggregate = {
        "greedy_acc": summarize(
            "greedy_acc",
            [x["greedy_acc"] for x in per_seed_summaries],
            lambda ex: ex["greedy"]["correct"],
            0,
        ),
        "avg_tokens": summarize(
            "avg_tokens",
            [x["avg_tokens"] for x in per_seed_summaries],
            lambda ex: ex["sample_avg_tokens"],
            1,
        ),
        "truncated_fraction": summarize(
            "truncated_fraction",
            [x["truncated_fraction"] for x in per_seed_summaries],
            lambda ex: ex["sample_truncated_fraction"],
            2,
        ),
        # Seed-level only (no per-example analogue).
        "median_tokens": metric_summary(
            [x["median_tokens"] for x in per_seed_summaries],
        ),
        "sample_generation_seconds": metric_summary(
            [x["sample_generation_seconds"] for x in per_seed_summaries],
        ),
        "pass_at_k": {},
        "majority_at_k": {},
    }

    for k in pass_k_values:
        key = str(k)
        aggregate["pass_at_k"][key] = summarize(
            f"pass_at_{k}",
            [x["pass_at_k"][key] for x in per_seed_summaries],
            lambda ex, key=key: ex["pass_at_k"][key],
            100 + k,
        )
        aggregate["majority_at_k"][key] = summarize(
            f"majority_at_{k}",
            [x["majority_at_k"][key] for x in per_seed_summaries],
            lambda ex, key=key: ex["majority_at_k"][key],
            1000 + k,
        )

    return aggregate


def write_dataset_csv(output_path: Path, evaluation):
    summary = evaluation["aggregate"]
    pass_keys = sorted(
        summary["pass_at_k"],
        key=lambda x: int(x),
    )

    def ci_pair(metric):
        ci = metric.get("ci95_bootstrap")
        return (ci[0], ci[1]) if ci else ("", "")

    header = [
        "dataset",
        "num_examples",
        "num_seeds",
        "greedy_acc_mean",
        "greedy_acc_std_seeds",
        "greedy_acc_ci95_lo",
        "greedy_acc_ci95_hi",
        "avg_tokens_mean",
        "avg_tokens_std_seeds",
        "truncated_fraction_mean",
        "truncated_fraction_std_seeds",
    ]

    for k in pass_keys:
        header.extend(
            [
                f"pass_at_{k}_mean",
                f"pass_at_{k}_std_seeds",
                f"pass_at_{k}_ci95_lo",
                f"pass_at_{k}_ci95_hi",
                f"majority_at_{k}_mean",
                f"majority_at_{k}_std_seeds",
                f"majority_at_{k}_ci95_lo",
                f"majority_at_{k}_ci95_hi",
            ]
        )

    g_lo, g_hi = ci_pair(summary["greedy_acc"])

    row = [
        evaluation["dataset_alias"],
        evaluation["num_examples"],
        len(evaluation["seeds"]),
        summary["greedy_acc"]["mean"],
        summary["greedy_acc"]["std"],
        g_lo,
        g_hi,
        summary["avg_tokens"]["mean"],
        summary["avg_tokens"]["std"],
        summary["truncated_fraction"]["mean"],
        summary["truncated_fraction"]["std"],
    ]

    for k in pass_keys:
        p_lo, p_hi = ci_pair(summary["pass_at_k"][k])
        m_lo, m_hi = ci_pair(summary["majority_at_k"][k])
        row.extend(
            [
                summary["pass_at_k"][k]["mean"],
                summary["pass_at_k"][k]["std"],
                p_lo,
                p_hi,
                summary["majority_at_k"][k]["mean"],
                summary["majority_at_k"][k]["std"],
                m_lo,
                m_hi,
            ]
        )

    with open(output_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(
        description="Reviewer-ready multi-seed reasoning evaluation"
    )

    model_group = parser.add_mutually_exclusive_group(required=True)
    model_group.add_argument(
        "--run_dir",
        type=str,
        help="Training run directory with final/FINAL_CHECKPOINT.json",
    )
    model_group.add_argument(
        "--model_path",
        type=str,
        help="Already exportable Hugging Face model directory or hub model",
    )

    parser.add_argument(
        "--base_model",
        type=str,
        default=None,
        help="Required for exporting FSDP checkpoint to HF format",
    )
    parser.add_argument(
        "--export_dir",
        type=str,
        default=None,
        help="Directory for FSDP -> HF export",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["math500"],
        choices=sorted(DATASET_SPECS),
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[11, 29, 37],
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=16,
    )
    parser.add_argument(
        "--pass_k",
        nargs="+",
        type=int,
        default=[1, 5, 10, 16],
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.95,
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=2048,
    )
    parser.add_argument(
        "--tensor_parallel_size",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--gpu_memory_utilization",
        type=float,
        default=0.85,
    )
    parser.add_argument(
        "--max_model_len",
        type=int,
        default=4096,
    )
    parser.add_argument(
        "--max_examples",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--bootstrap_samples",
        type=int,
        default=1000,
    )
    parser.add_argument(
        "--bootstrap_seed",
        type=int,
        default=2026,
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--use_chat_template",
        action="store_true",
        help=(
            "Wrap the prompt in the tokenizer chat template. Off by "
            "default because training uses a plain-string prompt."
        ),
    )
    parser.add_argument(
        "--no_chat_template",
        action="store_true",
        help="Deprecated no-op (this is already the default).",
    )
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
    )

    args = parser.parse_args()

    if args.use_chat_template and args.no_chat_template:
        raise ValueError(
            "--use_chat_template and --no_chat_template are exclusive"
        )

    use_chat_template = bool(args.use_chat_template)

    if args.num_samples <= 0:
        raise ValueError("--num_samples must be positive")

    if any(k <= 0 for k in args.pass_k):
        raise ValueError("--pass_k values must be positive")

    if max(args.pass_k) > args.num_samples:
        print(
            "Warning: pass@k where k > num_samples is approximated "
            "as success-if-any-sample-is-correct."
        )

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_metadata = {}
    checkpoint_dir_str = None

    if args.run_dir:
        checkpoint_dir = resolve_checkpoint(args.run_dir)
        checkpoint_dir_str = str(checkpoint_dir)
        checkpoint_metadata = find_training_metadata(checkpoint_dir)

        if (checkpoint_dir / "config.json").exists():
            model_path = checkpoint_dir
        else:
            if not args.base_model or not args.export_dir:
                raise ValueError(
                    "FSDP checkpoint requires --base_model and --export_dir"
                )

            model_path = export_fsdp_checkpoint(
                checkpoint_dir=str(checkpoint_dir),
                base_model=args.base_model,
                export_dir=args.export_dir,
                trust_remote_code=args.trust_remote_code,
            )

            copy_run_metadata(
                checkpoint_dir,
                Path(model_path),
            )
    else:
        model_path = Path(args.model_path)

    run_config = {
        "model_path": str(model_path),
        "checkpoint_metadata": checkpoint_metadata,
        "datasets": args.datasets,
        "seeds": args.seeds,
        "num_samples": args.num_samples,
        "pass_k": args.pass_k,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "max_model_len": args.max_model_len,
        "tensor_parallel_size": args.tensor_parallel_size,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_examples": args.max_examples,
        "use_chat_template": use_chat_template,
        "prompt_template": MATH_PROMPT_TEMPLATE,
        "prompt_source": "stdo_trl.data.adapters.MATH_PROMPT_TEMPLATE",
        "checkpoint_dir": checkpoint_dir_str,
        "checkpoint_step": _checkpoint_step_from_path(checkpoint_dir_str),
        "prompt_style": os.environ.get("EVAL_PROMPT_STYLE", "legacy"),
        "sampling_top_k": "not passed to vLLM (library default: no truncation)",
        "git_commit": _git_commit_of(ROOT),
        "versions": _package_versions(),
        "ci_method": "percentile bootstrap over examples (seed-averaged)",
        "bootstrap_samples": args.bootstrap_samples,
    }
    save_json(output_dir / "evaluation_config.json", run_config)

    # Resolve datasets before expensive model initialization.
    prepared = {}
    for dataset_alias in args.datasets:
        rows, spec = load_benchmark(
            dataset_alias,
            args.cache_dir,
            args.max_examples,
        )
        prepared[dataset_alias] = (rows, spec)
        print(
            f"Prepared {dataset_alias}: "
            f"{len(rows)} examples from {spec['hf']}"
        )

    if args.dry_run:
        first_alias = next(iter(prepared))
        first_question = prepared[first_alias][0][0]["question"]
        print("\n--- Prompt preview (plain, as used in training) ---")
        print(MATH_PROMPT_TEMPLATE.format(problem=first_question))
        print("--- end preview ---")
        print("Dry run completed successfully.")
        return

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        use_fast=False,
        trust_remote_code=args.trust_remote_code,
    )

    tensor_parallel_size = (
        args.tensor_parallel_size
        if args.tensor_parallel_size is not None
        else torch.cuda.device_count()
    )

    if tensor_parallel_size <= 0:
        raise RuntimeError("No CUDA device available for vLLM evaluation")

    llm = LLM(
        model=str(model_path),
        tokenizer=str(model_path),
        tensor_parallel_size=tensor_parallel_size,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        enable_prefix_caching=True,
        trust_remote_code=args.trust_remote_code,
    )

    all_results = []

    for dataset_alias, (rows, spec) in prepared.items():
        per_seed_summaries = []
        per_seed_examples = {}

        for seed in args.seeds:
            summary, examples = evaluate_seed(
                llm=llm,
                tokenizer=tokenizer,
                rows=rows,
                seed=seed,
                num_samples=args.num_samples,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                pass_k_values=args.pass_k,
                use_chat_template=use_chat_template,
            )

            per_seed_summaries.append(summary)
            per_seed_examples[str(seed)] = examples

            save_json(
                output_dir / f"{dataset_alias}_seed{seed}_examples.json",
                {
                    "dataset_alias": dataset_alias,
                    "dataset_hf_id": spec["hf"],
                    "summary": summary,
                    "examples": examples,
                },
            )

        aggregate = aggregate_across_seeds(
            per_seed_summaries,
            per_seed_examples,
            args.pass_k,
            args.bootstrap_samples,
            args.bootstrap_seed,
        )

        dataset_result = {
            "dataset_alias": dataset_alias,
            "dataset_hf_id": spec["hf"],
            "num_examples": len(rows),
            "seeds": args.seeds,
            "per_seed": per_seed_summaries,
            "aggregate": aggregate,
        }

        all_results.append(dataset_result)

        save_json(
            output_dir / f"{dataset_alias}_summary.json",
            dataset_result,
        )

        write_dataset_csv(
            output_dir / f"{dataset_alias}_summary.csv",
            dataset_result,
        )

        def fmt(metric):
            ci = metric.get("ci95_bootstrap")
            ci_text = (
                f" CI95(examples)=[{ci[0]:.4f}, {ci[1]:.4f}]"
                if ci
                else ""
            )
            return (
                f"{metric['mean']:.4f} "
                f"(seed-std {metric['std']:.4f}){ci_text}"
            )

        print(f"\n=== {dataset_alias} ===")
        print("Greedy:", fmt(aggregate["greedy_acc"]))

        for k in args.pass_k:
            print(
                f"Pass@{k}:",
                fmt(aggregate["pass_at_k"][str(k)]),
                "| Majority:",
                fmt(aggregate["majority_at_k"][str(k)]),
            )

    final = {
        "evaluation_config": run_config,
        "datasets": all_results,
    }

    save_json(
        output_dir / "evaluation_all.json",
        final,
    )

    print("\nEvaluation completed.")
    print("Output:", output_dir)


if __name__ == "__main__":
    main()