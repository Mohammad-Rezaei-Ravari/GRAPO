#!/usr/bin/env python3
"""
MBPP evaluation for GRAPO/STDO checkpoints (non-math domain, checklist G5).

Pipeline-independent logic (pass@k, bootstrap CI, scoring) lives in plain
functions so it can be unit-tested without a GPU or vLLM. vLLM and the
checkpoint helpers are imported lazily inside main().

The prompt is the one stored in the dataset row, i.e. exactly the training
prompt built by stdo_trl.data.adapters (CODE_PROMPT_TEMPLATE).

Example:
  python evaluation/evaluate_code.py \
    --run_dir stdo_trl_runs/main_Qwen2.5-7B-Instruct_grapo_sat_mbpp_s42 \
    --base_model Qwen/Qwen2.5-7B-Instruct \
    --export_dir exported_models/mbpp_grapo_sat_s42 \
    --split test --seeds 11 29 37 --num_samples 8 --pass_k 1 4 8 \
    --output_dir eval_results/mbpp_grapo_sat_s42
"""
import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stdo.evaluation.code_eval import evaluate_code_completions  # noqa: E402


# ───────────────────────── pure logic ─────────────────────────
def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al., 2021)."""
    if n <= 0 or k <= 0:
        return 0.0
    if n < k:
        return float(c > 0)
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def bootstrap_ci(values: Sequence[float], n_bootstrap: int, seed: int,
                 chunk: int = 200) -> Optional[List[float]]:
    """95% percentile bootstrap over EXAMPLES."""
    x = np.asarray(values, dtype=np.float64)
    n = len(x)
    if n < 2 or n_bootstrap <= 0:
        return None
    rng = np.random.default_rng(seed)
    means = []
    for start in range(0, n_bootstrap, chunk):
        size = min(chunk, n_bootstrap - start)
        idx = rng.integers(0, n, size=(size, n))
        means.append(x[idx].mean(axis=1))
    lo, hi = np.quantile(np.concatenate(means), [0.025, 0.975])
    return [float(lo), float(hi)]


def build_prompt(sample: Dict[str, Any], tokenizer=None, use_chat_template: bool = False) -> str:
    """Training prompt (already formatted in the dataset row); optional chat wrapping."""
    text = str(sample["prompt"])
    if not use_chat_template or tokenizer is None or not hasattr(tokenizer, "apply_chat_template"):
        return text
    try:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
        )
    except Exception:
        return text


def score_generations(sample: Dict[str, Any], generations: Sequence[Dict[str, Any]],
                      timeout_sec: float = 3.0, memory_mb: int = 512):
    """Run each generation against the sample's tests. Returns (passed, timeout) flag lists."""
    if not generations:
        return [], []
    out = evaluate_code_completions(
        [g["text"] for g in generations], [sample] * len(generations),
        timeout_sec=timeout_sec, memory_mb=memory_mb,
    )
    return ([int(r["passed"]) for r in out["results"]],
            [int(r["timeout"]) for r in out["results"]])


def evaluate_example(example_id: str, sample: Dict[str, Any], greedy: Dict[str, Any],
                     samples: Sequence[Dict[str, Any]], ks: Sequence[int],
                     timeout_sec: float = 3.0, memory_mb: int = 512) -> Dict[str, Any]:
    g_pass, g_to = score_generations(sample, [greedy], timeout_sec, memory_mb)
    s_pass, s_to = score_generations(sample, samples, timeout_sec, memory_mb)
    n, c = len(s_pass), sum(s_pass)
    tokens = [float(g.get("tokens", 0)) for g in samples]
    return {
        "example_id": str(example_id),
        "entry_point": sample.get("entry_point", ""),
        "greedy": int(g_pass[0]),
        "num_samples": n,
        "num_correct": c,
        "pass_at_k": {str(k): pass_at_k(n, c, k) for k in ks},
        "avg_tokens": float(np.mean(tokens)) if tokens else 0.0,
        "truncated_fraction": float(np.mean([g.get("finish_reason") == "length" for g in samples])) if samples else 0.0,
        "timeout_fraction": float(np.mean(s_to)) if s_to else 0.0,
        "greedy_timeout": int(g_to[0]),
        # per-sample records (no text); evaluation/analyze_length.py reads samples[].tokens/correct/truncated
        "samples": [
            {
                "tokens": int(g.get("tokens", 0)),
                "correct": int(passed),
                "truncated": int(g.get("finish_reason") == "length"),
                "timeout": int(timed_out),
            }
            for g, passed, timed_out in zip(samples, s_pass, s_to)
        ],
    }


def summarize(per_example: Sequence[Dict[str, Any]], ks: Sequence[int],
              bootstrap_samples: int = 1000, bootstrap_seed: int = 2026) -> Dict[str, Any]:
    def stat(values, offset):
        values = [float(v) for v in values]
        return {
            "mean": float(np.mean(values)) if values else 0.0,
            "ci95_bootstrap": bootstrap_ci(values, bootstrap_samples, bootstrap_seed + offset),
            "ci_unit": "examples",
        }

    return {
        "num_examples": len(per_example),
        "greedy_acc": stat([e["greedy"] for e in per_example], 0),
        "pass_at_k": {str(k): stat([e["pass_at_k"][str(k)] for e in per_example], 10 + k) for k in ks},
        "avg_tokens": stat([e["avg_tokens"] for e in per_example], 1),
        "truncated_fraction": stat([e["truncated_fraction"] for e in per_example], 2),
        "timeout_fraction": stat([e["timeout_fraction"] for e in per_example], 3),
    }


def evaluate_from_generations(samples: Sequence[Dict[str, Any]], generations: Sequence[Dict[str, Any]],
                              ks: Sequence[int], timeout_sec: float = 3.0, memory_mb: int = 512,
                              bootstrap_samples: int = 1000, bootstrap_seed: int = 2026):
    """generations[i] = {"greedy": {...}, "samples": [{"text","tokens","finish_reason"}, ...]}"""
    if len(samples) != len(generations):
        raise ValueError("samples and generations must have the same length")
    per_example = [
        evaluate_example(i, s, g["greedy"], g["samples"], ks, timeout_sec, memory_mb)
        for i, (s, g) in enumerate(zip(samples, generations))
    ]
    return per_example, summarize(per_example, ks, bootstrap_samples, bootstrap_seed)


# ───────────────────────── generation / CLI ─────────────────────────
def _generate(llm, prompts, seed, num_samples, temperature, top_p, max_tokens):
    from vllm import SamplingParams

    greedy_out = llm.generate(prompts, SamplingParams(n=1, temperature=0.0, max_tokens=max_tokens, seed=seed))
    sample_out = llm.generate(prompts, SamplingParams(
        n=num_samples, temperature=temperature, top_p=top_p, max_tokens=max_tokens, seed=seed))

    def pack(o):
        return {"text": o.text, "tokens": len(o.token_ids), "finish_reason": o.finish_reason}

    return [
        {"greedy": pack(g.outputs[0]), "samples": [pack(o) for o in s.outputs]}
        for g, s in zip(greedy_out, sample_out)
    ]


def main(argv=None):
    p = argparse.ArgumentParser(description="MBPP evaluation (multi-seed, pass@k, bootstrap CI)")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--run_dir", type=str)
    group.add_argument("--model_path", type=str)
    p.add_argument("--base_model", type=str, default=None)
    p.add_argument("--export_dir", type=str, default=None)
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--seeds", nargs="+", type=int, default=[11, 29, 37])
    p.add_argument("--num_samples", type=int, default=8)
    p.add_argument("--pass_k", nargs="+", type=int, default=[1, 4, 8])
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--max_tokens", type=int, default=1024)
    p.add_argument("--max_model_len", type=int, default=2048)
    p.add_argument("--tensor_parallel_size", type=int, default=1)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    p.add_argument("--max_examples", type=int, default=None)
    p.add_argument("--timeout_sec", type=float, default=3.0)
    p.add_argument("--memory_mb", type=int, default=512)
    p.add_argument("--bootstrap_samples", type=int, default=1000)
    p.add_argument("--bootstrap_seed", type=int, default=2026)
    p.add_argument("--use_chat_template", action="store_true")
    p.add_argument("--trust_remote_code", action="store_true")
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--dry_run", action="store_true")
    a = p.parse_args(argv)

    from stdo_trl.data.adapters import load_mbpp_dataset

    dataset = load_mbpp_dataset(split=a.split, max_samples=0, seed=42)
    if a.max_examples and a.max_examples > 0:
        dataset = dataset.select(range(min(a.max_examples, len(dataset))))
    samples = [dict(row) for row in dataset]
    print(f"[eval-code] {len(samples)} examples from MBPP split={a.split}")

    if a.dry_run:
        print("--- prompt preview (training prompt) ---")
        print(build_prompt(samples[0]))
        print("--- end preview ---")
        return 0

    from evaluation.checkpoint_io import copy_run_metadata, export_fsdp_checkpoint, resolve_checkpoint

    if a.run_dir:
        ckpt = resolve_checkpoint(a.run_dir)
        if (ckpt / "config.json").exists():
            model_path = ckpt
        else:
            if not (a.base_model and a.export_dir):
                raise ValueError("FSDP checkpoint requires --base_model and --export_dir")
            model_path = export_fsdp_checkpoint(
                checkpoint_dir=str(ckpt), base_model=a.base_model,
                export_dir=a.export_dir, trust_remote_code=a.trust_remote_code)
            copy_run_metadata(ckpt, Path(model_path))
    else:
        model_path = Path(a.model_path)

    from transformers import AutoTokenizer
    from vllm import LLM

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), use_fast=False,
                                              trust_remote_code=a.trust_remote_code)
    llm = LLM(model=str(model_path), tokenizer=str(model_path),
              tensor_parallel_size=a.tensor_parallel_size, dtype="bfloat16",
              gpu_memory_utilization=a.gpu_memory_utilization, max_model_len=a.max_model_len,
              enable_prefix_caching=True, trust_remote_code=a.trust_remote_code)

    prompts = [build_prompt(s, tokenizer, a.use_chat_template) for s in samples]
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    per_seed, per_seed_examples = [], {}
    for seed in a.seeds:
        gens = _generate(llm, prompts, seed, a.num_samples, a.temperature, a.top_p, a.max_tokens)
        examples, summary = evaluate_from_generations(
            samples, gens, a.pass_k, a.timeout_sec, a.memory_mb, a.bootstrap_samples, a.bootstrap_seed)
        summary["seed"] = seed
        per_seed.append(summary)
        per_seed_examples[str(seed)] = examples
        (out / f"mbpp_seed{seed}_examples.json").write_text(
            json.dumps({"summary": summary, "examples": examples}, indent=2), encoding="utf-8")
        print(f"[seed {seed}] greedy={summary['greedy_acc']['mean']:.4f} "
              + " ".join(f"pass@{k}={summary['pass_at_k'][str(k)]['mean']:.4f}" for k in a.pass_k))

    # across seeds: example-level bootstrap of the seed-averaged score (same convention as math eval)
    def across(getter, offset):
        mat = np.array([[getter(e) for e in per_seed_examples[str(s)]] for s in a.seeds], dtype=np.float64)
        per_ex = mat.mean(axis=0)
        return {"mean": float(per_ex.mean()), "std_across_seeds": float(mat.mean(axis=1).std(ddof=0)),
                "ci95_bootstrap": bootstrap_ci(per_ex, a.bootstrap_samples, a.bootstrap_seed + offset),
                "ci_unit": "examples"}

    aggregate = {
        "greedy_acc": across(lambda e: e["greedy"], 0),
        "pass_at_k": {str(k): across(lambda e, k=k: e["pass_at_k"][str(k)], 10 + k) for k in a.pass_k},
        "truncated_fraction": across(lambda e: e["truncated_fraction"], 2),
        "timeout_fraction": across(lambda e: e["timeout_fraction"], 3),
    }
    result = {"dataset_alias": "mbpp", "split": a.split, "num_examples": len(samples),
              "seeds": a.seeds, "per_seed": per_seed, "aggregate": aggregate,
              "config": {k: v for k, v in vars(a).items()}}
    (out / "mbpp_summary.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print("Evaluation completed. Output:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())