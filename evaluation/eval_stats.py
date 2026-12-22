"""Light-weight statistics shared by the evaluation scripts (no torch / vLLM imports)."""
import math
from typing import List

import numpy as np


def pass_at_k(correctness: List[int], k: int) -> float:
    """Unbiased pass@k estimator (Chen et al., 2021) from n samples with c correct."""
    n = len(correctness)
    c = int(sum(correctness))
    if n == 0 or k <= 0:
        return 0.0
    if n < k:
        return float(c > 0)
    failures = n - c
    if failures < k:
        return 1.0
    return float(1.0 - math.comb(failures, k) / math.comb(n, k))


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


def metric_summary(seed_values, example_matrix=None, bootstrap_samples=1000, bootstrap_seed=0):
    """
    seed_values:    one scalar per decoding seed.
    example_matrix: optional array (num_seeds, num_examples); the CI is a bootstrap
                    over examples of the seed-averaged score.
    std is the across-seed (decoding randomness) std, NOT a CI.
    """
    seed_values = np.asarray(seed_values, dtype=np.float64)
    ci = None
    if example_matrix is not None:
        per_example = np.asarray(example_matrix, dtype=np.float64).mean(axis=0)
        ci = bootstrap_ci_examples(per_example, bootstrap_samples, bootstrap_seed)
    return {
        "mean": float(seed_values.mean()) if len(seed_values) else 0.0,
        "std": float(seed_values.std(ddof=0)) if len(seed_values) else 0.0,
        "n_seeds": int(len(seed_values)),
        "ci95_bootstrap": ci,
        "ci_unit": "examples" if ci is not None else None,
    }