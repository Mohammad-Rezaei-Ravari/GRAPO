import json
from typing import Any, Dict, Iterable, List

from stdo.rewards.code_verify import (
    run_code_tests,
)


def evaluate_code_completions(
    completions: Iterable[str],
    samples: Iterable[Dict[str, Any]],
    timeout_sec: float = 3.0,
    memory_mb: int = 512,
) -> Dict[str, Any]:
    completions = list(completions)
    samples = list(samples)

    if len(completions) != len(samples):
        raise ValueError(
            "Number of completions and samples "
            "must match."
        )

    results = []

    for completion, sample in zip(
        completions,
        samples,
    ):
        result = run_code_tests(
            completion=completion,
            test_list=sample.get(
                "test_list",
                [],
            ),
            entry_point=sample.get(
                "entry_point",
                "",
            ),
            timeout_sec=timeout_sec,
            memory_mb=memory_mb,
        )

        results.append({
            "uid": sample.get("uid"),
            "entry_point": sample.get(
                "entry_point",
                "",
            ),
            **result.to_dict(),
        })

    total = len(results)
    passed = sum(
        int(result["passed"])
        for result in results
    )
    timeouts = sum(
        int(result["timeout"])
        for result in results
    )

    return {
        "num_examples": total,
        "pass_at_1": (
            passed / total
            if total > 0
            else 0.0
        ),
        "timeout_rate": (
            timeouts / total
            if total > 0
            else 0.0
        ),
        "results": results,
    }