"""
Process-pool execution of generated-code tests.

Why processes (not threads): stdo.rewards.code_verify starts a subprocess with a
`preexec_fn`, which Python documents as unsafe in multi-threaded programs. Workers are
started with the "spawn" method so they never inherit CUDA / vLLM state.
"""
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor


def default_workers():
    """CPUs actually available to this job (Slurm cgroup / affinity aware)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def run_one(job):
    """job = (key, completion, test_list, entry_point, timeout_sec) -> (key, result dict)."""
    from stdo.rewards.code_verify import run_code_tests

    key, completion, test_list, entry_point, timeout_sec = job
    result = run_code_tests(
        completion, list(test_list), entry_point, timeout_sec=float(timeout_sec)
    )
    return key, {
        "passed": bool(result.passed),
        "reward": float(result.reward),
        "status": str(result.status),
        "timeout": bool(result.timeout),
        "passed_tests": int(result.passed_tests),
        "total_tests": int(result.total_tests),
    }


def run_test_jobs(jobs, workers=None, chunksize=8):
    """Run all jobs; returns {key: result dict}. workers <= 1 runs serially."""
    jobs = list(jobs)
    if not jobs:
        return {}
    workers = workers if workers is not None else default_workers()
    workers = max(1, min(int(workers), len(jobs)))

    if workers == 1:
        return dict(run_one(job) for job in jobs)

    context = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        return dict(pool.map(run_one, jobs, chunksize=chunksize))