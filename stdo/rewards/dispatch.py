from typing import Any, Dict, Tuple


from stdo.rewards.code_verify import run_code_tests
from stdo.rewards.verify import verify_answer


def compute_reward(
    completion: str,
    sample: Dict[str, Any],
    reward_scale: float = 1.0,
    reward_shift: float = 0.0,
    code_timeout_sec: float = 3.0,
    code_memory_mb: int = 512,
) -> Tuple[float, Dict[str, Any]]:
    """
    محاسبهٔ reward برای taskهای math و code.

    خروجی diagnostics تا حد ممکن schema یکنواختی دارد:
      - task_type
      - passed
      - reward
      - timeout
      - status
      - code_passed_tests
      - code_total_tests

    فیلدهای code_* برای taskهای math مقدار صفر می‌گیرند.
    """
    task_type = sample.get(
        "task_type",
        "math",
    )

    if task_type == "math":
        reward = verify_answer(
            completion_text=completion,
            gold=sample["answer"],
            reward_scale=reward_scale,
            reward_shift=reward_shift,
        )

        passed = bool((reward - reward_shift) > 0.0)

        return reward, {
            "task_type": "math",
            "passed": passed,
            "reward": float(reward),
            "timeout": False,
            "status": "passed" if passed else "failed",
            "code_passed_tests": 0,
            "code_total_tests": 0,
            "code_timeout": False,
            "code_status": "not_applicable",
        }

    if task_type == "code":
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
            timeout_sec=code_timeout_sec,
            memory_mb=code_memory_mb,
        )

        raw_result = result.to_dict()

        raw_reward = float(
            raw_result.get(
                "reward",
                getattr(result, "reward", 0.0),
            )
        )

        reward = (
            reward_scale * raw_reward
            + reward_shift
        )

        passed_tests = int(
            raw_result.get(
                "passed_tests",
                raw_result.get(
                    "passed",
                    0,
                ),
            )
        )

        total_tests = int(
            raw_result.get(
                "total_tests",
                len(sample.get("test_list", [])),
            )
        )

        timeout = bool(
            raw_result.get(
                "timeout",
                False,
            )
        )

        status = str(
            raw_result.get(
                "status",
                "unknown",
            )
        )

        passed = bool(
            raw_result.get(
                "passed",
                total_tests > 0
                and passed_tests == total_tests,
            )
        )

        return reward, {
            "task_type": "code",
            **raw_result,
            "passed": passed,
            "reward": float(reward),
            "timeout": timeout,
            "status": status,
            "code_passed_tests": passed_tests,
            "code_total_tests": total_tests,
            "code_timeout": timeout,
            "code_status": status,
        }

    raise ValueError(
        f"Unknown task_type: {task_type}"
    )