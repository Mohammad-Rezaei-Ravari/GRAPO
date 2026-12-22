from typing import Any

from math_verify import parse, verify


def _safe_parse(
    text: str,
) -> Any:
    """
    parse امن برای math_verify.
    در صورت خطا، لیست خالی برمی‌گرداند.
    """
    try:
        parsed = parse(
            text,
            extraction_mode="first_match",
        )
        return list(parsed)

    except Exception:
        return []


def verify_answer(
    completion_text: str,
    gold: str,
    reward_scale: float = 1.0,
    reward_shift: float = 0.0,
) -> float:
    """
    Verify mathematical answer using math_verify.

    Returns:
        reward_scale * correctness + reward_shift,
        where correctness is 1.0 or 0.0.
    """
    gold_text = str(gold)

    gold_parsed = _safe_parse(gold_text)

    if not gold_parsed:
        gold_parsed = _safe_parse(
            f"\\boxed{{{gold_text}}}"
        )

    if not gold_parsed:
        return float(reward_shift)

    completion_parsed = _safe_parse(
        str(completion_text),
    )

    if not completion_parsed:
        return float(reward_shift)

    try:
        correctness = verify(
            gold_parsed,
            completion_parsed,
        )

    except Exception:
        correctness = 0.0

    if correctness is None:
        correctness = 0.0

    reward = float(correctness)

    reward = (
        reward_scale * reward
        + reward_shift
    )

    if not reward == reward:
        # NaN guard
        return float(reward_shift)

    return float(reward)