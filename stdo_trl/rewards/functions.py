import hashlib
import json
import os
import time

from stdo.rewards.dispatch import compute_reward


_STATE = {}


def _safe_int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_float(value, default=0.0):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return float(default)

    return value


def _sample_id(prompt, problem, index):
    payload = f"{prompt}|{problem}|{index}"
    return hashlib.md5(payload.encode("utf-8")).hexdigest()[:10]


def _dump_rollouts(
    prompts,
    completions,
    rewards,
    completion_ids,
    task_type,
    answer,
    problem,
    correctness,
    truncated,
    reward_infos,
):
    base = os.environ.get("STDO_ROLLOUT_LOG")

    if not base:
        return

    if "call" not in _STATE:
        _STATE["call"] = _safe_int(
            os.environ.get("STDO_CALL_OFFSET", "0")
        )
        _STATE["text_every"] = _safe_int(
            os.environ.get("STDO_ROLLOUT_TEXT_EVERY", "25"),
            default=25,
        )

    call = _STATE["call"]
    rank = os.environ.get("RANK", "0")
    with_text = call % _STATE["text_every"] == 0

    path = f"{base}.rank{rank}.jsonl"

    try:
        os.makedirs(
            os.path.dirname(path) or ".",
            exist_ok=True,
        )

        with open(path, "a", encoding="utf-8") as file:
            for index, reward in enumerate(rewards):
                completion = completions[index]
                completion_id = (
                    completion_ids[index]
                    if completion_ids is not None
                    else None
                )

                if completion_id is not None:
                    completion_length = len(completion_id)
                elif completion is not None:
                    completion_length = len(completion)
                else:
                    completion_length = 0

                info = reward_infos[index] or {}

                row = {
                    "event": "rollout",
                    "call": call,
                    "step": _safe_int(
                        os.environ.get("STDO_TRAIN_STEP", "0")
                    ),
                    "time": time.time(),
                    "rank": rank,
                    "sample_id": _sample_id(
                        prompts[index],
                        (
                            problem[index]
                            if problem is not None
                            else ""
                        ),
                        index,
                    ),
                    "reward": _safe_float(reward),
                    "completion_length": int(
                        completion_length
                    ),
                    "is_correct": _safe_float(
                        correctness[index]
                    ),
                    "is_truncated": _safe_float(
                        truncated[index]
                    ),
                    "task": (
                        task_type[index]
                        if task_type is not None
                        else "math"
                    ),
                }

                if with_text:
                    row["prompt"] = prompts[index]
                    row["completion"] = completion
                    row["answer"] = (
                        answer[index]
                        if answer is not None
                        else None
                    )
                    row["reward_info"] = info

                file.write(
                    json.dumps(
                        row,
                        ensure_ascii=False,
                        default=str,
                    )
                    + "\n"
                )
    except Exception as exc:
        print(
            f"[stdo-reward] Failed to write rollout log: {exc!r}",
            flush=True,
        )

    _STATE["call"] = call + 1


def stdo_reward_func(
    prompts,
    completions,
    problem=None,
    answer=None,
    task_type=None,
    entry_point=None,
    test_list=None,
    **kwargs,
):
    rewards = []
    correctness = []
    truncated = []
    reward_infos = []

    max_completion_length = _safe_int(
        os.environ.get("STDO_MAX_COMPLETION_LENGTH", "0")
    )

    if kwargs.get("completion_ids") is None and not _STATE.get("warned_ids"):
        _STATE["warned_ids"] = True
        print(
            "[stdo-reward] WARNING: completion_ids were not passed by TRL; "
            "completion_length and is_truncated fall back to CHARACTER "
            "counts and are unreliable.",
            flush=True,
        )

    for index, completion in enumerate(completions):
        sample = {
            "prompt": prompts[index],
            "problem": (
                problem[index]
                if problem is not None
                else ""
            ),
            "answer": (
                answer[index]
                if answer is not None
                else ""
            ),
            "task_type": (
                task_type[index]
                if task_type is not None
                else "math"
            ),
            "entry_point": (
                entry_point[index]
                if entry_point is not None
                else ""
            ),
            "test_list": (
                test_list[index]
                if test_list is not None
                else []
            ),
        }

        reward, info = compute_reward(
            completion=completion,
            sample=sample,
            reward_scale=1.0,
            reward_shift=0.0,
        )

        info = info or {}

        rewards.append(_safe_float(reward))
        reward_infos.append(info)

        # `passed` is the correctness signal returned by the dispatcher.
        correctness.append(
            _safe_float(info.get("passed", False))
        )

        # Prefer an explicit truncation flag if the dispatcher provides one.
        if "is_truncated" in info:
            is_truncated = info.get("is_truncated")
        elif "truncated" in info:
            is_truncated = info.get("truncated")
        elif max_completion_length > 0:
            completion_id = kwargs.get("completion_ids")

            completion_length = (
                len(completion_id[index])
                if completion_id is not None
                else len(completion)
            )

            is_truncated = (
                completion_length
                >= max_completion_length
            )
        else:
            is_truncated = False

        truncated.append(_safe_float(is_truncated))

    _dump_rollouts(
        prompts=prompts,
        completions=completions,
        rewards=rewards,
        completion_ids=kwargs.get("completion_ids"),
        task_type=task_type,
        answer=answer,
        problem=problem,
        correctness=correctness,
        truncated=truncated,
        reward_infos=reward_infos,
    )

    return rewards