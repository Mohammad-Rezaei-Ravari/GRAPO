import re
from typing import Any, Optional

from datasets import load_dataset


MATH_DATASET = (
    "nlile/hendrycks-MATH-benchmark"
)

MBPP_DATASET = (
    "google-research-datasets/mbpp"
)


MATH_PROMPT_TEMPLATE = (
    "Solve the following math problem efficiently "
    "and clearly.\n"
    "Reason step by step and put the final answer "
    "within \\boxed{{your_answer}}.\n\n"
    "Problem:\n{problem}"
)


CODE_PROMPT_TEMPLATE = (
    "You are an expert Python programmer.\n"
    "Implement the function described below.\n"
    "Return only the complete Python implementation "
    "without explanations or markdown fences.\n\n"
    "Function name: {entry_point}\n"
    "Task:\n{problem}\n"
)


# Exact prompt of the old code (old_project/scripts/train.py PROMPT_TEMPLATE).
MATH_PROMPT_TEMPLATE_LEGACY = (
    "Solve the following math problem efficiently and clearly.\n"
    "Please reason step by step, and put your final answer within \\boxed{{your_answer}}\n"
    "Problem: \n{problem}"
)


def _math_template(style: str) -> str:
    return MATH_PROMPT_TEMPLATE_LEGACY if style == "legacy" else MATH_PROMPT_TEMPLATE


def _subsample(
    dataset,
    max_samples: Optional[int],
    seed: int,
):
    if max_samples is None:
        return dataset

    if max_samples <= 0:
        return dataset

    dataset = dataset.shuffle(seed=seed)

    return dataset.select(
        range(
            min(max_samples, len(dataset))
        )
    )


def _infer_entry_point(code, test_list, explicit=None):
    if explicit:
        return str(explicit)

    defined = re.findall(r"def\s+(\w+)\s*\(", code)
    tests = test_list if isinstance(test_list, (list, tuple)) else [test_list]

    for test in tests:
        if not test:
            continue
        for name in re.findall(r"(\w+)\s*\(", str(test)):
            if name in defined:
                return name

    return defined[0] if defined else ""


def _normalize_test_list(
    value: Any,
):
    if value is None:
        return []

    if isinstance(value, list):
        return [
            str(test)
            for test in value
        ]

    if isinstance(value, tuple):
        return [
            str(test)
            for test in value
        ]

    return [str(value)]


def load_math_dataset(
    dataset_name: str = MATH_DATASET,
    split: str = "train",
    max_samples: Optional[int] = None,
    seed: int = 42,
    difficulty_level: Optional[int] = 5,
    prompt_style: str = "legacy",
):
    dataset = load_dataset(
        dataset_name,
        split=split,
    )

    required_columns = {
        "problem",
        "answer",
    }

    missing = (
        required_columns
        - set(dataset.column_names)
    )

    if missing:
        raise ValueError(
            "MATH dataset is missing columns: "
            f"{sorted(missing)}"
        )

    if (
        difficulty_level is not None
        and "level" in dataset.column_names
    ):
        dataset = dataset.filter(
            lambda row: (
                row["level"]
                == difficulty_level
            )
        )

    dataset = _subsample(
        dataset=dataset,
        max_samples=max_samples,
        seed=seed,
    )

    def convert(example):
        problem = str(
            example["problem"]
        )
        answer = str(
            example["answer"]
        )

        return {
            "prompt": (
                _math_template(prompt_style).format(
                    problem=problem,
                )
            ),
            "problem": problem,
            "answer": answer,
            "task_type": "math",
            "entry_point": "",
            "test_list": [],
        }

    return dataset.map(
        convert,
        remove_columns=dataset.column_names,
        desc="Preparing MATH dataset",
    )


def load_mbpp_dataset(
    dataset_name: str = MBPP_DATASET,
    split: str = "train",
    max_samples: Optional[int] = None,
    seed: int = 42,
):
    dataset = load_dataset(
        dataset_name,
        split=split,
    )

    required_columns = {
        "text",
        "code",
        "test_list",
    }

    missing = (
        required_columns
        - set(dataset.column_names)
    )

    if missing:
        raise ValueError(
            "MBPP dataset is missing columns: "
            f"{sorted(missing)}"
        )

    dataset = _subsample(
        dataset=dataset,
        max_samples=max_samples,
        seed=seed,
    )

    def convert(example):
        problem = str(
            example["text"]
        )
        code = str(
            example["code"]
        )
        entry_point = _infer_entry_point(
            code,
            example.get("test_list"),
            example.get("entry_point"),
        )

        test_list = _normalize_test_list(
            example.get("test_list")
        )

        return {
            "prompt": (
                CODE_PROMPT_TEMPLATE.format(
                    problem=problem,
                    entry_point=entry_point,
                )
            ),
            "problem": problem,
            "answer": code,
            "task_type": "code",
            "entry_point": entry_point,
            "test_list": test_list,
        }

    return dataset.map(
        convert,
        remove_columns=dataset.column_names,
        desc="Preparing MBPP dataset",
    )