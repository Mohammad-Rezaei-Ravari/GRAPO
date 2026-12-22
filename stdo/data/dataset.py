import uuid
from typing import Any, Dict, List, Optional


import torch
from torch.utils.data import Dataset


def _format_prompt(
    template: str,
    *,
    problem: str,
    answer: Optional[str] = None,
    entry_point: Optional[str] = None,
) -> str:
    values = {
        "question": problem,
        "problem": problem,
        "task": problem,
        "entry_point": entry_point or "",
        "answer": answer or "",
    }

    try:
        return template.format(**values)
    except KeyError as exc:
        raise ValueError(
            f"Prompt template contains unknown field: {exc}"
        ) from exc


def add_prompt_column(
    examples: Dict[str, List],
    prompt_template: str,
    problem_key: str = "problem",
    answer_key: str = "answer",
    task_type: str = "math",
) -> Dict[str, List]:
    problems = examples[problem_key]
    answers = examples.get(
        answer_key,
        ["" for _ in problems],
    )

    entry_points = examples.get(
        "entry_point",
        [None for _ in problems],
    )

    prompts = [
        _format_prompt(
            prompt_template,
            problem=str(problem),
            answer=str(answer),
            entry_point=entry_point,
        )
        for problem, answer, entry_point in zip(
            problems,
            answers,
            entry_points,
        )
    ]

    return {
        "prompt": prompts,
        "problem": [
            str(x) for x in problems
        ],
        "answer": [
            str(x) for x in answers
        ],
        "task_type": [
            task_type for _ in problems
        ],
        "entry_point": [
            x if x is not None else ""
            for x in entry_points
        ],
    }


def add_code_prompt_column(
    examples: Dict[str, List],
    prompt_template: str,
    problem_key: str = "text",
    answer_key: str = "code",
) -> Dict[str, List]:
    problems = examples[problem_key]
    answers = examples.get(
        answer_key,
        ["" for _ in problems],
    )

    entry_points = examples.get(
        "entry_point",
        ["" for _ in problems],
    )

    test_lists = examples.get(
        "test_list",
        [[] for _ in problems],
    )

    prompts = [
        _format_prompt(
            prompt_template,
            problem=str(problem),
            answer="",
            entry_point=entry_point,
        )
        for problem, entry_point in zip(
            problems,
            entry_points,
        )
    ]

    return {
        "prompt": prompts,
        "problem": [
            str(x) for x in problems
        ],
        "answer": [
            str(x) for x in answers
        ],
        "task_type": [
            "code" for _ in problems
        ],
        "entry_point": [
            str(x) for x in entry_points
        ],
        "test_list": test_lists,
    }


def tokenize_fn(
    examples: Dict[str, List],
    tokenizer,
    max_length: int = 1024,
) -> Dict[str, List]:
    return tokenizer(
        examples["prompt"],
        padding=False,
        truncation=True,
        max_length=max_length,
    )


class GenericRLHFDataset(Dataset):
    _REQUIRED_COLS = (
        "input_ids",
        "attention_mask",
        "prompt",
        "problem",
        "answer",
        "task_type",
        "entry_point",
    )

    def __init__(
        self,
        hf_dataset,
    ) -> None:
        missing = [
            col
            for col in self._REQUIRED_COLS
            if col not in hf_dataset.column_names
        ]

        if missing:
            raise ValueError(
                "Dataset is missing required columns: "
                f"{missing}"
            )

        self.data = hf_dataset

        if "uid" not in self.data.column_names:
            self.data = self.data.add_column(
                "uid",
                [
                    str(uuid.uuid4())
                    for _ in range(len(self.data))
                ],
            )

        if "test_list" not in self.data.column_names:
            self.data = self.data.add_column(
                "test_list",
                [[] for _ in range(len(self.data))],
            )

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(
        self,
        idx: int,
    ) -> Dict[str, Any]:
        row = self.data[idx]

        return {
            "input_ids": row["input_ids"],
            "attention_mask": row["attention_mask"],
            "prompt": row["prompt"],
            "problem": row["problem"],
            "answer": row["answer"],
            "task_type": row["task_type"],
            "entry_point": row["entry_point"],
            "test_list": row["test_list"],
            "uid": row["uid"],
        }


class MathDataset(GenericRLHFDataset):
    """
    Adapter برای MATH و دیگر دیتاست‌های mathematical RLHF.

    MATH به‌طور طبیعی task_type، entry_point و test_list ندارد؛
    این adapter آن‌ها را با مقادیر پیش‌فرض اضافه می‌کند تا قرارداد
    مشترک GenericRLHFDataset و reward dispatcher برقرار بماند.
    """

    def __init__(
        self,
        hf_dataset,
    ) -> None:
        if "task_type" not in hf_dataset.column_names:
            hf_dataset = hf_dataset.add_column(
                "task_type",
                ["math"] * len(hf_dataset),
            )

        if "entry_point" not in hf_dataset.column_names:
            hf_dataset = hf_dataset.add_column(
                "entry_point",
                [""] * len(hf_dataset),
            )

        if "test_list" not in hf_dataset.column_names:
            hf_dataset = hf_dataset.add_column(
                "test_list",
                [[] for _ in range(len(hf_dataset))],
            )

        super().__init__(hf_dataset)


class CodeDataset(GenericRLHFDataset):
    """
    Adapter برای دیتاست‌های code مانند MBPP.

    در حالت عادی loader کد باید task_type، entry_point و test_list را
    تولید کرده باشد؛ این fallback برای سازگاری با داده‌های ناقص است.
    """

    def __init__(
        self,
        hf_dataset,
    ) -> None:
        if "task_type" not in hf_dataset.column_names:
            hf_dataset = hf_dataset.add_column(
                "task_type",
                ["code"] * len(hf_dataset),
            )

        if "entry_point" not in hf_dataset.column_names:
            hf_dataset = hf_dataset.add_column(
                "entry_point",
                [""] * len(hf_dataset),
            )

        if "test_list" not in hf_dataset.column_names:
            hf_dataset = hf_dataset.add_column(
                "test_list",
                [[] for _ in range(len(hf_dataset))],
            )

        super().__init__(hf_dataset)