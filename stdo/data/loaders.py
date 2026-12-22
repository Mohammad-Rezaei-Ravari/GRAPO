from typing import Optional, Union

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import DataCollatorWithPadding


from stdo.data.collator import custom_collator
from stdo.data.dataset import (
    CodeDataset,
    MathDataset,
    add_code_prompt_column,
    add_prompt_column,
    tokenize_fn,
)


MATH_DATASET = "nlile/hendrycks-MATH-benchmark"
MBPP_DATASET = "google-research-datasets/mbpp"


MATH_PROMPT_TEMPLATE = (
    "Solve the following math problem efficiently and clearly.\n"
    "Please reason step by step, and put your final answer within "
    "\\boxed{{your_answer}}\n"
    "Problem:\n{question}"
)


CODE_PROMPT_TEMPLATE = (
    "You are an expert Python programmer.\n"
    "Implement the function described below.\n"
    "Return only the complete Python implementation "
    "without explanations or markdown fences.\n\n"
    "Function name: {entry_point}\n"
    "Task:\n{problem}\n"
)


def _select_split(
    dataset_dict,
    split_name: str,
):
    if split_name in dataset_dict:
        return dataset_dict[split_name]

    available = list(dataset_dict.keys())

    if not available:
        raise ValueError(
            "Dataset contains no available splits."
        )

    raise ValueError(
        f"Requested split '{split_name}' not found. "
        f"Available splits: {available}"
    )


def _subsample(
    dataset,
    *,
    max_samples: int,
    seed: int,
):
    dataset = dataset.shuffle(seed=seed)

    if max_samples is not None and max_samples > 0:
        dataset = dataset.select(
            range(
                min(max_samples, len(dataset))
            )
        )

    return dataset


def prepare_math_dataset(
    dataset_name: str,
    split_name: str,
    tokenizer,
    max_prompt_len: int,
    seed: int = 42,
    max_samples: int = -1,
    difficulty_level: Optional[int] = 5,
    cache_dir: Optional[str] = None,
):
    raw = load_dataset(
        dataset_name,
        cache_dir=cache_dir,
    )

    dataset = _select_split(
        raw,
        split_name,
    )

    if (
        difficulty_level is not None
        and "level" in dataset.column_names
    ):
        dataset = dataset.filter(
            lambda row: row["level"] == difficulty_level
        )

    dataset = _subsample(
        dataset,
        max_samples=max_samples,
        seed=seed,
    )

    required = {"problem", "answer"}
    missing = required - set(dataset.column_names)

    if missing:
        raise ValueError(
            f"Math dataset missing columns: {missing}"
        )

    dataset = dataset.map(
        lambda batch: add_prompt_column(
            batch,
            MATH_PROMPT_TEMPLATE,
            problem_key="problem",
            answer_key="answer",
            task_type="math",
        ),
        batched=True,
    )

    dataset = dataset.map(
        lambda batch: tokenize_fn(
            batch,
            tokenizer,
            max_length=max_prompt_len,
        ),
        batched=True,
    )

    dataset.set_format(
        type="torch",
        columns=[
            "input_ids",
            "attention_mask",
        ],
        output_all_columns=True,
    )

    return dataset


def prepare_mbpp_dataset(
    dataset_name: str = MBPP_DATASET,
    split_name: str = "train",
    tokenizer=None,
    max_prompt_len: int = 1024,
    seed: int = 42,
    max_samples: int = -1,
    cache_dir: Optional[str] = None,
):
    if tokenizer is None:
        raise ValueError(
            "tokenizer is required."
        )

    raw = load_dataset(
        dataset_name,
        cache_dir=cache_dir,
    )

    dataset = _select_split(
        raw,
        split_name,
    )

    dataset = _subsample(
        dataset,
        max_samples=max_samples,
        seed=seed,
    )

    columns = set(dataset.column_names)

    required = {
        "text",
        "code",
        "entry_point",
        "test_list",
    }
    missing = required - columns

    if missing:
        raise ValueError(
            "MBPP dataset missing required columns: "
            f"{sorted(missing)}. Available columns: "
            f"{sorted(columns)}"
        )

    dataset = dataset.map(
        lambda batch: add_code_prompt_column(
            batch,
            CODE_PROMPT_TEMPLATE,
            problem_key="text",
            answer_key="code",
        ),
        batched=True,
    )

    dataset = dataset.map(
        lambda batch: tokenize_fn(
            batch,
            tokenizer,
            max_length=max_prompt_len,
        ),
        batched=True,
    )

    dataset.set_format(
        type="torch",
        columns=[
            "input_ids",
            "attention_mask",
        ],
        output_all_columns=True,
    )

    return dataset


def build_rlhf_dataloader(
    dataset_type: str,
    tokenizer,
    batch_size: int,
    device: Union[str, torch.device],
    dataset_name: Optional[str] = None,
    split_name: str = "train",
    max_prompt_len: int = 1024,
    max_samples: int = -1,
    seed: int = 42,
    difficulty_level: Optional[int] = None,
    cache_dir: Optional[str] = None,
):
    """
    DataLoader خام برمی‌گرداند.

    caller باید آن را دقیقاً یک‌بار با:

        accelerator.prepare(dataloader)

    آماده کند.

    این تابع:
      - Accelerator جدید نمی‌سازد.
      - sampler توزیع‌شده ایجاد نمی‌کند.
      - DataLoader را prepare نمی‌کند.
    """
    if dataset_type == "math":
        dataset = prepare_math_dataset(
            dataset_name=dataset_name or MATH_DATASET,
            split_name=split_name,
            tokenizer=tokenizer,
            max_prompt_len=max_prompt_len,
            seed=seed,
            max_samples=max_samples,
            difficulty_level=difficulty_level,
            cache_dir=cache_dir,
        )
        dataset_cls = MathDataset

    elif dataset_type == "mbpp":
        dataset = prepare_mbpp_dataset(
            dataset_name=dataset_name or MBPP_DATASET,
            split_name=split_name,
            tokenizer=tokenizer,
            max_prompt_len=max_prompt_len,
            seed=seed,
            max_samples=max_samples,
            cache_dir=cache_dir,
        )
        dataset_cls = CodeDataset

    else:
        raise ValueError(
            "Unknown dataset_type "
            f"'{dataset_type}'. Supported values: "
            "'math', 'mbpp'."
        )

    wrapped_dataset = dataset_cls(dataset)

    collator = custom_collator(
        DataCollatorWithPadding(
            tokenizer=tokenizer,
        ),
        tokenizer,
        device=device,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        wrapped_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        generator=generator,
        collate_fn=collator,
    )