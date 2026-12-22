from typing import Any, Callable, Dict, List, Optional, Union

import torch


def custom_collator(
    data_collator: Callable,
    tokenizer,
    device: Optional[Union[str, torch.device]] = None,
) -> Callable[[List[Dict[str, Any]]], Dict[str, Any]]:
    """
    Factory برای collate function.

    - tensor fields (input_ids, attention_mask) را pad می‌کند
    - فیلدهای متنی و ساختاری را به‌صورت list نگه می‌دارد
    - tensorها را فقط به device موردنظر منتقل می‌کند
    - labels اختیاری است و برای SFT baseline لازم می‌شود

    نکته:
      STDO / GRPO / SAPO masking را در خود loss انجام می‌دهند؛
      بنابراین labels به‌صورت پیش‌فرض ساخته نمی‌شوند.
    """

    _STRING_FIELDS = (
        "prompt",
        "problem",
        "answer",
        "task_type",
        "entry_point",
        "uid",
    )

    def collate(
        batch: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        # ── Pad tensor fields ──────────────────────────────────────
        tensor_samples = [
            {
                "input_ids": sample["input_ids"],
                "attention_mask": sample["attention_mask"],
            }
            for sample in batch
        ]

        padded = data_collator(tensor_samples)

        # ── Optional labels: فقط برای SFT baseline ────────────────
        # اگر لازم شد، از build_sft_collator یا آرگومان create_labels=True
        # استفاده کنید.
        #
        # labels = padded["input_ids"].clone()
        # labels[labels == tokenizer.pad_token_id] = -100
        # padded["labels"] = labels

        # ── String fields ──────────────────────────────────────────
        for field in _STRING_FIELDS:
            if field in batch[0]:
                padded[field] = [
                    sample[field]
                    for sample in batch
                ]

        # ── Code/test metadata ─────────────────────────────────────
        padded["test_list"] = [
            sample.get("test_list", [])
            for sample in batch
        ]

        # ── Device transfer ────────────────────────────────────────
        if device is not None:
            target_device = torch.device(device)

            padded = {
                key: (
                    value.to(target_device)
                    if isinstance(value, torch.Tensor)
                    else value
                )
                for key, value in padded.items()
            }

        return padded

    return collate