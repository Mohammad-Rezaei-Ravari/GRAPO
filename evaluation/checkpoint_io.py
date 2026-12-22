#!/usr/bin/env python3
"""
Resolve a GRAPO training run to its final FSDP checkpoint and export it
to a Hugging Face directory when necessary.

Expected training output:
  <run>/
    final/FINAL_CHECKPOINT.json
    checkpoint-N/
      pytorch_model_fsdp.bin
      trainer_state.json
      ...

The FSDP checkpoint stores a full model state dict on rank 0.
"""

import json
import os
import shutil
from pathlib import Path
from typing import Optional


def resolve_checkpoint(path: str) -> Path:
    """
    Accepts:
      - a training run directory containing final/FINAL_CHECKPOINT.json
      - a checkpoint-N directory
      - an already-exported Hugging Face model directory

    Handles both old relative checkpoint paths such as:
        stdo_trl_runs/run_name/checkpoint-100
    and simple relative paths such as:
        checkpoint-100
    """
    p = Path(path).expanduser().resolve()

    if not p.exists():
        raise FileNotFoundError(
            f"Model/run path does not exist: {p}"
        )

    # Already-exported Hugging Face model.
    if (p / "config.json").exists():
        return p

    # A checkpoint directory directly.
    if (p / "pytorch_model_fsdp.bin").exists():
        return p

    manifest = p / "final" / "FINAL_CHECKPOINT.json"

    if not manifest.exists():
        raise ValueError(
            f"Cannot find config.json, pytorch_model_fsdp.bin, or "
            f"final/FINAL_CHECKPOINT.json under: {p}"
        )

    data = json.loads(
        manifest.read_text(encoding="utf-8")
    )

    checkpoint_value = data.get("final_checkpoint")

    if not checkpoint_value:
        raise ValueError(
            f"final manifest has no final_checkpoint: {manifest}"
        )

    checkpoint_raw = Path(checkpoint_value).expanduser()

    candidates = []

    # Absolute paths are unambiguous.
    if checkpoint_raw.is_absolute():
        candidates.append(checkpoint_raw)
    else:
        # 1. The path may already be relative to the process working directory.
        candidates.append(
            Path.cwd() / checkpoint_raw
        )

        # 2. The path may be only `checkpoint-N`, relative to the run directory.
        candidates.append(
            p / checkpoint_raw
        )

        # 3. The old training code often stored:
        #    stdo_trl_runs/<run>/checkpoint-N
        # while `p` itself is already stdo_trl_runs/<run>.
        # Then it must be interpreted relative to p.parent.parent.
        candidates.append(
            p.parent.parent / checkpoint_raw
        )

        # 4. Last fallback: only use the basename under this run directory.
        candidates.append(
            p / checkpoint_raw.name
        )

    tried = []

    for candidate in candidates:
        candidate = candidate.resolve()
        tried.append(str(candidate))

        if (
            candidate.is_dir()
            and (
                (candidate / "pytorch_model_fsdp.bin").exists()
                or (candidate / "config.json").exists()
            )
        ):
            return candidate

    raise FileNotFoundError(
        f"Checkpoint referenced by {manifest} does not exist.\n"
        f"Stored value: {checkpoint_value}\n"
        f"Tried:\n- "
        + "\n- ".join(tried)
    )

def find_training_metadata(checkpoint_dir: Path) -> dict:
    run_dir = checkpoint_dir.parent
    results = {"checkpoint_dir": str(checkpoint_dir), "run_dir": str(run_dir)}

    for candidate in run_dir.glob("run_meta_*.json"):
        try:
            results["run_meta"] = json.loads(candidate.read_text(encoding="utf-8"))
            results["run_meta_path"] = str(candidate)
            break
        except Exception:
            pass

    controller_path = checkpoint_dir / "stdo_controller_state.json"
    if controller_path.exists():
        try:
            results["controller_state"] = json.loads(
                controller_path.read_text(encoding="utf-8")
            )
        except Exception:
            pass

    return results


def export_fsdp_checkpoint(
    checkpoint_dir: str,
    base_model: str,
    export_dir: str,
    trust_remote_code: bool = False,
    dtype: str = "bfloat16",
) -> Path:
    """
    Converts pytorch_model_fsdp.bin + base-model config/tokenizer into a
    Hugging Face directory usable by vLLM and Transformers.

    The checkpoint must be a FULL_STATE_DICT written by FSDP rank 0.
    """
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    ckpt = Path(checkpoint_dir).resolve()
    out = Path(export_dir).resolve()
    weight_path = ckpt / "pytorch_model_fsdp.bin"

    if not weight_path.exists():
        raise FileNotFoundError(f"Missing FSDP model file: {weight_path}")

    if (out / "config.json").exists() and (
        (out / "model.safetensors").exists()
        or (out / "pytorch_model.bin").exists()
    ):
        return out

    out.mkdir(parents=True, exist_ok=True)

    state = torch.load(
        weight_path,
        map_location="cpu",
        weights_only=True,
    )

    config = AutoConfig.from_pretrained(
        base_model,
        trust_remote_code=trust_remote_code,
    )

    model = AutoModelForCausalLM.from_config(
        config,
        trust_remote_code=trust_remote_code,
    )

    missing, unexpected = model.load_state_dict(
        state,
        strict=False,
    )

    critical_missing = [
        name for name in missing
        if not (
            "rotary_emb.inv_freq" in name
            or name.endswith(".num_batches_tracked")
        )
    ]

    if critical_missing or unexpected:
        raise RuntimeError(
            "FSDP -> HF state dict mismatch.\n"
            f"critical missing ({len(critical_missing)}): {critical_missing[:20]}\n"
            f"unexpected ({len(unexpected)}): {unexpected[:20]}"
        )

    tokenizer = AutoTokenizer.from_pretrained(
        base_model,
        trust_remote_code=trust_remote_code,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    torch_dtype = (
        torch.bfloat16
        if dtype == "bfloat16"
        else torch.float16
    )

    model.to(dtype=torch_dtype)
    model.save_pretrained(
        out,
        safe_serialization=True,
        max_shard_size="5GB",
    )
    tokenizer.save_pretrained(out)

    source_meta = {
        "base_model": base_model,
        "source_checkpoint": str(ckpt),
        "dtype": dtype,
        "format": "FSDP_FULL_STATE_DICT -> HuggingFace",
    }
    (out / "grapo_export_meta.json").write_text(
        json.dumps(source_meta, indent=2),
        encoding="utf-8",
    )

    return out


def copy_run_metadata(checkpoint_dir: Path, export_dir: Path) -> None:
    """Preserve experiment provenance beside exported weights."""
    run_dir = checkpoint_dir.parent

    for name in (
        "log_history.json",
        "run_summary.json",
        "FINAL_CHECKPOINT.json",
    ):
        source = run_dir / name
        if source.exists():
            shutil.copy2(source, export_dir / f"source_{name}")

    controller = checkpoint_dir / "stdo_controller_state.json"
    if controller.exists():
        shutil.copy2(controller, export_dir / "source_controller_state.json")