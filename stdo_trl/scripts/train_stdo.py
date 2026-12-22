import argparse
import dataclasses
import json
import os

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainerCallback,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

from stdo.configs.base import STDOConfig
from stdo_trl.callbacks.controller_state import (
    ControllerStateCallback,
    load_controller_state,
)
from stdo_trl.callbacks.fsdp_warmup import FSDPRootWarmupCallback
from stdo_trl.callbacks.jsonl_logger import JsonlLogCallback
from stdo_trl.callbacks.adaptive_actuator import AdaptiveActuatorCallback
from stdo_trl.callbacks.soft_ref import SoftRefEMACallback
from stdo_trl.configs.stdo_config import STDOTrainerConfig
from stdo_trl.data.adapters import (
    load_math_dataset,
    load_mbpp_dataset,
)
from stdo_trl.rewards.functions import stdo_reward_func
from stdo_trl.trainers.stdo_trainer import STDOTrainer


class SaveAtFinalStepCallback(TrainerCallback):
    """Force a checkpoint at the last optimization step."""

    def on_step_end(self, args, state, control, **kwargs):
        if state.max_steps and state.global_step >= state.max_steps:
            control.should_save = True
        return control


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train STDO through TRL GRPOTrainer"
    )

    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--dataset_type", choices=["math", "mbpp"], default="math")
    parser.add_argument("--dataset_split", type=str, default="train")
    parser.add_argument("--max_samples", type=int, default=16)
    parser.add_argument("--difficulty_level", type=int, default=5)
    parser.add_argument("--output_dir", type=str, default="stdo_trl_runs/stdo_tanh")
    parser.add_argument("--run_name", type=str, default="stdo_tanh_trl")
    parser.add_argument("--max_completion_length", type=int, default=2048)
    parser.add_argument("--num_generations", type=int, default=8)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--save_steps", type=int, default=1000)
    parser.add_argument("--logging_steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trust_remote_code", action="store_true")

    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="JSON for STDOConfig.from_json_file",
    )
    parser.add_argument("--generation_batch_size", type=int, default=None)
    parser.add_argument(
        "--num_iterations",
        type=int,
        default=1,
        help="1 for paper-strict; >1 reuses each rollout batch.",
    )
    parser.add_argument(
        "--reuse_correction",
        choices=["strict", "old_anchor"],
        default=None,
        help="Defaults to strict for mu=1 and old_anchor for mu>1.",
    )
    parser.add_argument(
        "--controller_kl_mode",
        choices=["paper_sequence", "token_forward"],
        default="paper_sequence",
    )
    parser.add_argument(
        "--controller_cadence",
        choices=["optimizer_step", "rollout"],
        default="optimizer_step",
    )
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--legacy_compat", action="store_true",
                        help="Reproduce old-code loss details (EOS mask, logprob/ratio clips).")
    parser.add_argument("--model_dtype", choices=["float32", "bfloat16"], default="float32",
                        help="Parameter dtype. FSDP mixed_precision=bf16 still does bf16 compute.")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=50,
                        help="Old code used the HF default top_k=50. 0 disables.")
    parser.add_argument("--lr_scheduler", type=str, default="cosine")
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--prompt_style", choices=["legacy", "v2"], default="legacy")
    parser.add_argument("--num_train_epochs", type=float, default=1.0)
    # [stdo-patch:train-args]
    parser.add_argument("--vllm_is_mode", choices=["off", "truncate", "mask", "truncate_mask"], default="off",
                        help="sampler->learner correction; != off also asks TRL to return sampling logprobs.")
    parser.add_argument("--vllm_is_cap", type=float, default=2.0)
    parser.add_argument("--vllm_is_mask", type=float, default=0.5)
    parser.add_argument("--fp32_compute", action="store_true",
                        help="bf16=False in the trainer (also launch accelerate with --mixed_precision no).")
    parser.add_argument("--controller_mode", choices=["standard", "legacy", "safe"], default=None)
    parser.add_argument("--outlier_tau", type=float, default=None)
    parser.add_argument("--outlier_scale", type=float, default=None)
    parser.add_argument("--guard", action="store_true", help="enable StabilityGuardCallback")

    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help='Checkpoint path or "auto" for the latest checkpoint in output_dir',
    )
    parser.add_argument(
        "--data_seed",
        type=int,
        default=None,
        help="Seed for the data subset; defaults to --seed",
    )
    parser.add_argument(
        "--disable_diagnostics",
        action="store_true",
        help="Skip cmp_* diagnostics (extra collectives).",
    )

    parser.add_argument("--use_vllm", action="store_true")
    parser.add_argument("--vllm_mode", type=str, default="colocate")
    parser.add_argument("--vllm_gpu_memory_utilization", type=float, default=0.25)
    parser.add_argument("--vllm_enable_sleep_mode", action="store_true")
    parser.add_argument("--vllm_max_model_length", type=int, default=None)

    return parser.parse_args()


def load_tokenizer(args):
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        padding_side="left",
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    return tokenizer


def load_policy_model(args):
    """
    Build the policy on CPU. GRPOTrainer owns device placement,
    FSDP wrapping and the reference model lifecycle.
    """
    common = dict(
        low_cpu_mem_usage=True,
        trust_remote_code=args.trust_remote_code,
    )
    _dt = torch.float32 if getattr(args, "model_dtype", "float32") == "float32" else torch.bfloat16
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name, dtype=_dt, **common
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name, torch_dtype=_dt, **common
        )
    model.config.use_cache = False
    return model


def build_dataset(args):
    data_seed = args.data_seed if args.data_seed is not None else args.seed
    if args.dataset_type == "math":
        return load_math_dataset(
            split=args.dataset_split,
            max_samples=args.max_samples,
            seed=data_seed,
            difficulty_level=args.difficulty_level,
            prompt_style=getattr(args, "prompt_style", "legacy"),
        )
    return load_mbpp_dataset(
        split=args.dataset_split,
        max_samples=args.max_samples,
        seed=data_seed,
    )


def build_stdo_config(args):
    cfg = (
        STDOConfig.from_json_file(args.config)
        if args.config
        else STDOConfig.stdo_tanh(
            description=args.run_name,
            tau_ctrl=6.154,
            target_adv_std=0.3,
            use_adaptive_c=True,
            use_signal_gate=True,
            use_ema_kl=False,
            use_ema_c=False,
            use_soft_ref_ema=False,
            c_min=1.5,
            c_max=12.0,
            delta_c=10.5,
        )
    )

    if int(args.num_iterations) < 1:
        raise ValueError("num_iterations must be >= 1")

    method = str(cfg.method).upper()
    cfg.num_responses = int(args.num_generations)
    cfg.max_new_tokens = int(args.max_completion_length)
    cfg.num_iterations = int(args.num_iterations)
    cfg.legacy_compat = bool(getattr(args, "legacy_compat", False))
    if os.environ.get("STDO_ALLOW_GEN_BS_MISMATCH", "0") == "1":
        cfg.allow_stale_generation_batch = True
    # [stdo-patch:train-cfg]
    for _k in ("controller_mode", "outlier_tau", "outlier_scale"):
        _v = getattr(args, _k, None)
        if _v is not None:
            setattr(cfg, _k, _v)
    cfg.vllm_is_mode = str(getattr(args, "vllm_is_mode", "off")).lower()
    cfg.vllm_is_cap = float(getattr(args, "vllm_is_cap", 2.0))
    cfg.vllm_is_mask = float(getattr(args, "vllm_is_mask", 0.5))
    cfg.guard_enabled = bool(getattr(args, "guard", False)) or bool(getattr(cfg, "guard_enabled", False))

    if method == "STDO":
        reuse = args.reuse_correction or (
            "strict" if cfg.num_iterations == 1 else "old_anchor"
        )
        if reuse == "strict" and cfg.num_iterations != 1:
            raise ValueError("reuse_correction='strict' requires num_iterations=1")
        if reuse == "old_anchor" and cfg.num_iterations < 2:
            raise ValueError("reuse_correction='old_anchor' requires num_iterations>=2")

        cfg.reuse_correction = reuse
        cfg.delta_anchor = "ref" if reuse == "strict" else "old"
        cfg.kl_anchor = "ref"
        cfg.controller_kl_mode = str(args.controller_kl_mode)
        cfg.controller_cadence = str(args.controller_cadence)
        cfg.controller_update_cadence = cfg.controller_cadence
        cfg.ratio_level = str(getattr(cfg, "ratio_level", "sequence")).lower()
        cfg.length_norm_power = float(getattr(cfg, "length_norm_power", 1.0))

    cfg._validate()
    return cfg


def _world_size():
    return int(os.environ.get("WORLD_SIZE", "1"))


def build_training_args(args, stdo_config):
    method = str(stdo_config.method).upper()
    valid_fields = {f.name for f in dataclasses.fields(STDOTrainerConfig)}
    ni = int(stdo_config.num_iterations)

    kwargs = dict(
        output_dir=args.output_dir,
        run_name=args.run_name,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_completion_length=args.max_completion_length,
        num_generations=args.num_generations,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        bf16=not bool(getattr(args, "fp32_compute", False)),  # [stdo-patch:train-bf16]
        gradient_checkpointing=False,
        remove_unused_columns=False,
        logging_steps=args.logging_steps,
        save_strategy="steps" if args.save_steps > 0 else "no",
        save_total_limit=(int(os.environ.get('STDO_SAVE_TOTAL_LIMIT', '2')) or None),  # checkpoint-retention-env
        save_steps=args.save_steps,
        report_to=[],
        seed=args.seed,
    )

    if "num_iterations" in valid_fields:
        kwargs["num_iterations"] = ni
    elif ni != 1:
        raise RuntimeError("This TRL version has no num_iterations field.")

    effective_batch = (
        args.per_device_train_batch_size
        * _world_size()
        * args.gradient_accumulation_steps
    )
    if effective_batch % args.num_generations != 0:
        raise ValueError(
            f"effective batch {effective_batch} (per_device*world*GA) must be "
            f"divisible by num_generations={args.num_generations}"
        )

    if args.generation_batch_size is not None:
        gbs = int(args.generation_batch_size)
        if gbs <= 0:
            raise ValueError("generation_batch_size must be positive.")
        if gbs % args.num_generations != 0:
            raise ValueError("generation_batch_size must be divisible by num_generations.")
        if gbs != effective_batch and os.environ.get("STDO_ALLOW_GEN_BS_MISMATCH", "0") != "1":
            raise ValueError(
                f"generation_batch_size={gbs} != effective batch {effective_batch}. "
                "This changes how many optimizer steps use each generation, "
                "independently of num_iterations. Set them equal, or export "
                "STDO_ALLOW_GEN_BS_MISMATCH=1 to override."
            )
        kwargs["generation_batch_size"] = gbs

    if getattr(args, "use_vllm", False):
        vllm = dict(
            use_vllm=True,
            vllm_mode=args.vllm_mode,
            vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
            vllm_enable_sleep_mode=args.vllm_enable_sleep_mode,
            vllm_max_model_length=args.vllm_max_model_length,
            vllm_importance_sampling_correction=bool(getattr(args, "vllm_is_mode", "off") != "off"),  # [stdo-patch:train-vllm-is]
        )
        for k, v in vllm.items():
            if k in valid_fields:
                kwargs[k] = v
            else:
                print(f"[vllm] unsupported field skipped: {k}")

    if method == "STDO":
        kwargs["beta"] = 1e-8
    else:
        kwargs["beta"] = (
            float(stdo_config.beta_kl) if stdo_config.use_kl_loss else 1e-8
        )
        kwargs["epsilon"] = float(stdo_config.epsilon_low)
        kwargs["epsilon_high"] = float(stdo_config.epsilon_high)

        if method == "GRPO":
            kwargs["loss_type"] = "grpo"
        elif method == "DAPO":
            kwargs["loss_type"] = "dapo"
        elif method == "GSPO":
            kwargs["importance_sampling_level"] = "sequence"
            kwargs["loss_type"] = "grpo"
        elif method in {"DR_GRPO", "BNPO", "CISPO", "LUSPO"}:
            kwargs["loss_type"] = method.lower()
        elif method in {"GRPO_ADAPT_BETA", "GRPO_ADAPT_CLIP"}:
            kwargs["loss_type"] = "grpo"
        elif method == "SAPO":
            needed = {"sapo_temperature_pos", "sapo_temperature_neg"}
            if not needed <= valid_fields:
                raise RuntimeError(
                    "This TRL version has no SAPO fields (sapo_temperature_pos/neg)."
                )
            kwargs["loss_type"] = "sapo"
            kwargs["sapo_temperature_pos"] = float(stdo_config.tau_pos)
            kwargs["sapo_temperature_neg"] = float(stdo_config.tau_neg)
        else:
            raise NotImplementedError(f"Baseline {method} is not mapped to TRL yet.")

    if getattr(stdo_config, "mask_truncated_completions", False):
        kwargs["mask_truncated_completions"] = True

    if getattr(stdo_config, "scale_rewards", None):
        kwargs["scale_rewards"] = stdo_config.scale_rewards

    _warm = float(getattr(args, "warmup_ratio", 0.03))
    paper = dict(
        lr_scheduler_type=str(getattr(args, "lr_scheduler", "cosine")),
        max_grad_norm=float(stdo_config.grad_clip_norm),
        weight_decay=float(getattr(args, "weight_decay", 0.01)),
        scale_rewards="group",
        max_prompt_length=1024,
        temperature=float(getattr(args, "temperature", 1.0)),
        top_p=float(getattr(args, "top_p", 1.0)),
        top_k=int(getattr(args, "top_k", 50)),
    )
    if "warmup_ratio" in valid_fields:
        paper["warmup_ratio"] = _warm
    else:
        paper["warmup_steps"] = _warm  # newer transformers: float < 1 means ratio
    if getattr(args, "model_dtype", "float32") == "float32" and "model_init_kwargs" in valid_fields:
        # the reference model is created by TRL from the model id with these kwargs
        kwargs.setdefault("model_init_kwargs", {"dtype": "float32"})
    for key, value in paper.items():
        if key in valid_fields:
            kwargs.setdefault(key, value)
        else:
            print(f"[config] unsupported field skipped: {key}")

    return STDOTrainerConfig(**kwargs)


def _patch_trl_prepare_fsdp():
    """
    TRL wraps the reference model with FSDP via prepare_fsdp(). If the model
    sits on a different CUDA device than the rank's device (or carries
    accelerate hooks / hf_device_map), FSDP raises:
        Inconsistent compute device and `device_id` on rank N
    Fix: strip hooks and move the model to this rank's device first.
    Enabled by default; set STDO_PATCH_TRL_FSDP=0 to disable.
    """
    import trl.trainer.grpo_trainer as grpo_module

    original = getattr(grpo_module, "prepare_fsdp", None)
    if original is None or getattr(original, "_stdo_patched", False):
        return

    def patched(model, accelerator):
        from accelerate.hooks import remove_hook_from_module

        before = next(model.parameters()).device
        had_map = getattr(model, "hf_device_map", None)

        remove_hook_from_module(model, recurse=True)
        if hasattr(model, "hf_device_map"):
            try:
                del model.hf_device_map
            except Exception:
                model.hf_device_map = None

        model.to(accelerator.device)
        after = next(model.parameters()).device

        print(
            f"[prepare_fsdp] rank={accelerator.process_index} "
            f"before={before} after={after} "
            f"target={accelerator.device} hf_device_map={had_map}",
            flush=True,
        )
        if after != accelerator.device:
            raise RuntimeError(
                f"[prepare_fsdp] rank={accelerator.process_index}: model on "
                f"{after}, expected {accelerator.device}"
            )
        return original(model, accelerator)

    patched._stdo_patched = True
    grpo_module.prepare_fsdp = patched


def _write_run_meta(args, stdo_config):
    import platform
    import subprocess
    import sys

    meta = {
        "argv": sys.argv,
        "args": {
            k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
            for k, v in vars(args).items()
        },
        "stdo_config": {
            **stdo_config.to_dict(),
            "c_min": stdo_config.c_min,
            "c_max": stdo_config.c_max,
        },
        "python": platform.python_version(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "stdo_env": {k: v for k, v in os.environ.items() if k.startswith("STDO_")},  # [env-record-v1]
    }
    try:
        import transformers
        import trl

        meta["versions"] = {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "trl": trl.__version__,
        }
        try:
            import vllm

            meta["versions"]["vllm"] = vllm.__version__
        except Exception:
            pass
    except Exception:
        pass
    try:
        root = os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        )
        meta["git_commit"] = (
            subprocess.check_output(
                ["git", "-C", root, "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except Exception:
        meta["git_commit"] = None

    name = f"run_meta_{os.environ.get('SLURM_JOB_ID', 'local')}.json"
    with open(os.path.join(args.output_dir, name), "w") as f:
        json.dump(meta, f, indent=2, default=str)


def _checkpoint_step(path):
    if not path or "checkpoint-" not in str(path):
        return None
    try:
        return int(str(path).rstrip("/").split("checkpoint-")[-1])
    except ValueError:
        return None


def main():
    args = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Run inside a GPU allocation.")

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)

    if os.environ.get("STDO_PATCH_TRL_FSDP", "1") != "0":
        _patch_trl_prepare_fsdp()

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    os.environ["STDO_ROLLOUT_LOG"] = os.path.join(args.output_dir, "rollouts")
    os.environ["STDO_MAX_COMPLETION_LENGTH"] = str(args.max_completion_length)
    if args.disable_diagnostics:
        os.environ["STDO_DISABLE_DIAGNOSTICS"] = "1"

    probe = (
        get_last_checkpoint(args.output_dir)
        if args.resume_from_checkpoint == "auto" and os.path.isdir(args.output_dir)
        else (None if args.resume_from_checkpoint == "auto" else args.resume_from_checkpoint)
    )
    probe_step = _checkpoint_step(probe)
    if probe_step is not None:
        os.environ["STDO_CALL_OFFSET"] = str(probe_step)

    tokenizer = load_tokenizer(args)
    model = load_policy_model(args)
    dataset = build_dataset(args)
    stdo_config = build_stdo_config(args)
    training_args = build_training_args(args, stdo_config)

    _ppstep = (
        args.per_device_train_batch_size * _world_size() * args.gradient_accumulation_steps
    ) // max(1, args.num_generations)
    if args.max_steps > 0 and len(dataset) != args.max_steps * _ppstep:
        print(
            f"[WARN] run length: max_steps={args.max_steps} x prompts/step={_ppstep} = "
            f"{args.max_steps * _ppstep} prompts, but dataset has {len(dataset)}. "
            "Match this to the old run (old: steps = max_samples / batch_size).",
            flush=True,
        )
    print(f"[dtype] policy param dtype: {next(model.parameters()).dtype}", flush=True)

    rank = int(os.environ.get("RANK", "0"))
    if rank == 0:
        try:
            _write_run_meta(args, stdo_config)
        except Exception as exc:
            print(f"[run_meta] failed: {exc!r}", flush=True)

        print("=" * 70)
        print("STDO + TRL")
        print("=" * 70)
        print(f"model: {args.model_name}")
        print(f"dataset_type: {args.dataset_type}")
        print(f"dataset_size: {len(dataset)}")
        print(f"num_generations: {args.num_generations}")
        print("max_completion_length:", args.max_completion_length)
        print("gradient_checkpointing:", training_args.gradient_checkpointing)
        print("diagnostics:", "OFF" if args.disable_diagnostics else "ON")
        print(
            "protocol:",
            f"mu={stdo_config.num_iterations}",
            f"reuse={getattr(stdo_config, 'reuse_correction', 'n/a')}",
            f"delta_anchor={getattr(stdo_config, 'delta_anchor', 'n/a')}",
            f"kl_mode={getattr(stdo_config, 'controller_kl_mode', 'n/a')}",
            f"cadence={getattr(stdo_config, 'controller_cadence', 'n/a')}",
        )
        print("=" * 70, flush=True)

    trainer = STDOTrainer(
        model=model,
        reward_funcs=[stdo_reward_func],
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        stdo_config=stdo_config,
    )

    try:
        _ref = getattr(trainer, "ref_model", None)
        if _ref is not None and rank == 0:
            print(f"[dtype] reference param dtype: {next(_ref.parameters()).dtype}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[dtype] reference dtype check skipped: {exc!r}", flush=True)

    m = str(stdo_config.method).upper()
    if m == "STDO" and bool(stdo_config.use_soft_ref_ema):
        if int(stdo_config.num_iterations) > 1:
            raise ValueError(
                "Soft-reference EMA is disabled for multi-iteration runs: "
                "updating pi_ref inside a reused rollout changes the objective."
            )
        trainer.add_callback(SoftRefEMACallback(trainer, stdo_config))
    elif m in {"GRPO_ADAPT_BETA", "GRPO_ADAPT_CLIP"}:
        trainer.add_callback(
            AdaptiveActuatorCallback(
                trainer, stdo_config, "beta" if m.endswith("BETA") else "clip"
            )
        )

    resume_path = None
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint == "auto":
            resume_path = (
                get_last_checkpoint(args.output_dir)
                if os.path.isdir(args.output_dir)
                else None
            )
        else:
            resume_path = args.resume_from_checkpoint

    if resume_path:
        restored = load_controller_state(stdo_config, resume_path)
        print(f"[resume] from {resume_path} | controller restored: {restored}", flush=True)
    else:
        print("[resume] starting from scratch", flush=True)

    if getattr(args, "use_vllm", False):
        trainer.add_callback(FSDPRootWarmupCallback(trainer))
    trainer.add_callback(ControllerStateCallback(stdo_config))
    if os.environ.get("STDO_OPT_LOG", "0") == "1":  # [opt-stats-v1]
        from stdo_trl.callbacks.optimizer_stats import OptimizerStatsCallback
        trainer.add_callback(OptimizerStatsCallback(trainer))
    # [stdo-patch:train-guard]
    if getattr(stdo_config, "guard_enabled", False):
        from stdo_trl.callbacks.stability_guard import StabilityGuardCallback
        trainer.add_callback(StabilityGuardCallback(trainer, stdo_config))
    if args.save_steps > 0:
        trainer.add_callback(SaveAtFinalStepCallback())
    trainer.add_callback(
        JsonlLogCallback(os.path.join(args.output_dir, "train_log.jsonl"))
    )

    trainer.train(resume_from_checkpoint=resume_path)
    trainer.accelerator.wait_for_everyone()

    if trainer.accelerator.is_main_process:
        final_dir = os.path.join(args.output_dir, "final")
        os.makedirs(final_dir, exist_ok=True)

        final_checkpoint = get_last_checkpoint(args.output_dir)
        global_step = int(trainer.state.global_step)
        ckpt_step = _checkpoint_step(final_checkpoint)
        matches = ckpt_step == global_step

        if final_checkpoint is None:
            print(
                "[final] WARNING: no checkpoint found in output_dir; "
                "evaluation with --run_dir will fail. Use save_steps > 0.",
                flush=True,
            )
        elif not matches:
            print(
                f"[final] WARNING: last checkpoint step {ckpt_step} != "
                f"global_step {global_step}.",
                flush=True,
            )

        final_manifest = {
            "final_checkpoint": final_checkpoint,
            "global_step": global_step,
            "checkpoint_step": ckpt_step,
            "checkpoint_is_final_step": bool(matches),
            "model_save_strategy": "checkpoint_only",
            "reason": (
                "Use final_checkpoint for evaluation or resume. "
                "Avoid a second FSDP FULL_STATE_DICT all-gather "
                "after training has ended."
            ),
        }
        with open(os.path.join(final_dir, "FINAL_CHECKPOINT.json"), "w") as f:
            json.dump(final_manifest, f, indent=2)

        state_keys = (
            "kl_ema", "u_c", "c_bar", "step_idx",
            "v_hat", "v_hat_step", "soft_ref_active", "soft_ref_steps",
            "u_state_kl", "u_state_clip", "prev_adv_std",
        )
        with open(os.path.join(final_dir, "stdo_controller_state.json"), "w") as f:
            json.dump(
                {k: getattr(stdo_config, k) for k in state_keys if hasattr(stdo_config, k)},
                f,
                indent=2,
            )

        with open(os.path.join(args.output_dir, "log_history.json"), "w") as f:
            json.dump(trainer.state.log_history, f, indent=2)

    trainer.accelerator.wait_for_everyone()


if __name__ == "__main__":
    main()