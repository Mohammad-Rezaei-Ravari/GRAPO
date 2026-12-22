"""STDO/GRAPO trainer built on top of TRL's GRPOTrainer.

The trainer has two explicit execution modes:

* strict + num_iterations=1: paper-faithful, reference-anchored GRAPO.
* old_anchor + num_iterations>1: documented rollout-reuse extension.

Generation-batch reuse and optimizer-iteration reuse are intentionally kept
separate. For controlled experiments, generation_batch_size must equal the
effective training batch size; num_iterations alone controls rollout reuse.
"""

from __future__ import annotations

import math
import os
import time
from collections import defaultdict
from numbers import Number
from typing import Any, Dict, Optional, Tuple

import torch
from trl import GRPOTrainer

from stdo.controller.reward_vector import install_runtime as _rv_install_runtime
from stdo_trl.losses.stdo_core import gate_response_mean, stdo_loss_from_trl_tensors


class STDOTrainer(GRPOTrainer):
    """TRL GRPO trainer with the GRAPO/STDO sequence-level objective."""

    _VALID_REUSE = {"strict", "old_anchor"}
    _VALID_CONTROLLER_KL = {"paper_sequence", "token_forward"}
    _VALID_CONTROLLER_CADENCE = {"optimizer_step", "rollout"}

    def __init__(self, *args, stdo_config, **kwargs):
        self.stdo_config = stdo_config
        super().__init__(*args, **kwargs)

        self._last_current_logps: Optional[torch.Tensor] = None
        self._last_gen_time: Optional[float] = None
        self._last_loss_forward_time: Optional[float] = None
        self._last_training_step_time: Optional[float] = None
        self._gen_time_acc = 0.0
        self._last_step_gen_time = 0.0
        self._ctrl_micro_idx = 0

        if not hasattr(self, "_metrics"):
            self._metrics = defaultdict(lambda: defaultdict(list))

        self._synchronize_runtime_config()
        _rv_install_runtime(self)
        self._validate_runtime_protocol()
        self._install_generation_timer()

        if self.accelerator.is_main_process:
            _keys = ("STDO_LOSS_AGG", "STDO_ADV_NORM", "STDO_ADV_POP_SCALE", "STDO_PAPER_METRICS", "STDO_DELTA_CAP", "STDO_CTRL_DELTA_CAP")
            print(
                "[STDO knobs] "
                + " ".join(f"{k}={os.environ.get(k, '-')}" for k in _keys)
                + f" legacy_compat={getattr(self.stdo_config, 'legacy_compat', None)}"
                + f" cfg_delta_cap={getattr(self.stdo_config, 'delta_cap', None)}"
                + f" cfg_ctrl_delta_cap={getattr(self.stdo_config, 'ctrl_delta_cap', None)}"
                + f" mask_truncated_completions={getattr(self.args, 'mask_truncated_completions', None)}"
                + f" method={self.stdo_config.method}",
                flush=True,
            )

    # ------------------------------------------------------------------
    # Runtime protocol
    # ------------------------------------------------------------------
    def _synchronize_runtime_config(self) -> None:
        num_iterations = int(
            getattr(self, "num_iterations", getattr(self.args, "num_iterations", 1))
        )
        self.stdo_config.num_iterations = num_iterations
        self.stdo_config.reuse_correction = str(
            getattr(self.stdo_config, "reuse_correction", "strict")
        ).lower()
        self.stdo_config.controller_kl_mode = str(
            getattr(self.stdo_config, "controller_kl_mode", "paper_sequence")
        ).lower()
        self.stdo_config.controller_update_cadence = str(
            getattr(self.stdo_config, "controller_update_cadence", "optimizer_step")
        ).lower()

    def _effective_train_batch_size(self) -> int:
        return (
            int(self.args.per_device_train_batch_size)
            * int(self.accelerator.num_processes)
            * max(1, int(self.args.gradient_accumulation_steps))
        )

    def _generation_batch_size(self) -> int:
        configured = getattr(self.args, "generation_batch_size", None)
        return (
            self._effective_train_batch_size()
            if configured is None
            else int(configured)
        )

    def _validate_runtime_protocol(self) -> None:
        if str(self.stdo_config.method).upper() != "STDO":
            return

        num_iterations = int(self.stdo_config.num_iterations)
        reuse = self.stdo_config.reuse_correction
        kl_mode = self.stdo_config.controller_kl_mode
        cadence = self.stdo_config.controller_update_cadence

        if num_iterations < 1:
            raise ValueError("num_iterations must be >= 1")
        if reuse not in self._VALID_REUSE:
            raise ValueError(f"reuse_correction must be one of {sorted(self._VALID_REUSE)}")
        if kl_mode not in self._VALID_CONTROLLER_KL:
            raise ValueError(
                f"controller_kl_mode must be one of {sorted(self._VALID_CONTROLLER_KL)}"
            )
        if cadence not in self._VALID_CONTROLLER_CADENCE:
            raise ValueError(
                "controller_update_cadence must be one of "
                f"{sorted(self._VALID_CONTROLLER_CADENCE)}"
            )

        ratio_level = str(getattr(self.stdo_config, "ratio_level", "sequence")).lower()
        length_power = float(getattr(self.stdo_config, "length_norm_power", 1.0))
        if reuse == "strict":
            if num_iterations != 1:
                raise ValueError(
                    "reuse_correction='strict' is paper-faithful and requires "
                    "num_iterations=1. Use reuse_correction='old_anchor' for the "
                    "explicit multi-iteration extension."
                )
            if (ratio_level != "sequence" or not math.isclose(length_power, 1.0)) and os.environ.get("STDO_ALLOW_ABLATION", "0") != "1":  # [ablation-env-v1]
                raise ValueError(
                    "Paper-faithful mode requires ratio_level='sequence' and "
                    "length_norm_power=1.0."
                )
        elif num_iterations == 1:
            raise ValueError(
                "reuse_correction='old_anchor' is only meaningful when "
                "num_iterations>1."
            )

        effective_batch = self._effective_train_batch_size()
        generation_batch = self._generation_batch_size()
        allow_stale = bool(
            getattr(self.stdo_config, "allow_stale_generation_batch", False)
        )
        if generation_batch != effective_batch and not allow_stale:
            raise ValueError(
                "generation_batch_size must equal the effective training batch "
                f"({effective_batch}), got {generation_batch}. A larger value "
                "creates a separate stale-generation protocol and must not be "
                "used to emulate num_iterations. Set num_iterations explicitly, "
                "or set allow_stale_generation_batch=True for a labeled ablation."
            )

        if self.accelerator.is_main_process:
            mode = "paper-strict" if reuse == "strict" else "multi-iteration-extension"
            print(
                "[STDO protocol] "
                f"mode={mode} num_iterations={num_iterations} "
                f"effective_batch={effective_batch} generation_batch={generation_batch} "
                f"controller_kl={kl_mode} controller_cadence={cadence}",
                flush=True,
            )

    def _install_generation_timer(self) -> None:
        original = self._generate_and_score_completions

        def timed_generation(*args, **kwargs):
            start = time.perf_counter()
            output = original(*args, **kwargs)
            elapsed = time.perf_counter() - start
            self._last_gen_time = elapsed
            self._gen_time_acc += elapsed
            return output

        self._generate_and_score_completions = timed_generation

    # ------------------------------------------------------------------
    # Metric utilities
    # ------------------------------------------------------------------
    @staticmethod
    def _diagnostics_enabled() -> bool:
        return os.environ.get("STDO_DISABLE_DIAGNOSTICS", "0") != "1"

    @staticmethod
    def _safe_float(value) -> Optional[float]:
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                return None
            value = value.detach().float().item()
        if not isinstance(value, Number):
            return None
        value = float(value)
        return value if math.isfinite(value) else None

    def _metric_bucket(self, mode: str):
        bucket = self._metrics.get(mode) if hasattr(self._metrics, "get") else None
        if isinstance(bucket, dict):
            return bucket
        # Compatibility with older TRL layouts. Current project uses the
        # mode-scoped layout, but this prevents silent corruption after upgrades.
        if mode not in self._metrics or not isinstance(self._metrics[mode], dict):
            self._metrics[mode] = defaultdict(list)
        return self._metrics[mode]

    def _log_metrics(self, mode: str, values: Dict[str, Any]) -> None:
        """Gather all scalar metrics in one fixed-layout collective."""
        if not values:
            return
        names = sorted(values)
        packed = [
            float("nan") if self._safe_float(values[name]) is None
            else self._safe_float(values[name])
            for name in names
        ]
        local = torch.tensor(packed, dtype=torch.float32, device=self.accelerator.device)
        gathered = self.accelerator.gather(local).detach().float().reshape(-1, len(names))
        reduced = torch.nanmean(gathered, dim=0)
        bucket = self._metric_bucket(mode)
        for index, name in enumerate(names):
            value = float(reduced[index].item())
            if math.isfinite(value):
                bucket[name].append(value)

    def _reduce_scalar(self, value: float) -> float:
        tensor = torch.as_tensor(
            float(value), dtype=torch.float64, device=self.accelerator.device
        )
        return float(self.accelerator.reduce(tensor, reduction="mean").item())

    @staticmethod
    def _local_pearson(x: torch.Tensor, y: torch.Tensor) -> float:
        # Kept local; _log_metrics performs the single synchronized reduction.
        # This avoids rank-conditional collectives when a rank has no valid row.
        x = x.detach().float().flatten()
        y = y.detach().float().flatten()
        finite = torch.isfinite(x) & torch.isfinite(y)
        x, y = x[finite], y[finite]
        if x.numel() < 3:
            return 0.0
        x = x - x.mean()
        y = y - y.mean()
        denominator = (x.square().sum() * y.square().sum()).sqrt()
        if not torch.isfinite(denominator) or denominator <= 0:
            return 0.0
        result = float(((x * y).sum() / denominator).item())
        return result if math.isfinite(result) else 0.0

    # ------------------------------------------------------------------
    # Timing and diagnostics
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _log_timing_metrics(self, model) -> None:
        mode = "train" if model.training else "eval"
        generation = float(self._last_step_gen_time or 0.0)
        forward = self._last_loss_forward_time
        step = self._last_training_step_time
        backward_estimate = 0.0
        if forward is not None and step is not None:
            backward_estimate = max(0.0, float(step) - float(forward) - generation)
        peak_memory = (
            torch.cuda.max_memory_allocated(self.accelerator.device) / 1024**3
            if torch.cuda.is_available()
            else 0.0
        )
        self._log_metrics(
            mode,
            {
                "time_generate": generation,
                "diag_time_loss_forward": float(forward or 0.0),
                "diag_time_step_compute": float(step or 0.0),
                "diag_time_backward_est": backward_estimate,
                "cmp_cuda_max_mem_gb": peak_memory,
            },
        )

    @torch.no_grad()
    def _log_common_metrics(self, model, inputs) -> None:
        mode = "train" if model.training else "eval"
        mask = inputs["completion_mask"].float()
        token_counts = mask.sum(dim=1)
        valid = token_counts > 0
        lengths = token_counts.clamp_min(1.0)
        advantages = inputs["advantages"].reshape(mask.shape[0], -1)[:, 0].float()

        current = self._last_current_logps
        reference = inputs.get("ref_per_token_logps")
        delta_seq = None
        kl_seq = 0.0
        delta_abs = 0.0
        has_reference = 0.0

        if (
            current is not None
            and reference is not None
            and current.shape == reference.shape
            and valid.any()
        ):
            delta_seq = ((current.float() - reference.float()) * mask).sum(1) / lengths
            valid_delta = delta_seq[valid]
            exp_cap = float(getattr(self.stdo_config, "kl_exp_cap", 30.0))
            kl_proxy = torch.expm1(valid_delta.clamp(max=exp_cap)) - valid_delta.clamp(max=exp_cap)
            kl_seq = float(kl_proxy.mean().item())
            delta_abs = float(valid_delta.abs().mean().item())
            has_reference = 1.0

        valid_lengths = lengths[valid]
        valid_advantages = advantages[valid]
        corr_len_adv = self._local_pearson(valid_lengths, valid_advantages)
        corr_len_delta = (
            self._local_pearson(valid_lengths, delta_seq[valid])
            if delta_seq is not None and valid.any()
            else 0.0
        )

        delta_abs_short = None
        delta_abs_long = None
        if delta_seq is not None and valid.sum() > 1:
            local_lengths = lengths[valid]
            local_delta = delta_seq[valid]
            median = local_lengths.median()
            short = local_lengths <= median
            long = local_lengths > median
            if short.any():
                delta_abs_short = float(local_delta[short].abs().mean().item())
            if long.any():
                delta_abs_long = float(local_delta[long].abs().mean().item())

        sampling = None
        for key in ("sampling_per_token_logps", "vllm_per_token_logps"):
            if inputs.get(key) is not None:
                sampling = inputs[key]
                break

        sampling_has = 0.0
        sampling_abs = 0.0
        sampling_k3 = 0.0
        if sampling is not None and current is not None and sampling.shape == current.shape:
            log_ratio = current.float() - sampling.float()
            n_tokens = mask.sum().clamp_min(1.0)
            sampling_abs = float((log_ratio.abs() * mask).sum().div(n_tokens).item())
            safe_ratio = log_ratio.clamp(min=-30.0)
            k3 = torch.expm1(-safe_ratio) + safe_ratio
            sampling_k3 = float((k3 * mask).sum().div(n_tokens).item())
            sampling_has = 1.0

        curvature = float(getattr(self.stdo_config, "c_bar", 0.0))
        c_min = float(getattr(self.stdo_config, "c_min", 0.0))
        c_max = float(getattr(self.stdo_config, "c_max", 0.0))
        c_span = max(c_max - c_min, 1e-12)
        tolerance = 0.02 * c_span
        target_kl = float(getattr(self.stdo_config, "target_kl", 0.02))

        gate_response = 0.0
        if delta_seq is not None and valid.any():
            gate_response = gate_response_mean(
                delta_seq[valid], curvature, self.stdo_config
            )

        values = {
            "cmp_kl_seq": kl_seq,
            "cmp_delta_abs": delta_abs,
            "cmp_has_ref": has_reference,
            "cmp_adv_std": (
                float(valid_advantages.std(unbiased=False).item())
                if valid_advantages.numel() > 1 else 0.0
            ),
            "cmp_seq_len": (
                float(valid_lengths.mean().item()) if valid_lengths.numel() else 0.0
            ),
            "cmp_corr_len_adv": corr_len_adv,
            "cmp_corr_len_delta": corr_len_delta,
            "cmp_delta_abs_short": delta_abs_short,
            "cmp_delta_abs_long": delta_abs_long,
            "cmp_c_near_min": float(curvature <= c_min + tolerance),
            "cmp_c_near_max": float(curvature >= c_max - tolerance),
            "cmp_c_normalized": (curvature - c_min) / c_span,
            "cmp_kl_rel_error": abs(kl_seq - target_kl) / max(target_kl, 1e-12),
            "cmp_gate_deriv_mean": gate_response,
            "cmp_vllm_has": sampling_has,
            "cmp_vllm_logp_abs": sampling_abs,
            "cmp_vllm_k3": sampling_k3,
        }
        self._log_metrics(mode, values)

    # ------------------------------------------------------------------
    # Optimization
    # ------------------------------------------------------------------
    def training_step(self, model, inputs, num_items_in_batch=None):
        self._gen_time_acc = 0.0
        start = time.perf_counter()
        output = super().training_step(model, inputs, num_items_in_batch)
        self._last_training_step_time = time.perf_counter() - start
        self._last_step_gen_time = self._gen_time_acc
        return output

    def _controller_update_due(self, model) -> bool:
        if not model.training:
            return False
        gradient_accumulation = max(
            1, int(getattr(self.args, "gradient_accumulation_steps", 1))
        )
        first_microbatch = self._ctrl_micro_idx % gradient_accumulation == 0
        self._ctrl_micro_idx += 1
        if not first_microbatch:
            return False
        cadence = self.stdo_config.controller_update_cadence
        if cadence == "optimizer_step":
            return True
        return int(self.state.global_step) % int(self.stdo_config.num_iterations) == 0

    @staticmethod
    def _unpack_logprob_output(output) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if isinstance(output, dict):
            logps = output.get("logps")
            entropies = output.get("entropies", output.get("entropy"))
        elif isinstance(output, (tuple, list)):
            if not output:
                raise RuntimeError("TRL returned an empty log-probability output")
            logps = output[0]
            entropies = output[1] if len(output) > 1 else None
        else:
            logps, entropies = output, None
        if not isinstance(logps, torch.Tensor):
            raise TypeError("TRL log-probability helper did not return a tensor")
        return logps, entropies

    def _current_logprobs_and_entropy(self, model, inputs):
        prompt_ids = inputs["prompt_ids"]
        completion_ids = inputs["completion_ids"]
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat(
            [inputs["prompt_mask"], inputs["completion_mask"]], dim=1
        )
        output = self._get_per_token_logps_and_entropies(
            model=model,
            input_ids=input_ids,
            attention_mask=attention_mask,
            logits_to_keep=completion_ids.shape[1],
            compute_entropy=True,
            pixel_values=inputs.get("pixel_values"),
            image_grid_thw=inputs.get("image_grid_thw"),
            num_images=inputs.get("num_images"),
            pixel_attention_mask=inputs.get("pixel_attention_mask"),
            image_sizes=inputs.get("image_sizes"),
            token_type_ids=inputs.get("token_type_ids"),
            mm_token_type_ids=inputs.get("mm_token_type_ids"),
            image_position_ids=inputs.get("image_position_ids"),
        )
        return self._unpack_logprob_output(output)

    def _resolve_old_logprobs(self, inputs, current_logprobs):
        old_logprobs = inputs.get("old_per_token_logps")
        num_iterations = int(self.stdo_config.num_iterations)
        reuse = self.stdo_config.reuse_correction
        if old_logprobs is None:
            if num_iterations > 1 or reuse == "old_anchor":
                raise RuntimeError(
                    "TRL did not provide old_per_token_logps for a reused rollout. "
                    "Do not replace it with current_logprobs: that would erase "
                    "the old-policy anchor. Verify that GRPOConfig.num_iterations "
                    "was set before constructing STDOTrainer. Input keys: "
                    f"{sorted(inputs)}"
                )
            old_logprobs = current_logprobs.detach()
        return old_logprobs

    @torch.no_grad()
    def _log_paper_metrics(self, model, inputs, current=None, entropies=None):
        # Same definitions for every method (old-code definitions):
        #   pm_kl_seq   : mean over sequences of exp(r)-1-r, r = mean-token log-ratio
        #                 (token logprobs clipped to [-20,0], r clipped to +-10) == old kl_batch
        #   pm_kl_signed: mean of r                                             == old kl_mean
        #   pm_delta_abs: mean |r|
        #   pm_kl_token_k3: token-level forward k3 (TRL's "kl")
        #   pm_entropy_seqmean: mean over sequences of mean token entropy       == old policy_entropy_mean
        #   pm_entropy_tokmean: token-weighted entropy                          == TRL "entropy"
        #   pm_resp_len : mean #generated tokens excluding EOS/special tokens   == old mean_output_len
        #   pm_gate_sat2: fraction |c*delta| > 2 (STDO only)                    == old gate_sat_2
        if os.environ.get("STDO_PAPER_METRICS", "1") != "1":
            return
        ref = inputs.get("ref_per_token_logps")
        if ref is None:
            return
        mode = "train" if model.training else "eval"
        if current is None:
            current, entropies = self._current_logprobs_and_entropy(model, inputs)
        mask = self._legacy_loss_mask(inputs).float()
        lengths = mask.sum(dim=1)
        valid = lengths > 0
        safe_len = lengths.clamp_min(1.0)
        cur_raw = current.detach().float()
        ref_raw = ref.detach().float()
        cur = cur_raw.clamp(min=-20.0, max=0.0)
        rf = ref_raw.clamp(min=-20.0, max=0.0)
        r_raw = ((cur - rf) * mask).sum(dim=1) / safe_len
        r = r_raw.clamp(-10.0, 10.0)[valid]
        kl_seq = (torch.expm1(r) - r).clamp(min=0.0).mean()
        d_tok = cur_raw - ref_raw
        k3 = torch.expm1(-d_tok.clamp(min=-30.0)) + d_tok.clamp(min=-30.0)
        values = {
            "pm_kl_seq": kl_seq,
            "pm_kl_signed": r.mean(),
            "pm_delta_abs": r.abs().mean(),
            "pm_kl_token_k3": (k3 * mask).sum() / mask.sum().clamp_min(1.0),
            "pm_resp_len": lengths[valid].mean(),
        }
        if entropies is not None:
            ent = entropies.detach().float()
            values["pm_entropy_seqmean"] = ((ent * mask).sum(dim=1) / safe_len)[valid].mean()
            values["pm_entropy_tokmean"] = (ent * mask).sum() / mask.sum().clamp_min(1.0)
        if str(self.stdo_config.method).upper() == "STDO":
            c = float(getattr(self.stdo_config, "c_bar", 0.0))
            x = (c * r_raw.clamp(-20.0, 20.0)[valid]).abs()
            values["pm_gate_sat2"] = (x > 2.0).float().mean()
        if str(self.stdo_config.method).upper() in {"GRPO_ADAPT_BETA", "GRPO_ADAPT_CLIP"}:  # [adapt-inputs-v1]
            _adv = inputs["advantages"].detach().float().reshape(mask.shape[0], -1)[:, 0][valid]
            values["cmp_kl_seq"] = kl_seq
            values["cmp_adv_std"] = (_adv.std(unbiased=False) if _adv.numel() > 1
                                     else torch.zeros((), device=kl_seq.device))
        self._log_metrics(mode, values)

    def _legacy_loss_mask(self, inputs):
        # Old code decoded with skip_special_tokens, so EOS/special tokens were never
        # in the loss nor in the length normaliser. Attention mask is left untouched.
        mask = inputs["completion_mask"]
        if not bool(getattr(self.stdo_config, "legacy_compat", False)):
            return mask
        ids = inputs["completion_ids"]
        special = torch.as_tensor(
            sorted(set(self.processing_class.all_special_ids)),
            device=ids.device, dtype=ids.dtype,
        )
        keep = ~torch.isin(ids, special)
        return mask * keep.to(mask.dtype)

    # [stdo-patch:trainer-sampling-logps]
    @staticmethod
    def _sampling_logps(inputs):
        for key in ("sampling_per_token_logps", "vllm_per_token_logps"):
            if inputs.get(key) is not None:
                return inputs[key]
        return None

    def _global_masked_entropy(self, entropies, inputs):  # [entropy-global-v1]
        m = self._legacy_loss_mask(inputs).to(entropies.dtype)
        num = float((entropies.detach().float() * m.float()).sum().item())
        den = float(m.float().sum().item())
        num = float(self._reduce_scalar(num)); den = float(self._reduce_scalar(den))
        return num / max(den, 1e-12)

    def _compute_loss(self, model, inputs):
        start = time.perf_counter()
        if str(self.stdo_config.method).upper() != "STDO":
            loss = super()._compute_loss(model, inputs)
            self._last_loss_forward_time = time.perf_counter() - start
            self._log_paper_metrics(model, inputs)
            self._log_timing_metrics(model)
            return loss

        required = {
            "prompt_ids",
            "prompt_mask",
            "completion_ids",
            "completion_mask",
            "advantages",
            "ref_per_token_logps",
        }
        missing = sorted(key for key in required if inputs.get(key) is None)
        if missing:
            hint = (
                " Set GRPOConfig.beta to a tiny non-zero value such as 1e-8 "
                "so TRL prepares ref_per_token_logps."
                if "ref_per_token_logps" in missing else ""
            )
            raise KeyError(f"STDOTrainer missing required inputs: {missing}.{hint}")

        current_logprobs, entropies = self._current_logprobs_and_entropy(model, inputs)
        self._last_current_logps = current_logprobs.detach()
        old_logprobs = self._resolve_old_logprobs(inputs, current_logprobs)
        advantages = inputs["advantages"]
        if advantages.ndim == 1:
            advantages = advantages[:, None]
        if os.environ.get("STDO_ADV_POP_SCALE", "0") == "1":
            # TRL scales by the unbiased group std, old code by the population RMS:
            # A_old = A_trl * sqrt(G / (G - 1)); all-equal groups stay exactly 0.
            _g = int(getattr(self, "num_generations", self.args.num_generations))
            if _g > 1:
                advantages = advantages * math.sqrt(_g / (_g - 1.0))

        loss, metrics = stdo_loss_from_trl_tensors(
            current_logprobs=current_logprobs,
            old_logprobs=old_logprobs,
            reference_logprobs=inputs["ref_per_token_logps"],
            advantages=advantages,
            completion_mask=self._legacy_loss_mask(inputs),
            config=self.stdo_config,
            reduce_fn=self._reduce_scalar,
            update_controller=self._controller_update_due(model),
            sampling_logprobs=self._sampling_logps(inputs),  # [stdo-patch:trainer-call],
        entropy=(self._global_masked_entropy(entropies, inputs) if entropies is not None else None),  # [entropy-global-v1]
        global_step=int(self.state.global_step) if model.training else None,
    )
        if not torch.isfinite(loss):
            raise FloatingPointError("STDO loss is NaN or Inf")

        mode = "train" if model.training else "eval"
        if entropies is not None:
            mask = inputs["completion_mask"].float()
            metrics["entropy"] = (entropies.float() * mask).sum() / mask.sum().clamp_min(1.0)
        self._log_metrics(mode, metrics)

        self._last_loss_forward_time = time.perf_counter() - start
        self._log_timing_metrics(model)
        self._log_paper_metrics(model, inputs, current_logprobs, entropies)
        if self._diagnostics_enabled():
            self._log_common_metrics(model, inputs)
        return loss
