# JSONLLogger / ExperimentLogger
import json
import os
import platform
import socket
import time
from datetime import datetime, timezone


import numpy as np
import torch


try:
    import wandb
except ImportError:
    wandb = None


class JSONLLogger:
    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path = path

    def log(self, record: dict):
        safe = self._sanitize_record(record)

        with open(self.path, "a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    safe,
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )

    @staticmethod
    def _to_python(value):
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu()

            if value.numel() == 1:
                return value.item()

            return value.flatten().tolist()

        if isinstance(value, np.ndarray):
            return value.tolist()

        if isinstance(value, np.generic):
            return value.item()

        if isinstance(value, dict):
            return {
                str(key): JSONLLogger._to_python(item)
                for key, item in value.items()
            }

        if isinstance(value, (list, tuple)):
            return [
                JSONLLogger._to_python(item)
                for item in value
            ]

        if isinstance(value, float) and not np.isfinite(value):
            return None

        return value

    @classmethod
    def _sanitize_record(cls, record: dict) -> dict:
        safe = {}

        for key, value in record.items():
            converted = cls._to_python(value)

            if converted is None:
                continue

            safe[str(key)] = converted

        return safe


class ExperimentLogger:
    def __init__(
        self,
        run_dir: str,
        metadata: dict | None = None,
        gpu_hourly_cost_usd: float | None = None,
    ):
        self.run_dir = run_dir
        os.makedirs(run_dir, exist_ok=True)

        self.train_path = os.path.join(
            run_dir,
            "train.jsonl",
        )
        self.events_path = os.path.join(
            run_dir,
            "collapse_events.jsonl",
        )
        self.summary_path = os.path.join(
            run_dir,
            "run_summary.json",
        )
        self.metadata_path = os.path.join(
            run_dir,
            "run_metadata.json",
        )

        self.start_time = time.perf_counter()
        self.last_step_time = self.start_time

        self.total_tokens = 0
        self.total_tokens_scored = 0
        self.total_steps = 0
        self.total_rollouts = 0

        self.total_rollout_time_sec = 0.0
        self.total_update_time_sec = 0.0
        self.total_optimizer_time_sec = 0.0
        self.total_forward_time_sec = 0.0
        self.total_backward_time_sec = 0.0
        self.total_reference_update_time_sec = 0.0

        self.peak_memory_mb = 0.0
        self.num_nan_steps = 0
        self.num_grad_spikes = 0
        self.total_anomaly_steps = 0

        self.collapse = False
        self.collapse_reason = None
        self.collapse_step = None

        self.first_step = None
        self.last_step = None
        self.finalized = False

        self.gpu_hourly_cost_usd = gpu_hourly_cost_usd

        metadata = dict(metadata or {})
        metadata.update({
            "start_time_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "gpu_name": (
                torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else None
            ),
        })

        self._write_json(self.metadata_path, metadata)

    def log_step(self, record: dict):
        now = time.perf_counter()

        record = dict(record)

        step = record.get("step")
        if self.first_step is None:
            self.first_step = step
        self.last_step = step

        step_time = record.get(
            "step_time_sec",
            now - self.last_step_time,
        )
        self.last_step_time = now

        record["step_time_sec"] = float(step_time)

        tokens_generated = int(
            record.get("tokens_generated", 0)
        )
        tokens_scored = int(
            record.get("tokens_scored", 0)
        )

        self.total_tokens += tokens_generated
        self.total_tokens_scored += tokens_scored
        self.total_steps += 1

        # rollout_completed فقط باید در نخستین update هر batch برابر ۱ باشد.
        # پیش‌فرض ۰ است تا updateهای mu_idx > 0 rollout تکراری نشمارند.
        self.total_rollouts += int(
            record.get("rollout_completed", 0)
        )

        self.total_rollout_time_sec += float(
            record.get("rollout_time_sec", 0.0)
        )
        self.total_update_time_sec += float(
            record.get("update_time_sec", 0.0)
        )
        self.total_optimizer_time_sec += float(
            record.get("optimizer_time_sec", 0.0)
        )
        self.total_forward_time_sec += float(
            record.get("forward_time_sec", 0.0)
        )
        self.total_backward_time_sec += float(
            record.get("backward_time_sec", 0.0)
        )
        self.total_reference_update_time_sec += float(
            record.get("reference_update_time_sec", 0.0)
        )

        anomaly_flags = record.get(
            "anomaly_flags",
            [],
        )
        if anomaly_flags:
            self.total_anomaly_steps += 1

        grad_spike = int(
            record.get("grad_spike", 0)
        )
        if grad_spike:
            self.num_grad_spikes += 1

        grad_nan = int(
            record.get("grad_nan", 0)
        )
        loss_nan = int(
            record.get("loss_nan", 0)
        )
        self.num_nan_steps += max(
            grad_nan,
            loss_nan,
        )

        record["total_tokens_generated"] = self.total_tokens
        record["total_tokens_scored"] = self.total_tokens_scored

        record["tokens_per_sec"] = (
            tokens_generated / step_time
            if step_time > 0.0
            else 0.0
        )
        record["scored_tokens_per_sec"] = (
            tokens_scored / step_time
            if step_time > 0.0
            else 0.0
        )

        if torch.cuda.is_available():
            allocated = (
                torch.cuda.memory_allocated() / 1024**2
            )
            reserved = (
                torch.cuda.memory_reserved() / 1024**2
            )
            peak = (
                torch.cuda.max_memory_allocated() / 1024**2
            )

            record["gpu_memory_allocated_mb"] = allocated
            record["gpu_memory_reserved_mb"] = reserved
            record["gpu_peak_memory_mb"] = peak

            self.peak_memory_mb = max(
                self.peak_memory_mb,
                peak,
            )

        self._append_jsonl(
            self.train_path,
            record,
        )

    def log_event(self, event: dict):
        self._append_jsonl(
            self.events_path,
            event,
        )

    def log_anomaly(
        self,
        step: int,
        flags: list[str],
        metrics: dict | None = None,
    ):
        if not flags:
            return

        self.log_event({
            "event": "anomaly",
            "timestamp_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "step": int(step),
            "flags": list(flags),
            "metrics": metrics or {},
        })

    def mark_collapse(
        self,
        step: int,
        reason: str,
        metrics: dict | None = None,
    ):
        if self.collapse:
            return

        self.collapse = True
        self.collapse_step = int(step)
        self.collapse_reason = str(reason)

        self.log_event({
            "event": "collapse",
            "timestamp_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "step": int(step),
            "reason": str(reason),
            "metrics": metrics or {},
        })

    def finalize(self, extra: dict | None = None):
        if self.finalized:
            return

        self.finalized = True

        self.total_time_sec = (
            time.perf_counter() - self.start_time
        )
        gpu_hours = (
            self.total_time_sec / 3600.0
        )

        summary = {
            "status": (
                "collapsed"
                if self.collapse
                else "completed"
            ),
            "total_time_sec": self.total_time_sec,
            "total_training_steps": self.total_steps,
            "first_step": self.first_step,
            "last_step": self.last_step,
            "total_rollouts": self.total_rollouts,

            "total_generated_tokens": self.total_tokens,
            "total_scored_tokens": self.total_tokens_scored,

            "mean_tokens_per_sec": (
                self.total_tokens / self.total_time_sec
                if self.total_time_sec > 0.0
                else 0.0
            ),
            "mean_scored_tokens_per_sec": (
                self.total_tokens_scored / self.total_time_sec
                if self.total_time_sec > 0.0
                else 0.0
            ),

            "total_rollout_time_sec": self.total_rollout_time_sec,
            "total_update_time_sec": self.total_update_time_sec,
            "total_optimizer_time_sec": self.total_optimizer_time_sec,
            "total_forward_time_sec": self.total_forward_time_sec,
            "total_backward_time_sec": self.total_backward_time_sec,
            "total_reference_update_time_sec": self.total_reference_update_time_sec,

            "peak_gpu_memory_mb": self.peak_memory_mb,

            "collapse": self.collapse,
            "collapse_reason": self.collapse_reason,
            "collapse_step": self.collapse_step,
            "num_nan_steps": self.num_nan_steps,
            "num_grad_spikes": self.num_grad_spikes,
            "num_anomaly_steps": self.total_anomaly_steps,

            "gpu_hours": gpu_hours,
            "estimated_gpu_cost_usd": (
                gpu_hours * self.gpu_hourly_cost_usd
                if self.gpu_hourly_cost_usd is not None
                else None
            ),
            "finalized_at_utc": datetime.now(
                timezone.utc
            ).isoformat(),
        }

        if extra:
            summary.update(extra)

        self._write_json(
            self.summary_path,
            summary,
        )

    @staticmethod
    def _to_python(value):
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu()

            if value.numel() == 1:
                return value.item()

            return value.flatten().tolist()

        if isinstance(value, np.ndarray):
            return value.tolist()

        if isinstance(value, np.generic):
            return value.item()

        if isinstance(value, dict):
            return {
                str(key): ExperimentLogger._to_python(item)
                for key, item in value.items()
            }

        if isinstance(value, (list, tuple)):
            return [
                ExperimentLogger._to_python(item)
                for item in value
            ]

        if isinstance(value, float) and not np.isfinite(value):
            return None

        return value

    @classmethod
    def _sanitize_record(cls, record: dict) -> dict:
        safe = {}

        for key, value in record.items():
            converted = cls._to_python(value)

            if converted is None:
                continue

            safe[str(key)] = converted

        return safe

    @classmethod
    def _append_jsonl(cls, path: str, record: dict):
        safe_record = cls._sanitize_record(record)

        with open(path, "a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    safe_record,
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )

    @classmethod
    def _write_json(cls, path: str, record: dict):
        safe_record = cls._sanitize_record(record)

        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                safe_record,
                f,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )