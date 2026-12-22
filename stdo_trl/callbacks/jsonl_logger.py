import glob
import json
import math
import os
import time
from collections import deque

from transformers import TrainerCallback


class JsonlLogCallback(TrainerCallback):
    """
    Reviewer-oriented metrics logger.

    - Uses TRL's own grad_norm (no manual FSDP-shard recomputation).
    - Keeps reward/entropy/grad histories inside the callback, so they are
      not cleared by Trainer metric flushing.
    - Aggregates response-length / truncation metrics from the rollout files
      written by stdo_trl.rewards.functions (all ranks, incremental reads).
    """

    def __init__(
        self,
        path,
        grad_window=100,
        reward_ema_beta=0.95,
        entropy_ema_beta=0.95,
        warmup_steps=20,
    ):
        self.path = path
        self.grad_history = deque(maxlen=grad_window)
        self.reward_ema = None
        self.entropy_ema = None
        self.reward_ema_beta = float(reward_ema_beta)
        self.entropy_ema_beta = float(entropy_ema_beta)
        self.warmup_steps = int(warmup_steps)
        self.collapse_count = 0
        self.run_start_time = None
        self._rollout_offsets = {}

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _finite_float(value, default=0.0):
        try:
            value = float(value)
        except (TypeError, ValueError):
            return float(default)
        return value if math.isfinite(value) else float(default)

    @staticmethod
    def _median(values):
        if not values:
            return 0.0
        ordered = sorted(values)
        n = len(ordered)
        mid = n // 2
        if n % 2:
            return float(ordered[mid])
        return float((ordered[mid - 1] + ordered[mid]) / 2.0)

    @staticmethod
    def _append_jsonl(path, row):
        with open(path, "a", encoding="utf-8") as file:
            file.write(json.dumps(row, default=str) + "\n")

    def _read_new_rollouts(self):
        """Return rollout rows written by all ranks since the last call."""
        base = os.environ.get("STDO_ROLLOUT_LOG")
        if not base:
            return []

        records = []
        for path in sorted(glob.glob(f"{base}.rank*.jsonl")):
            offset = self._rollout_offsets.get(path, 0)
            try:
                with open(path, "rb") as file:
                    file.seek(offset)
                    data = file.read()
            except OSError:
                continue

            # Consume complete lines only; a partial last line is re-read
            # at the next log.
            last_newline = data.rfind(b"\n")
            if last_newline < 0:
                continue

            complete = data[: last_newline + 1]
            self._rollout_offsets[path] = offset + len(complete)

            for line in complete.decode("utf-8", errors="replace").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("event") == "rollout":
                    records.append(row)

        return records

    def _rollout_metrics(self):
        records = self._read_new_rollouts()
        if not records:
            return {}

        correct, incorrect, truncated = [], [], []

        for row in records:
            length = self._finite_float(row.get("completion_length"))
            if self._finite_float(row.get("is_correct")) >= 0.5:
                correct.append(length)
            else:
                incorrect.append(length)
            if self._finite_float(row.get("is_truncated")) >= 0.5:
                truncated.append(length)

        metrics = {
            "cmp_rollout_count": float(len(records)),
            "cmp_truncated_frac": len(truncated) / len(records),
        }

        # Keys are omitted (not zero-filled) when a group is empty, so
        # run-level means are not biased by fake zeros.
        if correct:
            metrics["cmp_len_correct"] = sum(correct) / len(correct)
        if incorrect:
            metrics["cmp_len_incorrect"] = sum(incorrect) / len(incorrect)
        if truncated:
            metrics["cmp_truncated_len"] = sum(truncated) / len(truncated)

        return metrics

    # ------------------------------------------------------------------
    # callbacks
    # ------------------------------------------------------------------
    def on_train_begin(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            self.run_start_time = time.time()

            # Skip rollout records written by earlier runs/resumes.
            base = os.environ.get("STDO_ROLLOUT_LOG")
            if base:
                for path in glob.glob(f"{base}.rank*.jsonl"):
                    try:
                        self._rollout_offsets[path] = os.path.getsize(path)
                    except OSError:
                        pass

    def on_step_begin(self, args, state, control, **kwargs):
        # Lets rollout records carry the optimizer step (STDO_TRAIN_STEP).
        os.environ["STDO_TRAIN_STEP"] = str(int(state.global_step))

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not state.is_world_process_zero or not logs:
            return

        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)

        if self.run_start_time is None:
            self.run_start_time = time.time()

        # TRL also logs aggregate rows (train_runtime, eval_*, ...) that carry no
        # per-step metrics; they must not feed the EMA / collapse detectors.
        if "reward" not in logs and "grad_norm" not in logs:
            self._append_jsonl(
                self.path,
                {
                    "event": "aux_log",
                    "step": int(state.global_step),
                    "time": time.time(),
                    **logs,
                },
            )
            return

        row = {
            "event": "step_log",
            "step": int(state.global_step),
            "time": time.time(),
            **logs,
        }

        # Response-length / truncation metrics from rollout files.
        row.update(self._rollout_metrics())

        # old-anchor sanity: delta_old must become non-zero after warmup
        if float(row.get("stdo_anchor_is_old", 0.0)) > 0.5:
            _d = self._finite_float(row.get("stdo_delta_old_abs"))
            self._old_seen_max = max(getattr(self, "_old_seen_max", 0.0), _d)
            if int(state.global_step) == 20 and self._old_seen_max < 1e-6:
                msg = ("delta_anchor=old but stdo_delta_old_abs stayed ~0 for 20 steps; "
                       "check num_iterations>=2 and old_per_token_logps")
                print("[jsonl-logger] WARNING: " + msg, flush=True)
                flag = os.path.join(os.path.dirname(self.path) or ".", "DELTA_OLD_INVALID.txt")
                with open(flag, "w", encoding="utf-8") as fh:
                    fh.write(msg + "\n")

        # Time decomposition: backward = step - loss_forward - generation.
        step_compute = self._finite_float(row.get("diag_time_step_compute"))
        loss_forward = self._finite_float(row.get("diag_time_loss_forward"))
        generation = self._finite_float(row.get("time_generate"))
        row["diag_time_backward_est"] = max(
            0.0, step_compute - loss_forward - generation
        )

        # Gradient norm from TRL (synchronized, pre-clipping value).
        grad_norm = row.get("grad_norm")
        if grad_norm is not None:
            grad_norm = self._finite_float(grad_norm)
            prior = list(self.grad_history)
            median_prior = self._median(prior)
            grad_spike = float(
                len(prior) >= 10
                and median_prior > 0.0
                and grad_norm > 5.0 * median_prior
            )
            self.grad_history.append(grad_norm)
            row["diag_grad_norm_trl"] = grad_norm
            row["diag_grad_norm_median100"] = median_prior
            row["diag_grad_spike"] = grad_spike
        else:
            row["diag_grad_norm_trl"] = 0.0
            row["diag_grad_norm_median100"] = 0.0
            row["diag_grad_spike"] = 0.0

        # Reward-drop / entropy-collapse with persistent EMAs.
        reward = self._finite_float(row.get("reward"))
        entropy = self._finite_float(row.get("entropy"))
        step = int(state.global_step)

        reward_drop = 0.0
        entropy_collapse = 0.0

        if self.reward_ema is None:
            self.reward_ema = reward
        elif step >= self.warmup_steps:
            reward_drop = float(reward < self.reward_ema - 0.5)

        if self.entropy_ema is None:
            self.entropy_ema = entropy
        elif step >= self.warmup_steps and self.entropy_ema > 0.0:
            entropy_collapse = float(entropy < 0.25 * self.entropy_ema)

        self.reward_ema = (
            self.reward_ema_beta * self.reward_ema
            + (1.0 - self.reward_ema_beta) * reward
        )
        self.entropy_ema = (
            self.entropy_ema_beta * self.entropy_ema
            + (1.0 - self.entropy_ema_beta) * entropy
        )

        row["diag_reward_ema"] = self.reward_ema
        row["diag_entropy_ema"] = self.entropy_ema
        row["diag_reward_drop"] = reward_drop
        row["diag_entropy_collapse"] = entropy_collapse

        # Non-finite loss accounting.
        nonfinite = 0.0
        loss = row.get("loss")
        if loss is not None:
            try:
                nonfinite = float(not math.isfinite(float(loss)))
            except (TypeError, ValueError):
                nonfinite = 1.0
        row["diag_nonfinite"] = nonfinite

        collapsed = float(
            bool(
                row["diag_grad_spike"]
                or reward_drop
                or entropy_collapse
                or nonfinite
            )
        )
        if collapsed:
            self.collapse_count += 1

        row["diag_is_collapsed"] = collapsed
        row["diag_collapse_count"] = int(self.collapse_count)

        self._append_jsonl(self.path, row)

    def on_train_end(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return

        try:
            with open(self.path, encoding="utf-8") as file:
                rows = [json.loads(line) for line in file if line.strip()]
        except FileNotFoundError:
            return
        except Exception as exc:
            print(f"[jsonl-logger] Cannot create summary: {exc!r}", flush=True)
            return

        steps = [
            row
            for row in rows
            if row.get("event") == "step_log"
        ]
        if not steps:
            print("[jsonl-logger] No step logs found; summary skipped.", flush=True)
            return

        def values(key):
            result = []
            for row in steps:
                value = row.get(key)
                if isinstance(value, (int, float)):
                    value = float(value)
                    if math.isfinite(value):
                        result.append(value)
            return result

        def mean(key):
            data = values(key)
            return sum(data) / len(data) if data else None

        def maximum(key):
            data = values(key)
            return max(data) if data else None

        def total(key):
            return int(sum(values(key)))

        grad_norms = sorted(values("diag_grad_norm_trl"))
        if grad_norms:
            idx = min(len(grad_norms) - 1, int(0.99 * (len(grad_norms) - 1)))
            grad_norm_p99 = grad_norms[idx]
        else:
            grad_norm_p99 = None

        def last(key):
            data = values(key)
            return data[-1] if data else None

        # Rollout-weighted length means (weights = rollouts per log window).
        summary = {
            "event": "run_summary",
            "step": int(state.global_step),
            "time": time.time(),
            "wallclock_seconds": time.time()
            - (
                self.run_start_time
                if self.run_start_time is not None
                else rows[0].get("time", time.time())
            ),
            "logged_steps": len(steps),

            # Compute cost (Reviewer B-2)
            "mean_step_compute_time": mean("diag_time_step_compute"),
            "mean_generate_time": mean("time_generate"),
            "mean_loss_forward_time": mean("diag_time_loss_forward"),
            "mean_backward_est_time": mean("diag_time_backward_est"),
            "peak_cuda_mem_gb": maximum("cmp_cuda_max_mem_gb"),

            # Stability (Reviewer H)
            "grad_norm_max": maximum("diag_grad_norm_trl"),
            "grad_norm_p99": grad_norm_p99,
            "grad_spike_count": total("diag_grad_spike"),
            "collapse_count": total("diag_is_collapsed"),
            "entropy_collapse_count": total("diag_entropy_collapse"),
            "reward_drop_count": total("diag_reward_drop"),
            "nonfinite_count": total("diag_nonfinite"),

            # Controller
            "c_near_min_fraction": mean("cmp_c_near_min"),
            "c_near_max_fraction": mean("cmp_c_near_max"),
            "mean_c_normalized": mean("cmp_c_normalized"),
            "mean_signal_value": mean("stdo_signal"),
            "mean_kl_relative_error": mean("cmp_kl_rel_error"),
            "mean_gate_deriv_proxy": mean("cmp_gate_deriv_mean"),

            # Response geometry (Reviewer B-3)
            "mean_corr_len_adv": mean("cmp_corr_len_adv"),
            "mean_corr_len_delta": mean("cmp_corr_len_delta"),
            "mean_delta_abs_short": mean("cmp_delta_abs_short"),
            "mean_delta_abs_long": mean("cmp_delta_abs_long"),
            "mean_len_correct": mean("cmp_len_correct"),
            "mean_len_incorrect": mean("cmp_len_incorrect"),
            "mean_truncated_length": mean("cmp_truncated_len"),
            "mean_truncated_fraction": mean("cmp_truncated_frac"),
            "total_rollouts_logged": total("cmp_rollout_count"),

            # Final state
            "final_curvature": last("stdo_curvature"),
            "final_reward": last("reward"),
            "final_kl_seq": last("cmp_kl_seq"),
        }

        summary_path = os.path.join(
            os.path.dirname(self.path) or ".", "run_summary.json"
        )

        try:
            with open(summary_path, "w", encoding="utf-8") as file:
                json.dump(summary, file, indent=2, default=str)
            self._append_jsonl(self.path, summary)
            print(f"[jsonl-logger] Summary saved: {summary_path}", flush=True)
        except Exception as exc:
            print(f"[jsonl-logger] Failed to save summary: {exc!r}", flush=True)