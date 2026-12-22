"""Build the Streamlit snapshot from local data. Run from any directory."""

import gzip
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "deploy"
KEY = re.compile(r"[A-Za-z0-9_./@%-]+")
LABEL = re.compile(r"[A-Za-z0-9_ .:-]{1,100}")
ATTEMPT = re.compile(r"attempt-\d+", re.I)
EVAL_CONFIG_KEYS = {
    "seeds", "num_samples", "pass_k", "temperature", "top_p", "max_tokens",
    "max_model_len", "tensor_parallel_size", "gpu_memory_utilization",
    "max_examples", "use_chat_template", "checkpoint_step", "ci_method",
    "bootstrap_samples", "prompt_style", "sampling_top_k",
}
ARG_KEYS = {
    "model_name", "dataset_type", "dataset_split", "max_samples",
    "difficulty_level", "max_completion_length", "num_generations",
    "per_device_train_batch_size", "gradient_accumulation_steps",
    "learning_rate", "save_steps", "logging_steps", "seed",
    "generation_batch_size", "num_iterations", "reuse_correction",
    "controller_kl_mode", "controller_cadence", "max_steps", "legacy_compat",
    "model_dtype", "temperature", "top_p", "top_k", "lr_scheduler",
    "warmup_ratio", "weight_decay", "prompt_style", "controller_mode",
    "data_seed", "use_vllm",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False,
                               separators=(",", ":")) + "\n", encoding="utf-8")


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def safe_config(value):
    """Keep scalar settings, excluding paths, credentials and free-form text."""
    if isinstance(value, dict):
        return {
            k: safe_config(v) for k, v in value.items()
            if re.fullmatch(r"[A-Za-z0-9_]+", k)
            and not re.search(r"token|secret|password|credential|api_key|"
                              r"(^|_)path($|_)|(^|_)dir($|_)", k, re.I)
        }
    if isinstance(value, list):
        return [safe_config(v) for v in value
                if number(v) or type(v) is bool]
    if value is None or type(value) is bool or number(value):
        return value
    if isinstance(value, str) and LABEL.fullmatch(value):
        return value
    return None


def numeric_tree(value):
    if number(value):
        return value
    if isinstance(value, dict):
        return {k: numeric_tree(v) for k, v in value.items()
                if isinstance(k, str) and KEY.fullmatch(k)
                and (number(v) or isinstance(v, dict))}
    return None


def training(source, destination):
    steps = {}

    def add(record):
        if not isinstance(record, dict):
            return
        step = record.get("step", record.get("global_step"))
        if not number(step) or step < 0 or int(step) != step:
            return
        metrics = steps.setdefault(int(step), {"step": int(step)})
        for key, value in record.items():
            if (isinstance(key, str) and KEY.fullmatch(key) and
                key not in {"step", "global_step", "time", "timestamp"} and
                not re.search(r"(^|_)(id|path|secret|password|api_key)($|_)",
                              key, re.I) and number(value)):
                metrics[key] = value

    history = source / "log_history.json"
    if history.is_file():
        records = read(history)
        if isinstance(records, dict):
            records = records.get("log_history", [])
        for record in records:
            add(record)
    for name in ("train_log.jsonl", "train_log.jsonl.txt"):
        log = source / name
        if log.is_file():
            with log.open(encoding="utf-8-sig") as handle:
                for line in handle:
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(record, dict) and record.get("event") in (None, "step_log"):
                        add(record)
            break
    if steps:
        destination.mkdir(parents=True, exist_ok=True)
        with (destination / "log_history.json.gz").open("wb") as raw:
            with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as compressed:
                compressed.write(json.dumps(
                    [steps[s] for s in sorted(steps)], separators=(",", ":"),
                    allow_nan=False).encode("utf-8"))
    metas = sorted(source.glob("run_meta_*.json"))
    if metas:
        meta = read(metas[0])
        settings = {
            "args": safe_config({k: v for k, v in (meta.get("args") or {}).items()
                                 if k in ARG_KEYS}),
            "stdo_config": safe_config(meta.get("stdo_config") or {}),
        }
        write(destination / "run_meta_public.json", settings)


def evaluation(source, destination):
    value = read(source)
    config = value.get("evaluation_config") or {}
    public = {k: safe_config(v) for k, v in config.items() if k in EVAL_CONFIG_KEYS}
    for path in (config.get("checkpoint_dir"), config.get("model_path"),
                 (config.get("checkpoint_metadata") or {}).get("run_dir"),
                 (config.get("checkpoint_metadata") or {}).get("checkpoint_dir")):
        if isinstance(path, str):
            match = next((p for p in reversed(re.split(r"[\\/]+", path))
                          if ATTEMPT.fullmatch(p)), None)
            if match:
                public["checkpoint_dir"] = match
                break
    datasets = []
    for data in value.get("datasets", []):
        alias = data.get("dataset_alias")
        if not isinstance(alias, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", alias):
            continue
        item = {"dataset_alias": alias}
        for key in ("num_examples", "n_seeds"):
            if number(data.get(key)):
                item[key] = data[key]
        item["aggregate"] = numeric_tree(data.get("aggregate")) or {}
        item["per_seed"] = [
            numeric_tree(record) for record in data.get("per_seed", [])
            if isinstance(record, dict)
        ]
        datasets.append(item)
    write(destination, {"evaluation_config": public, "datasets": datasets})


def main():
    protocol = read(ROOT / "execution_protocols_compact.json")
    # Protocol settings contain the public experiment labels and model IDs.
    # Reject unexpected path or contact strings before publishing.
    serialized = json.dumps(protocol, ensure_ascii=False)
    if re.search(r"@|[A-Za-z]:\\\\|/(?:home|scratch|data|work)/", serialized, re.I):
        raise ValueError("Protocol contains a path or contact identifier; review it first.")
    write(OUT / "execution_protocols_compact.json", protocol)
    rows = [dict(zip(protocol["columns"], row)) for row in protocol["rows"]]
    names = {str(row.get("family") or row["familly"]).replace("SEED", str(seed))
             for row in rows for seed in row["train_seeds"]}
    counts = {"training": 0, "evaluation": 0}
    for name in sorted(names):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
            raise ValueError("Unexpected run name")
        source = ROOT / "data" / "training" / name
        if source.is_dir():
            training(source, OUT / "data" / "training" / name)
            counts["training"] += 1
        source = ROOT / "data" / "evaluation" / name / "evaluation_all.json"
        if source.is_file():
            evaluation(source, OUT / "data" / "evaluation" / name / source.name)
            counts["evaluation"] += 1
    print("Published snapshot:", counts)


if __name__ == "__main__":
    main()
