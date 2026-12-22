import json
import gzip
import math
import re
from collections import Counter
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


import os

BASE_DIR = Path(__file__).resolve().parent

TRAIN_ROOT = Path(
    os.environ.get("TRAIN_ROOT") or BASE_DIR / "data" / "training"
)
EVAL_ROOT = Path(
    os.environ.get("EVAL_ROOT") or BASE_DIR / "data" / "evaluation"
)
PROTOCOL = BASE_DIR / "execution_protocols_compact.json"


HISTORY = "log_history.json"
COMPRESSED_HISTORY = "log_history.json.gz"
JSONL_NAMES = ("train_log.jsonl", "train_log.jsonl.txt")
TRAIN_FILES = (HISTORY, COMPRESSED_HISTORY, *JSONL_NAMES)
ATTEMPT = re.compile(r"attempt-\d+", re.IGNORECASE)
NON_METRICS = {"step", "global_step", "time", "timestamp"}


def signature(path):
    """Invalidate the cache when a file changes."""
    stat = path.stat()
    return str(path), stat.st_mtime_ns, stat.st_size


@st.cache_data(max_entries=64, show_spinner=False)
def read_json(path, mtime_ns, size):
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8-sig") as source:
            return json.load(source)
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_json(path):
    return read_json(*signature(path))


def is_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def has_training(directory):
    return any((directory / name).is_file() for name in TRAIN_FILES)


def evaluation_attempt(evaluation):
    if not isinstance(evaluation, dict):
        return None
    config = evaluation.get("evaluation_config") or {}
    if not isinstance(config, dict):
        return None
    meta = config.get("checkpoint_metadata") or {}
    if not isinstance(meta, dict):
        meta = {}
    for value in (
        meta.get("run_dir"),
        meta.get("checkpoint_dir"),
        config.get("model_path"),
    ):
        if isinstance(value, str):
            for part in reversed(re.split(r"[\\/]+", value)):
                if ATTEMPT.fullmatch(part):
                    return part
    return None


@st.cache_data(max_entries=48, show_spinner=False)
def load_training(files):
    # Merge by (step, metric). JSONL wins only when it has a finite value.
    by_step = {}
    warnings = []

    def add(record):
        if not isinstance(record, dict):
            return
        for key in ("step", "global_step"):
            step = record.get(key)
            if is_number(step) and step >= 0 and int(step) == step:
                break
        else:
            return
        values = by_step.setdefault(int(step), {})
        for key, value in record.items():
            if key not in NON_METRICS and is_number(value):
                values[key] = value

    for path, mtime_ns, size in files:
        file = Path(path)
        try:
            if file.name in (HISTORY, COMPRESSED_HISTORY):
                data = read_json(path, mtime_ns, size)
                if isinstance(data, dict):
                    data = data.get("log_history")
                if not isinstance(data, list):
                    warnings.append(f"{file.name}: expected a list of log entries.")
                    continue
                for record in data:
                    add(record)
            else:
                skipped = 0
                with file.open(encoding="utf-8-sig") as source:
                    for line in source:
                        if not line.strip():
                            continue
                        try:
                            record = json.loads(line)
                        except json.JSONDecodeError:
                            skipped += 1
                            continue
                        if isinstance(record, dict) and record.get("event") in (
                            None, "step_log"
                        ):
                            add(record)
                if skipped:
                    warnings.append(
                        f"{file.name}: skipped {skipped} malformed JSON line(s)."
                    )
        except (OSError, ValueError) as exc:
            warnings.append(f"{file.name}: {exc}")

    frame = pd.DataFrame.from_dict(by_step, orient="index").sort_index()
    frame.index.name = "Step"
    return frame, warnings


def training_files(directory):
    if not directory:
        return ()
    paths = [directory / name for name in (HISTORY, COMPRESSED_HISTORY)
             if (directory / name).is_file()][:1]
    jsonl = next(
        (directory / name for name in JSONL_NAMES if (directory / name).is_file()),
        None,
    )
    if jsonl:
        paths.append(jsonl)
    return tuple(signature(path) for path in paths if path.is_file())


def pointer_part(value):
    return str(value).replace("~", "~0").replace("/", "~1")


def evaluation_rows(evaluation):
    """Yield (dataset, metric, eval_seed, value, sd, n_eval_seeds)."""
    if not isinstance(evaluation, dict):
        return

    datasets = evaluation.get("datasets")
    if not isinstance(datasets, list):
        return

    def metric_name(path):
        if len(path) == 2 and path[0] in ("pass_at_k", "majority_at_k"):
            prefix = "pass" if path[0] == "pass_at_k" else "majority"
            return f"{prefix}@{path[1]}"
        return "/".join(path)

    def metrics_in(node, path=()):
        if path and is_number(node):
            yield metric_name(path), (node, None, None)
            return

        if not isinstance(node, dict):
            return

        if path and "mean" in node:
            mean = node.get("mean")
            sd = node.get("std")
            n = node.get("n_seeds")
            n = int(n) if is_number(n) and n >= 1 and int(n) == n else None
            if is_number(mean):
                sd = sd if is_number(sd) and sd >= 0 and n != 1 else None
                yield metric_name(path), (mean, sd, n)
            return

        for key, value in node.items():
            if key not in {"seed", "n_seeds", "std", "ci95_bootstrap", "ci_unit"}:
                yield from metrics_in(value, (*path, key))

    for dataset in datasets:
        if not isinstance(dataset, dict):
            continue

        name = next(
            (
                value.strip()
                for key in ("dataset_alias", "dataset_hf_id")
                if isinstance(value := dataset.get(key), str) and value.strip()
            ),
            None,
        )
        if name is None:
            continue

        aggregates = dict(metrics_in(dataset.get("aggregate")))
        by_metric = {}

        per_seed = dataset.get("per_seed")
        if isinstance(per_seed, list):
            for record in per_seed:
                if not isinstance(record, dict):
                    continue
                seed = record.get("seed")
                if not is_number(seed) or int(seed) != seed:
                    continue
                seed = int(seed)

                for metric, (value, _, _) in metrics_in(record):
                    by_metric.setdefault(metric, {})[seed] = value

        for metric, seed_values in by_metric.items():
            for seed, value in seed_values.items():
                yield name, metric, seed, value, None, 1

            if metric not in aggregates:
                values = list(seed_values.values())
                n = len(values)
                mean = math.fsum(values) / n
                sd = (
                    math.sqrt(math.fsum((v - mean) ** 2 for v in values) / n)
                    if n > 1 else None
                )
                aggregates[metric] = (mean, sd, n)

        # Dataset-level numbers such as num_examples are also selectable.
        for key, value in dataset.items():
            if key not in {"seed", "n_seeds"} and is_number(value):
                aggregates.setdefault(key, (value, None, None))

        for metric, (value, sd, n) in aggregates.items():
            yield name, metric, None, value, sd, n

def download_csv(label, frame, filename):
    st.download_button(
        label, frame.to_csv(index=False).encode("utf-8-sig"), filename, "text/csv"
    )


st.set_page_config(page_title="Experiment Dashboard", layout="wide")
st.title("Experiment Dashboard")
st.caption("Compare training runs and benchmark results across groups and seeds.")

try:
    protocol = load_json(PROTOCOL)
    columns = protocol["columns"]
    groups = {}
    for row in protocol["rows"]:
        record = dict(zip(columns, row))
        # Also accept the alternate spelling if it appears in a future file.
        record["family"] = record.get("family") or record["familly"]
        groups[record["group"]] = record
    if not groups:
        raise ValueError("The protocol has no groups.")
except (OSError, ValueError, KeyError, TypeError) as exc:
    st.error(f"Could not read {PROTOCOL.name}: {exc}")
    st.stop()

for root in (TRAIN_ROOT, EVAL_ROOT):
    if not root.is_dir():
        st.warning(f"Directory not found: {root}")

if st.sidebar.button("Refresh files"):
    st.cache_data.clear()
    st.rerun()

group_ids = list(groups)
selected_groups = st.sidebar.multiselect(
    "Groups",
    group_ids,
    default=group_ids[:1],
    format_func=lambda gid: f"{gid} · {groups[gid]['family']}",
)

runs = {}
for gid in selected_groups:
    group = groups[gid]
    seeds = group["train_seeds"]
    chosen = st.sidebar.multiselect(
        f"{gid} seeds", seeds, default=seeds, key=f"seeds:{gid}"
    )
    for seed in chosen:
        name = group["family"].replace("SEED", str(seed))
        runs[f"{gid} · seed {seed}"] = (gid, seed, name)

if not runs:
    st.info("Select at least one group and one seed.")
    st.stop()

view = st.radio(
    "View", ["Training", "Evaluation", "Configuration"], horizontal=True
)

sources = {}
source_warnings = []

with st.expander("Data sources and training attempts", expanded=False):
    inventory = []
    for run, (gid, seed, name) in runs.items():
        run_dir = TRAIN_ROOT / name
        eval_file = EVAL_ROOT / name / "evaluation_all.json"
        evaluation = None
        if eval_file.is_file():
            try:
                evaluation = load_json(eval_file)
            except (OSError, ValueError) as exc:
                source_warnings.append(f"{run}: could not read evaluation: {exc}")

        expected = evaluation_attempt(evaluation)
        candidates = {}
        if has_training(run_dir):
            candidates["Run folder"] = run_dir
        if run_dir.is_dir():
            for child in sorted(run_dir.iterdir()):
                if (
                    child.is_dir()
                    and ATTEMPT.fullmatch(child.name)
                    and has_training(child)
                ):
                    candidates[child.name] = child

        if expected in candidates:
            default = expected
        elif "Run folder" in candidates:
            default = "Run folder"
        elif len(candidates) == 1:
            default = next(iter(candidates))
        else:
            default = None

        choice = default
        if len(candidates) > 1:
            options = [None, *candidates]
            choice = st.selectbox(
                f"Training source: {run}",
                options,
                index=options.index(default),
                format_func=lambda item: item or "Select a training source",
                key=f"source:{run}",
            )
        directory = candidates.get(choice)
        # if expected and choice and choice != expected:
        #     source_warnings.append(
        #         f"{run}: evaluation references {expected}; the selected "
        #         f"training source is {choice}. Check that they match."
        #     )

        sources[run] = (directory, evaluation)
        inventory.append({
            "Run": run,
            "Folder name": name,
            "Training source": str(directory) if directory else "Missing or unselected",
            "Evaluation file": str(eval_file) if eval_file.is_file() else "Missing",
            "Evaluation attempt": expected or "Not recorded",
        })

    st.dataframe(pd.DataFrame(inventory), hide_index=True, width="stretch")

if source_warnings:
    with st.expander("Source warnings", expanded=True):
        for message in source_warnings:
            st.warning(message)


if view == "Training":
    frames = {}
    for run, (directory, _) in sources.items():
        try:
            frame, warnings = load_training(training_files(directory))
            for message in warnings:
                st.warning(f"{run}: {message}")
            if not frame.empty:
                frames[run] = frame
        except OSError as exc:
            st.warning(f"{run}: {exc}")

    metrics = sorted({metric for frame in frames.values() for metric in frame.columns})
    if not metrics:
        st.info("No numeric training metrics found. Check Data sources above.")
        st.stop()

    missing = [run for run in runs if run not in frames]
    if missing:
        st.warning("No usable training log for: " + ", ".join(missing))

    left, right = st.columns(2)
    with left:
        selected_metrics = st.multiselect(
            "Training metrics", metrics,
            default=[m for m in ("reward", "loss") if m in metrics] or metrics[:1],
        )
    with right:
        mode = st.radio("Compare by", ["Individual runs", "Group mean"], horizontal=True)

    window = st.slider("Smoothing window (logged points)", 1, 200, 1)
    if mode == "Group mean":
        st.caption(
            "Equal weight per selected seed. Only recorded values at the exact "
            "same step are averaged; hover to see the contributing seed count."
        )

    for metric in selected_metrics:
        pieces = []
        for run, frame in frames.items():
            if metric not in frame:
                continue
            series = frame[metric].dropna()
            if series.empty:
                continue
            if window > 1:
                series = series.rolling(window, min_periods=1).mean()
            gid, seed, _ = runs[run]
            pieces.append(pd.DataFrame({
                "Step": series.index,
                "Value": series.to_numpy(),
                "Run": run,
                "Group": gid,
                "Seed": seed,
            }))
        if not pieces:
            continue

        points = pd.concat(pieces, ignore_index=True)
        available = set(points["Run"])
        if available != set(runs):
            st.caption(
                f"{metric} unavailable for: "
                + ", ".join(run for run in runs if run not in available)
            )

        if mode == "Group mean":
            plotted = (
                points.groupby(["Group", "Step"], as_index=False)
                .agg(Value=("Value", "mean"), Seeds=("Value", "count"))
            )
            color, hover = "Group", ["Seeds"]
        else:
            plotted = points
            color, hover = "Run", ["Group", "Seed"]

        fig = px.line(
            plotted, x="Step", y="Value", color=color, hover_data=hover,
            markers=True, title=metric, labels={"Value": metric},
        )
        fig.update_traces(marker_size=3)
        st.plotly_chart(fig, width="stretch", key=f"training:{metric}")
        download_csv(
            f"Download plotted data · {metric}",
            plotted,
            f"training_{re.sub(r'[^a-zA-Z0-9_-]', '_', metric)}.csv",
        )


elif view == "Evaluation":
    rows = []
    for run, (_, evaluation) in sources.items():
        gid, train_seed, _ = runs[run]
        for dataset, metric, eval_seed, value, sd, n in evaluation_rows(evaluation):
            rows.append((run, gid, train_seed, dataset, metric, eval_seed, value, sd, n))

    if not rows:
        st.info("No numeric evaluation fields found. Check the source files.")
        st.stop()

    results = pd.DataFrame(rows, columns=[
        "Run", "Group", "Training seed", "Dataset", "Metric",
        "Evaluation seed", "Value", "Evaluation SD", "Evaluation seed count",
    ])
    for column in ("Evaluation seed", "Evaluation seed count"):
        results[column] = results[column].astype("Int64")

    mode = st.radio(
        "Evaluation view",
        ["Evaluation mean ± SD", "Single evaluation seed"],
        horizontal=True,
    )

    if mode == "Single evaluation seed":
        available_seeds = sorted(
            int(seed) for seed in results["Evaluation seed"].dropna().unique()
        )
        if not available_seeds:
            st.info("No per-seed evaluation results are available for the selected runs.")
            st.stop()

        eval_seed = st.selectbox("Evaluation seed", available_seeds, key="eval-seed")
        filtered = results[
            results["Evaluation seed"].eq(eval_seed).fillna(False)
        ]
        scope = f"Evaluation seed {eval_seed}"
        st.caption(
            "Showing only values recorded for this evaluation seed. "
            "Missing results are not replaced by averages."
        )
    else:
        filtered = results[results["Evaluation seed"].isna()]
        scope = "Evaluation mean ± SD"
        st.caption(
            "Each bar is one training run. Error bars show ±1 SD across "
            "evaluation seeds, not a confidence interval. The file's mean "
            "and SD are used when available; metrics found only in per_seed "
            "use the mean and population SD of the recorded values."
        )

    if filtered.empty:
        st.info("No evaluation values are available for this view.")
        st.stop()

    metrics = sorted(filtered["Metric"].unique())
    preferred = next(
        (m for m in ("greedy_acc", "accuracy", "acc", "pass@1") if m in metrics),
        metrics[0],
    )
    metric = st.selectbox(
        "Evaluation metric", metrics, index=metrics.index(preferred)
    )
    filtered = filtered[filtered["Metric"] == metric]

    datasets = sorted(filtered["Dataset"].unique())
    chosen = st.multiselect(
        "Datasets", datasets, default=datasets[:6], key=f"eval-datasets:{metric}"
    )
    plotted = filtered[filtered["Dataset"].isin(chosen)].copy()
    if plotted.empty:
        st.info("Select at least one dataset.")
        st.stop()

    has_eval_sd = plotted["Evaluation SD"].notna().any()
    hover = {"Group": True, "Training seed": True, "Value": ":.6g"}

    if mode == "Evaluation mean ± SD":
        # Friendly hover labels; keep actual missing values in the CSV.
        plotted["SD across evaluation seeds"] = plotted["Evaluation SD"].map(
            lambda v: "Not available" if pd.isna(v) else f"{v:.6g}"
        )
        plotted["Evaluation seeds used"] = plotted["Evaluation seed count"].map(
            lambda v: "Not recorded" if pd.isna(v) else str(int(v))
        )
        hover.update({
            "SD across evaluation seeds": True,
            "Evaluation seeds used": True,
            "Evaluation SD": False,
        })
    else:
        hover["Evaluation seed"] = True

    fig = px.bar(
        plotted,
        x="Dataset",
        y="Value",
        color="Run",
        barmode="group",
        error_y="Evaluation SD" if has_eval_sd else None,
        hover_data=hover,
        title=f"{metric} · {scope}",
        labels={"Value": metric},
    )
    fig.update_traces(error_y=dict(thickness=1.5, width=5))
    st.plotly_chart(fig, width="stretch", key="evaluation-runs")

    missing = [
        f"{dataset}: {run}"
        for dataset in chosen
        for run in runs
        if not ((plotted["Dataset"] == dataset) & (plotted["Run"] == run)).any()
    ]
    if missing:
        with st.expander(f"Missing results ({len(missing)})"):
            st.write("\n".join(f"- {item}" for item in missing))

    st.subheader("Group summary")
    summary = (
        plotted.groupby(["Dataset", "Group"], as_index=False)
        .agg(
            Mean=("Value", "mean"),
            SD=("Value", "std"),
            Training_seeds=("Training seed", "nunique"),
        )
        .rename(columns={"Training_seeds": "Training seeds"})
    )

    if st.checkbox("Show group mean ± SD chart", key="evaluation-group-chart"):
        group_fig = px.bar(
            summary,
            x="Dataset",
            y="Mean",
            color="Group",
            barmode="group",
            error_y="SD" if summary["SD"].notna().any() else None,
            hover_data=["Training seeds"],
            title=f"{metric} · Group comparison",
            labels={"Mean": metric},
        )
        group_fig.update_traces(error_y=dict(thickness=1.5, width=5))
        st.plotly_chart(group_fig, width="stretch", key="evaluation-groups")

    st.dataframe(summary, hide_index=True, width="stretch")
    st.caption(
        "Group SD is the sample standard deviation across training runs with "
        "available values in the current view. It is undefined with just one "
        "training seed. Missing values are not counted as zero."
    )
    download_csv(
        "Download evaluation values",
        plotted[results.columns],
        "evaluation_values.csv",
    )

else:
    run = st.selectbox("Run", list(runs))
    gid, seed, name = runs[run]
    group = groups[gid]
    directory, evaluation = sources[run]

    st.code(name, language=None)
    st.subheader("Group protocol")
    st.json(group, expanded=True)

    st.subheader("Run metadata")
    base = TRAIN_ROOT / name
    search_dirs = {base}
    if directory is not None:
        search_dirs.add(directory)
    meta_files = sorted({
        path for folder in search_dirs for path in folder.glob("run_meta_*.json")
    })
    if meta_files:
        meta_file = st.selectbox("Metadata file", meta_files, format_func=str)
        try:
            st.json(load_json(meta_file), expanded=False)
        except (OSError, ValueError) as exc:
            st.warning(f"Could not read metadata: {exc}")
    else:
        st.info("No run_meta_*.json found in the run folder or selected attempt.")

    if isinstance(evaluation, dict) and "evaluation_config" in evaluation:
        with st.expander("Evaluation configuration"):
            st.json(evaluation["evaluation_config"], expanded=False)
