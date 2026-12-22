# GRAPO

[![Open Live Experiment Dashboard](https://img.shields.io/badge/Live%20Dashboard-Open%20Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://grapo-experiment-dashboard.streamlit.app/)

**[Explore the live experiment dashboard →](https://grapo-experiment-dashboard.streamlit.app/)**

Compare training curves, evaluation metrics, and configurations across experiment groups and seeds.

**Geometry-Regulated Adaptive Policy Optimization for Stable Language Model Alignment**

Research code for reinforcement learning with verifiable rewards (RLVR). The project implements reference-anchored policy objectives, optional curvature feedback, distributed training through Hugging Face TRL, and evaluation for mathematical reasoning and Python code generation.

## View the experiment dashboard locally

The dashboard works with the bundled data, including training curves, evaluation
metrics, and configuration summaries. You need Python 3.11 or 3.12 and internet
access to install the dependencies. No GPU, model checkpoints, or cloud account
are required.

Download and extract the repository ZIP from the review page. Open a terminal
in the extracted repository root, then follow the commands for your system.

**Windows PowerShell**

```powershell
cd experiment-dashboard\deploy
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
```

**macOS or Linux**

```bash
cd experiment-dashboard/deploy
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
```

If the browser does not open automatically, enter `localhost:8501` in its
address bar. Use HTTP if your browser asks for a protocol.
Use **Groups** and the seed selectors to choose runs, then switch between
**Training**, **Evaluation**, and **Configuration**. Press `Ctrl+C` in the
terminal to stop the server. If port 8501 is busy, choose another port in the
command and use that port in the browser address.

## Method

GRAPO uses group-relative advantages from sampled completions. For a valid token, let `x = log πθ(token|prefix) − log πref(token|prefix)`, let `A` be the detached completion advantage, and let `c > 0` be curvature. The reference is frozen in the paper protocol.

| Variant | Objective to maximize | Response |
| --- | --- | --- |
| SAT | `A tanh(c x̄) / c` | Attenuates the completion update using the signed mean token log-ratio `x̄`. |
| BRC | `A x − (abs(A) + ε) log cosh(c x) / c` | Applies a bounded restoring correction to each token. |
| EQ | `A x − c (abs(A) + ε) log cosh(x)` | Applies a token correction whose limiting magnitude scales with curvature. |

SAT can cancel opposite token deviations before gating. BRC and EQ apply their nonlinearities before averaging. Curvature can be fixed or adjusted by a detached controller using a completion-level drift proxy. The proxy is not exact policy KL. The paper uses `ε = 0.01` for the additive variants.

Reward retention during training and held-out accuracy are distinct measures. For example, on Qwen2.5-Math-1.5B, sampled MATH-500 pass@1 was 64.3% for SAT, 60.2% for KL-penalized GRPO and 61.6% for DAPO. Greedy accuracy favored penalized GRPO over SAT (64.6% vs. 63.8%). Results depend on the objective, learning rate, model and decoding budget.

## Repository layout

| Path | Purpose |
| --- | --- |
| `stdo/` | Core configuration, curvature controller, surrogate functions and reward verification. STDO is the internal package name used by the code. |
| `stdo_trl/` | TRL trainer integration, loss reduction, callbacks, dataset adapters and training entry point. |
| `ablation_configs/final/` | JSON configurations for GRAPO variants, baselines and ablations. |
| `ablation_configs/reviewer_mechanism/` | Additional mechanism controls. |
| `configs/` | Accelerate FSDP configurations for two and four GPUs. |
| `evaluation/` | Reasoning and code evaluation, checkpoint export helpers and statistics. |
| `scripts/` | Slurm training and evaluation launchers, configuration and execution-plan generators, and their dependencies. |
| `grapo_suite.py` | Slurm experiment planning and submission utility. |

Historical scripts and additional configurations are stored locally in `archive/` with their original relative paths. This directory is excluded from Git. It may contain credentials and private run artifacts. Review it carefully before sharing any files from it.

## Environment

Training was designed for Linux with CUDA GPUs. The Slurm launchers additionally require Slurm, shared storage and site-specific environment setup. The standard paper runs used two NVIDIA H100 GPUs. Use a Python environment with compatible versions of PyTorch, Transformers, TRL, Accelerate, Datasets and the mathematical verification dependencies. vLLM is needed for the colocated rollout path and GPU evaluation. Analysis scripts may also require NumPy, pandas, matplotlib and SciPy.

An example starting environment is shown below. Install a PyTorch build appropriate for your CUDA platform first. Select mutually compatible TRL, Transformers, Accelerate and vLLM versions for your environment. The repository does not include a validated dependency lockfile, and these APIs can vary by version.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch transformers trl accelerate datasets math-verify numpy pandas matplotlib scipy tqdm safetensors
# For the vLLM rollout and evaluation paths
python -m pip install vllm
```

Run commands from the repository root. Downloading models and datasets requires network access. Some model repositories require accepting their terms and authenticating with Hugging Face. Keep credentials in the environment or the provider's credential store, and never commit them.

## Quick start

Inspect the training options.

```bash
python -m stdo_trl.scripts.train_stdo --help
```

The following is a small single-GPU SAT smoke run. It is an example, not the full paper experiment. It downloads the model and dataset and writes checkpoints and logs to the specified output directory. The effective batch size must be divisible by `--num_generations`.

```bash
python -m stdo_trl.scripts.train_stdo \
  --model_name Qwen/Qwen2.5-Math-1.5B \
  --config ablation_configs/final/grapo_sat.json \
  --dataset_type math --dataset_split train --difficulty_level 5 \
  --max_samples 16 --num_generations 8 \
  --per_device_train_batch_size 8 --gradient_accumulation_steps 1 \
  --num_iterations 1 --max_steps 10 --save_steps 10 --seed 42 \
  --output_dir stdo_trl_runs/smoke_sat
```

Use a fresh output directory for each experiment. The default strict protocol uses one optimizer iteration per rollout batch. `--num_iterations > 1` requires the `old_anchor` reuse correction and is an extension of the paper protocol.

## Distributed training and paper settings

The paper's main math comparison uses Qwen2.5-Math-1.5B, 2,000 Level-5 MATH training problems, eight completions per prompt, a 2,048-token completion cap, learning rate `1e-5`, cosine decay and 1,000 optimizer steps. Training seeds are 42–46. Standard SAT curvature bounds are `[1.5, 12]`; BRC and EQ use `[1.15, 4]`. The controller target is `0.02` and the advantage signal scale is `0.3`.

`scripts/run_main.sh` launches through Accelerate and Slurm. Its defaults reference a particular cluster and load site modules. Review the script and configure `PROJECT_DIR`, `WS_DIR`, `VENV_DIR`, CUDA/module settings and GPU resources for your installation before submission. The launcher defaults to `LEGACY_COMPAT=1`; set `LEGACY_COMPAT=0` when requesting the non-legacy path and record the setting. The example below illustrates submission after site configuration.

```bash
mkdir -p logs
CONFIG_NAME=grapo_sat SEED=42 DATA_SEED=42 NGPU=2 LEGACY_COMPAT=0 \
  PROJECT_DIR="$PWD" WS_DIR="$PWD" VENV_DIR="$PWD/.venv" \
  sbatch --export=ALL scripts/run_main.sh
```

The default launcher enables colocated vLLM. Set `USE_VLLM=0` to use the non-vLLM path. Review launch logs and effective configuration when reproducing a result. For baseline and fixed-curvature runs, choose the corresponding JSON in `ablation_configs/final/`. Cluster settings and software versions can affect results.

For four-GPU large-model jobs, use `scripts/run_main_8b.sh` with the appropriate model and configuration. This launcher can delete intermediate checkpoints after a successful run. Set `KEEP_CHECKPOINTS=1` to retain them.

## Planning experiments

The configuration generator and launch planners are available on Linux. Inspect the options before submitting jobs to a cluster.

```bash
python scripts/gen_configs.py --help
python scripts/gen_configs.py --launch P1
python scripts/make_eval_plan_all.py --help
python grapo_suite.py prepare --name my_suite --venv /path/to/venv
python grapo_suite.py submit --plan analysis_out/my_suite/PLAN.json --phase smoke --dry
```

`prepare` writes a local plan and source snapshot. `--dry` previews submission. Review site-specific Slurm options and generated settings before running a submission without `--dry`. Evaluation launchers include `scripts/run_eval.sh` and `scripts/run_eval_code.sh`.

The paper-related launchers cover complementary experiments. `grapo_suite.py` and `grapo_submit.py` contain multi-run training matrices, including stress, transfer and fixed-curvature comparisons. `grapo_review_delta.py` supplies additional runs and `build_r6_plan.py` builds the quadratic-control plan from an existing locked suite. The `prepare_grapo_new_only.py` and `prepare_grapo_new_loss.py` plans are retained for the historical transfer and MBPP submission workflows. The former expects an older `stdo_trl/losses/stdo_core.py` hash and will refuse to prepare against the current source. Use its original snapshot for that historical plan. Some historical plans include additional arms and require their original environment or prior plan. Review their settings before submitting. `scripts/submit_revision.sh`, `scripts/submit_mechanism_v1.sh` and the geometry launcher cover further ablations.

## Evaluation

```bash
python evaluation/evaluate_reasoning.py --help
python evaluation/evaluate_code.py --help
```

For example, after training, point the reasoning evaluator at a run directory. Replace the paths with your own run and fresh output locations.

```bash
python evaluation/evaluate_reasoning.py \
  --run_dir stdo_trl_runs/smoke_sat \
  --base_model Qwen/Qwen2.5-Math-1.5B \
  --export_dir exported_models/smoke_sat \
  --datasets math500 --seeds 11 29 37 --num_samples 16 --pass_k 1 5 10 16 \
  --temperature 0.7 --output_dir eval_results/smoke_sat
```

Reasoning evaluation supports MATH-500 and several other math benchmarks. Code evaluation supports MBPP and executes generated programs. Run code evaluation in an isolated environment with appropriate resource and network restrictions. Time and memory limits alone do not provide a security sandbox.

Training outputs typically include `train_log.jsonl`, run metadata, `run_summary.json` and a `final/` checkpoint directory. Aggregation utilities expect the corresponding run directories and evaluation summaries. The paper reports final-100-step reward means separately from the trailing-50-step failure criteria. Criterion A is a final mean below 0.12. Criterion B is a final mean below half the run's peak trailing mean. Missing histories should not be counted as successes.

Training checkpoints, raw rollouts and cluster logs are intentionally excluded from source control. The paper's aggregate evaluation means do not establish paired training-seed differences. Retain the run metadata and software versions when conducting new experiments.

No license file is currently included. Confirm the intended license before redistributing the code.
