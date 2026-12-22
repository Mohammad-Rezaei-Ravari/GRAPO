#!/usr/bin/env python3
"""Build a fresh paired R6 plan from the locked grapo_run01 HOLD plan.

Python >= 3.9. No torch import on the login node, no sbatch, no scancel.
The first loss call on each training process checks the actual dispatch
and verifies the original and quadratic gradients before an optimizer update.
"""

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import shutil


SCHEMA = "grapo-hold-v1"
OLD_NAME = "grapo_run01"
CORE = Path("stdo_trl/losses/stdo_core.py")
PROFILES = ("logcosh", "quadratic")

COHORTS = {
    "primary": ("R6_PRIMARY", (42, 43, 44), "1e-5"),
    "stress": ("R6_STRESS", (60, 61, 62), "3e-5"),
}

# Inserted into the NEW snapshot only. Its original _make_surrogate
# and reward_vector.tensor_surrogate are retained for the control and
# for the numerical checks on the exact path used by the training job.
R6_CORE = r'''
_R6_CHECKED = set()


def _r6_require(ok, message):
    if not ok:
        raise RuntimeError("[R6] " + message)


def _r6_quadratic(x, advantages, curvature, epsilon):
    a = advantages.detach().to(x).reshape_as(x)
    c = curvature.detach().to(x)
    return a * x - 0.5 * (a.abs() + epsilon) * c * x.square()


def _r6_check_once(original, path, profile, x, curvature, config, epsilon):
    key = (path, profile, epsilon, x.device, curvature.ndim)
    if key in _R6_CHECKED:
        return

    # Run through the original function selected by the actual trainer.
    # Check both advantage signs, both drift signs, near zero, and the tail.
    with torch.enable_grad():
        z = torch.tensor(
            [[-8.0, -2.0, -0.01, 0.0, 0.01, 2.0, 8.0],
             [-8.0, -2.0, -0.01, 0.0, 0.01, 2.0, 8.0]],
            dtype=torch.float32, device=x.device, requires_grad=True,
        )
        a = torch.tensor(
            [[0.7], [-1.3]], dtype=z.dtype, device=z.device,
        ).expand_as(z).contiguous()
        c = torch.tensor(1.9, dtype=z.dtype, device=z.device)
        if curvature.ndim:
            c = c.expand_as(z).contiguous()

        raw = original(z, a, c, config)
        baseline = _r6_value(raw)
        _r6_require(baseline.shape == z.shape, f"{path}: unexpected probe shape")

        g0 = torch.autograd.grad(baseline.sum(), z)[0]
        gq = torch.autograd.grad(_r6_quadratic(z, a, c, epsilon).sum(), z)[0]
        scale = a.abs() + epsilon
        expect0 = a - scale * torch.tanh(c * z)
        expectq = a - scale * c * z

        if not torch.allclose(g0, expect0, rtol=3e-4, atol=3e-5):
            error = float((g0 - expect0).abs().max().item())
            raise RuntimeError(
                f"[R6] {path}: reference is not the expected BRC gradient "
                f"(max error={error:.6g}). Do not submit remaining jobs."
            )
        _r6_require(
            torch.allclose(gq, expectq, rtol=3e-4, atol=3e-5),
            "quadratic gradient check failed",
        )
        _r6_require(
            torch.allclose(g0[:, 2:5], gq[:, 2:5], rtol=3e-4, atol=3e-5),
            "near-zero gradient match failed",
        )
        _r6_require(
            bool(((a - gq).abs()[:, -1] > 8 * (a - g0).abs()[:, -1]).all()),
            "large-drift restoring-force check failed",
        )

    _R6_CHECKED.add(key)
    if os.environ.get("RANK", "0") == "0":
        print(
            f"[R6] verified profile={profile} dispatch={path} "
            f"matched-at-zero=yes tail-check=yes",
            flush=True,
        )


def _r6_value(result):
    if torch.is_tensor(result):
        return result
    if type(result) is tuple and result and torch.is_tensor(result[0]):
        return result[0]
    raise RuntimeError("[R6] unsupported surrogate return type")


def _r6_bind(seen, mask, original):
    """Intercept the actual token surrogate call; preserve the control result."""
    def call(*args, **kwargs):
        profile = os.environ.get("STDO_R6_PROFILE", "")
        _r6_require(profile in {"logcosh", "quadratic"}, "missing/invalid profile")
        _r6_require(
            len(args) == 4 and not kwargs,
            f"{original.__name__}: review the four-argument surrogate interface",
        )
        x, a, c, config = args
        _r6_require(
            all(torch.is_tensor(t) for t in (x, a, c)),
            "expected tensor drift, advantage and curvature",
        )
        _r6_require(
            x.shape == mask.shape and a.numel() == x.numel(),
            "expected one drift and advantage per token",
        )
        _r6_require(
            bool(getattr(config, "use_log_cosh", False))
            and str(getattr(config, "log_cosh_mode", "")).lower() == "brc"
            and not bool(getattr(config, "use_tanh_gate", True))
            and str(getattr(config, "ratio_level", "")).lower() == "token"
            and not str(getattr(config, "surrogate_family", "") or "").strip(),
            "expected plain token-level BRC",
        )
        _r6_require(
            os.environ.get("GRAPO_CONTROL") == "vector_kl"
            and os.environ.get("GRAPO_EXPECT_FAMILY") == "BRC"
            and float(os.environ.get("GRAPO_VECTOR_STRENGTH", "nan")) == 0.0
            and _asym_cap() == 0.0,
            "expected field-off BRC without the extra restoring cap",
        )
        _r6_require(
            float(getattr(config, "outlier_tau", 0.0)) == 0.0,
            "outlier weighting would attenuate the quadratic tail",
        )

        epsilon = float(getattr(config, "stdo_epsilon", 0.01))
        _r6_require(math.isfinite(epsilon) and epsilon >= 0, "invalid epsilon")
        path = f"{original.__module__}.{original.__name__}"
        _r6_check_once(original, path, profile, x, c, config, epsilon)

        # Keep auxiliary outputs, if any, and replace only the loss tensor.
        if profile == "logcosh":
            result = original(*args, **kwargs)
            force_input = torch.tanh(c.detach().to(x) * x.detach())
        else:
            q = _r6_quadratic(x, a, c, epsilon)
            # A Tensor-only return needs no second forward. We cache the
            # probed return layout independently below.
            if _R6_RETURNS_TENSOR[path]:
                result = q
            else:
                with torch.no_grad():
                    raw = original(*args, **kwargs)
                _r6_require(type(raw) is tuple, f"{path}: return layout changed")
                result = (q, *raw[1:])
            force_input = c.detach().to(x) * x.detach()

        # Diagnostics of the restoring term itself, before loss reduction.
        # These are local to the worker rank at this loss invocation.
        with torch.no_grad():
            valid = mask.to(dtype=torch.bool)
            force = (a.detach().to(x).reshape_as(x).abs() + epsilon) * force_input
            mag = force[valid].abs()
            drift = x.detach()[valid].abs()
            tail = mag[drift >= 1.0]
            seen.append({
                "r6_restore_abs_max_local": float(mag.max().item()) if mag.numel() else 0.0,
                "r6_restore_abs_mean_local": float(mag.mean().item()) if mag.numel() else 0.0,
                "r6_restore_tail_abs_mean_local": (
                    float(tail.mean().item()) if tail.numel() else 0.0
                ),
                "r6_restore_tail_tokens_local": float(tail.numel()),
            })
        return result
    return call
'''

# Keep the cache declaration and its initialization in the injected code.
R6_CORE = R6_CORE.replace(
    "_R6_CHECKED = set()",
    "_R6_CHECKED = set()\n_R6_RETURNS_TENSOR = {}",
    1,
).replace(
    "        baseline = _r6_value(raw)",
    "        _R6_RETURNS_TENSOR[path] = torch.is_tensor(raw)\n"
    "        baseline = _r6_value(raw)",
    1,
)


def require(ok, message):
    if not ok:
        raise SystemExit("ERROR: " + message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def put_text(path, text):
    with path.open("x", encoding="utf-8") as f:
        f.write(text)


def put_json(path, data):
    put_text(path, json.dumps(data, indent=2, allow_nan=False) + "\n")


def one_replace(text, old, new, description):
    require(text.count(old) == 1, f"Expected exactly one {description}")
    return text.replace(old, new, 1)


def locked_copy(src, dst, locks):
    require(src.is_file() and not src.is_symlink(), f"Not a regular file: {src}")
    expected = locks.get(str(src))
    require(expected is not None, f"Not in old PLAN locks: {src}")
    require(sha(src) == expected, f"Old locked file changed: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open("rb") as fi, dst.open("xb") as fo:
        shutil.copyfileobj(fi, fo)
    require(sha(dst) == expected, f"Copy failed verification: {dst}")


def replace_function(text, name, replacement):
    tree = ast.parse(text)
    funcs = [
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == name
    ]
    require(len(funcs) == 1 and not funcs[0].decorator_list,
            f"Unexpected {name}() layout in locked worker")
    n = funcs[0]
    lines = text.splitlines(keepends=True)
    start, end = n.lineno - 1, n.end_lineno
    original = "".join(lines[start:end])
    lines[start:end] = [replacement(original)]
    return "".join(lines)


def make_worker(locked_text, jobs):
    # Config paths are populated by this builder, not by worker.prepare().
    matrix_jobs = [{k: v for k, v in j.items() if k != "config"} for j in jobs]
    text = replace_function(
        locked_text, "matrix",
        lambda _: "def matrix():\n    return " + repr(matrix_jobs) + "\n",
    )

    def wrap_env(original):
        original = one_replace(
            original, "def job_env(", "def _r6_base_job_env(", "job_env definition",
        )
        return original + '''

def job_env(j):
    env = _r6_base_job_env(j)
    profile = j["r6_profile"]
    need(j["arm"] == "brc_kl" and profile in {"logcosh", "quadratic"},
         "Invalid R6 arm/profile")
    need("STDO_" in PREFIXES, "R6 profile would not be stripped from inherited env")
    need(env.get("GRAPO_CONTROL") == "vector_kl"
         and env.get("GRAPO_EXPECT_FAMILY") == "BRC"
         and env.get("GRAPO_VECTOR_STRENGTH") == "0"
         and env.get("STDO_ASYM_CAP") == "0",
         "R6 no longer inherits the field-off R1 environment")
    env["STDO_R6_PROFILE"] = profile
    return env
'''

    text = replace_function(text, "job_env", wrap_env)
    text = replace_function(
        text, "prepare",
        lambda _: (
            'def prepare(a):\n'
            '    raise RuntimeError("Use build_r6_plan.py to prepare a locked R6 plan")\n'
        ),
    )
    compile(text, "r6/worker.py", "exec")
    return text


def make_core(text):
    # The three anchors are in the locked source shown in the transcript.
    # Refuse unfamiliar layouts instead of patching a guessed branch.
    tree = ast.parse(text)
    heads = []
    for n in tree.body:
        if not isinstance(n, ast.FunctionDef):
            continue
        if any(
            isinstance(t, ast.Name) and t.id == "ent_lam"
            and isinstance(t.ctx, ast.Store)
            for t in ast.walk(n)
        ):
            heads.append(n)
    require(len(heads) == 1, "Cannot identify the main loss function")
    fn = heads[0]

    targets = {"_make_surrogate", "_rv_tensor_surrogate"}
    calls = [
        n for n in ast.walk(fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name) and n.func.id in targets
    ]
    require({n.func.id for n in calls} == targets,
            "Both surrogate call sites must be visible in the main loss")

    lines = text.splitlines(keepends=True)
    for call in sorted(calls, key=lambda n: (n.lineno, n.col_offset), reverse=True):
        n = call.func
        # These offsets are UTF-8 byte offsets in the Python AST.
        i = n.lineno - 1
        b = lines[i].encode("utf-8")
        expected = n.id.encode("ascii")
        start, end = n.col_offset, n.end_col_offset
        require(b[start:end] == expected, f"Cannot patch call at line {n.lineno}")
        replacement = f"_r6_bind(_r6_seen, mask, {n.id})".encode("ascii")
        lines[i] = (b[:start] + replacement + b[end:]).decode("utf-8")

    text = "".join(lines)
    text = one_replace(
        text, "    probe_metrics = {}\n",
        "    probe_metrics = {}\n    _r6_seen = []\n",
        "R6 dispatch initialization anchor",
    )
    text = one_replace(
        text,
        "    ent_lam = _entropy_gate_lambda(config, entropy, update_controller)\n",
        "    _r6_require(len(_r6_seen) == 1, "
        "'expected exactly one R6-intercepted token surrogate call')\n"
        "    probe_metrics.update(_r6_seen[0])\n"
        "    ent_lam = _entropy_gate_lambda(config, entropy, update_controller)\n",
        "R6 dispatch verification anchor",
    )
    text = one_replace(
        text, "\ndef _make_surrogate(\n",
        "\n" + R6_CORE + "\n\ndef _make_surrogate(\n",
        "R6 core helper insertion anchor",
    )
    compile(text, "r6/stdo_core.py", "exec")
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path.cwd())
    ap.add_argument("--name", default="r6_brc_quadratic_v1")
    ap.add_argument("--cohort", choices=("primary", "stress", "both"), default="primary")
    a = ap.parse_args()

    root = a.root.resolve()
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,60}", a.name) is not None,
            "Invalid suite name")
    old_suite = root / "analysis_out" / OLD_NAME
    old_pp = old_suite / "PLAN.json"
    require(sha(old_pp) == (old_suite / "PLAN.sha256").read_text().strip(),
            "Old PLAN.json hash mismatch")
    old = read_json(old_pp)
    require(old["schema"] == SCHEMA and old["root"] == str(root)
            and old["suite"] == str(old_suite),
            "Wrong old plan schema or project path")
    old_snap = Path(old["snapshot"])
    require(old_snap == old_suite / "src", "Unexpected old snapshot location")
    locks = old["locks"]

    suite = root / "analysis_out" / a.name
    output = root / "stdo_trl_runs" / a.name
    for p in (suite, output):
        require(not p.exists() and not p.is_symlink(), f"Already exists: {p}")
    for binary in ("python", "accelerate"):
        path = Path(old["venv"]) / "bin" / binary
        require(os.access(path, os.X_OK), f"Missing executable: {path}")

    def locked_read(path):
        require(path.is_file() and not path.is_symlink(),
                f"Not a regular file: {path}")
        require(locks.get(str(path)) == sha(path), f"Old lock mismatch: {path}")
        return path.read_text(encoding="utf-8")

    refs = {}
    for seed in (42, 43, 44):
        found = [
            j for j in old["jobs"]
            if j["group"] == "R1" and j["arm"] == "brc_kl"
            and j["phase"] == "main" and j["seed"] == seed
        ]
        require(len(found) == 1, f"Expected one R1 reference for seed {seed}")
        j = found[0]
        require(
            j["model"] == "Qwen/Qwen2.5-Math-1.5B"
            and j["steps"] == 1000 and j["gpu"] == 2
            and j["tokens"] == 2048 and j["samples"] == 2000
            and float(j["lr"]) == 1e-5 and j["fixed"] is None,
            f"Unexpected R1 job settings: {j['label']}",
        )
        cfg_path = Path(j["config"])
        require(cfg_path == old_suite / "configs" / (j["label"] + ".json"),
                f"Unexpected config path: {cfg_path}")
        cfg = json.loads(locked_read(cfg_path))
        require(
            cfg.get("method") == "STDO"
            and cfg.get("log_cosh_mode") == "brc"
            and cfg.get("ratio_level") == "token"
            and cfg.get("use_log_cosh") is True
            and cfg.get("use_tanh_gate") is False
            and cfg.get("use_kl_loss") is False
            and float(cfg.get("beta_kl", 1)) == 0.0
            and cfg.get("use_adaptive_c") is True
            and cfg.get("fixed_c_value") is None
            and float(cfg.get("stdo_epsilon", -1)) == 0.01,
            f"Unexpected R1 loss config: {cfg_path}",
        )
        refs[seed] = j, cfg_path, cfg

    require(refs[42][2] == refs[43][2] == refs[44][2],
            "R1 configs differ across seeds; review before pairing")

    jobs = []
    config_sources = {}
    selected = ("primary", "stress") if a.cohort == "both" else (a.cohort,)
    for cohort in selected:
        group, seeds, lr = COHORTS[cohort]
        for seed in seeds:
            ref, cfg_path, _ = refs[seed if cohort == "primary" else 42]
            for profile in PROFILES:
                label = f"{group}_{profile}_s{seed}"
                config = suite / "configs" / (label + ".json")
                jobs.append(dict(ref, label=label, group=group, seed=seed, lr=lr,
                                 r6_profile=profile, config=str(config)))
                config_sources[label] = cfg_path

    require(len({j["label"] for j in jobs}) == len(jobs), "Duplicate labels")
    worker_text = make_worker(locked_read(old_suite / "worker.py"), jobs)
    core_text = make_core(locked_read(old_snap / CORE))

    # Copy only locked inputs. Never run old snapshot() on already patched files.
    files = []
    for path in sorted(locks):
        src = Path(path)
        try:
            rel = src.relative_to(old_snap)
        except ValueError:
            continue
        require(rel.parts and ".." not in rel.parts
                and rel.parts[0] in {"stdo", "stdo_trl"},
                f"Unexpected file in old code snapshot: {src}")
        require(src.resolve() == src, f"Symlink or noncanonical snapshot path: {src}")
        files.append((src, rel))
    require(any(rel == CORE for _, rel in files), "Core is not in snapshot lock list")
    require({rel.parts[0] for _, rel in files} == {"stdo", "stdo_trl"},
            "Incomplete old snapshot")

    suite.mkdir(parents=True, exist_ok=False)
    (suite / "logs").mkdir()
    snap = suite / "src"
    for src, rel in files:
        dst = snap / rel
        if rel == CORE:
            dst.parent.mkdir(parents=True, exist_ok=True)
            put_text(dst, core_text)
        else:
            locked_copy(src, dst, locks)

    put_text(suite / "worker.py", worker_text)
    locked_copy(old_suite / "batch.sh", suite / "batch.sh", locks)
    for rel in ("configs/accelerate-2.yaml", "configs/accelerate-4.yaml",
                "configs/sat-template.json"):
        locked_copy(old_suite / rel, suite / rel, locks)
    for j in jobs:
        locked_copy(config_sources[j["label"]], Path(j["config"]), locks)

    put_json(suite / "R6_PROVENANCE.json", {
        "reference_plan": str(old_pp),
        "reference_plan_sha256": sha(old_pp),
        "cohorts": list(selected),
        "reference_core_sha256": locks[str(old_snap / CORE)],
        "r6_core_sha256": sha(snap / CORE),
        "reference_configs": {k: str(v) for k, v in config_sources.items()},
        "per_device_train_batch_size": 8,
        "control_is_intentional_rerun": True,
        "quadratic_surrogate": "A*x - 0.5*(abs(A)+epsilon)*c*x**2",
    })
    new_locks = {
        str(p): sha(p) for p in sorted(suite.rglob("*")) if p.is_file()
    }
    plan = dict(old, suite=str(suite), snapshot=str(snap), output=str(output),
                jobs=jobs, locks=new_locks)
    pp = suite / "PLAN.json"
    put_json(pp, plan)
    put_json(suite / "attempts.json", {})
    (suite / "submit.lock").touch(exist_ok=False)
    output.mkdir(parents=True, exist_ok=False)

    # The worker cannot load/submit a partially prepared plan before this exists.
    put_text(suite / "PLAN.sha256", sha(pp) + "\n")

    print(f"PLAN: {pp}")
    for j in jobs:
        print(f"  {j['label']}")
    print(f"main={len(jobs)} smoke=0 submitted=0")
    print("Original plan and old runs unchanged.")


if __name__ == "__main__":
    main()
