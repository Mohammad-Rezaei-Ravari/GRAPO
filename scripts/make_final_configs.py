#!/usr/bin/env python3
"""Create missing fixed-curvature configs by mirroring how an existing fixed config differs
from its adaptive twin (grapo_brc vs grapo_brc_fixed_c1.15). Dry-run unless --apply.
python scripts/make_final_configs.py --root . [--apply] [--no-validate]"""
import argparse, json, math, sys
from pathlib import Path

NEEDED = [("grapo_sat", "grapo_sat_fixed_c4.5", 4.5), ("grapo_eq", "grapo_eq_fixed_c2", 2.0)]
REF_ADAPT, REF_FIXED, REF_C = "grapo_brc", "grapo_brc_fixed_c1.15", 1.15

def load(p): return json.loads(Path(p).read_text(encoding="utf-8"))

def retarget(v, c):
    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isclose(v, REF_C, abs_tol=1e-9): return c
    if isinstance(v, str) and ("1.15" in v or "1p15" in v): return v.replace("1.15", str(c)).replace("1p15", str(c).replace(".", "p"))
    return v

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="."); ap.add_argument("--apply", action="store_true")
    ap.add_argument("--no-validate", action="store_true"); ap.add_argument("--dir", default="ablation_configs/final")
    a = ap.parse_args(); d = Path(a.root) / a.dir
    ra, rf = d / f"{REF_ADAPT}.json", d / f"{REF_FIXED}.json"
    if ra.is_file() and rf.is_file():
        A, F = load(ra), load(rf)
        diff = {k: F[k] for k in F if A.get(k, object()) != F[k]}
        print("reference transform (adaptive -> fixed) keys:", sorted(diff))
    else:
        diff = {"use_adaptive_c": False, "use_signal_gate": False, "fixed_c_value": REF_C}
        print("reference pair missing; using the 3-key transform", sorted(diff))
    if "fixed_c_value" not in diff: raise SystemExit("transform has no fixed_c_value; refusing to guess")
    validate = not a.no_validate
    if validate:
        sys.path.insert(0, str(Path(a.root).resolve()))
        try: from stdo.configs.base import STDOConfig
        except Exception as e: raise SystemExit(f"cannot import STDOConfig ({e}); activate the venv or use --no-validate")
    for base, name, c in NEEDED:
        out, src = d / f"{name}.json", d / f"{base}.json"
        if out.exists(): print("exists, leaving untouched:", out); continue
        if not src.is_file(): raise SystemExit(f"missing base config {src}")
        cfg = load(src)
        for k, v in diff.items(): cfg[k] = retarget(v, c)
        cfg["fixed_c_value"] = c
        if "description" in cfg and isinstance(cfg["description"], str): cfg["description"] = name
        if validate:
            obj = None
            tmp = out.with_suffix(".validate.json"); tmp.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
            try:
                obj = STDOConfig.from_json_file(str(tmp))
                if not math.isclose(float(obj.c_bar), c, abs_tol=1e-8): raise SystemExit(f"{name}: c_bar={obj.c_bar} != {c}")
                if bool(getattr(obj, "use_adaptive_c", False)): raise SystemExit(f"{name}: adaptive controller still enabled")
            finally:
                tmp.unlink(missing_ok=True)
        print(("WRITE " if a.apply else "would write ") + str(out)); print(json.dumps({k: cfg[k] for k in sorted(diff)}, indent=1))
        if a.apply: out.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print("done" if a.apply else "dry-run only; add --apply")

if __name__ == "__main__": main()
