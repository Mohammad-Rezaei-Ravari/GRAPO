#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stdo.rewards.dispatch import compute_reward
from stdo_trl.data.adapters import load_mbpp_dataset

ds = load_mbpp_dataset(split="train", max_samples=0, seed=42)

# راه‌حل‌های مرجع باید با تست‌های خودشان reward برابر 1 بگیرند
ok, bad = 0, []
for row in ds:
    sample = {
        "task_type": "code",
        "entry_point": row["entry_point"],
        "test_list": row["test_list"],
        "answer": row["answer"],
        "problem": row["problem"],
        "prompt": row["prompt"],
    }
    reward, info = compute_reward(completion=row["answer"], sample=sample)
    if reward >= 1.0:
        ok += 1
    else:
        bad.append((row["entry_point"], info.get("status"), (info.get("stderr") or "")[-120:]))

# کنترل منفی: پاسخ‌های اشتباه باید reward صفر بگیرند
first = ds[0]
neg_sample = {
    "task_type": "code",
    "entry_point": first["entry_point"],
    "test_list": first["test_list"],
}
negatives = ["", "def nothing():\n    pass", "```python\nprint(1)\n```"]
neg_ok = True
for completion in negatives:
    reward, _ = compute_reward(completion=completion, sample=neg_sample)
    if reward != 0.0:
        neg_ok = False

rate = ok / len(ds)
print(f"gold solutions passing: {ok}/{len(ds)} ({rate:.1%}) | negative controls ok: {neg_ok}")
for item in bad[:15]:
    print("FAIL", item)

import datetime
import hashlib
import json

marker = Path(__file__).resolve().parents[1] / "ablation_configs" / "MBPP_REWARD_VERIFIED.json"
src = Path(__file__).resolve().parents[1] / "stdo" / "rewards" / "code_verify.py"
passed = rate >= 0.95 and neg_ok

if passed:
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({
        "pass_rate": rate,
        "n_examples": len(ds),
        "n_passed": ok,
        "negative_controls_ok": neg_ok,
        "code_verify_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
    }, indent=2), encoding="utf-8")
    print("MBPP_REWARD_VERIFIED written ->", marker)
else:
    if marker.exists():
        marker.unlink()
    print("check FAILED: MBPP stays BLOCKED")

raise SystemExit(0 if passed else 1)