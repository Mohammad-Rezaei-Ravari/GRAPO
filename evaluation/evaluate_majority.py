#!/usr/bin/env python3
"""
Convenience wrapper for self-consistency / majority-vote evaluation.

Example:
  python evaluation/evaluate_majority.py \
    --run_dir stdo_trl_runs/... \
    --base_model Qwen/Qwen2.5-Math-1.5B \
    --export_dir exported_models/... \
    --datasets math500 \
    --num_samples 16 \
    --output_dir eval_results/...
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.evaluate_reasoning import main


if __name__ == "__main__":
    if "--num_samples" not in sys.argv:
        sys.argv.extend(["--num_samples", "16"])

    if "--pass_k" not in sys.argv:
        sys.argv.extend(["--pass_k", "1", "8", "16"])

    main()