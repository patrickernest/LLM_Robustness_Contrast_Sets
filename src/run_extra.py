"""Run the three robustness checks in order, resumably.

    python run_extra.py

1. a redrawn set (new seed, same design)    -> results/generations_redraw.jsonl
2. a two-digit set (larger operands)        -> results/generations_large.jsonl
3. sampled answers on the main set (k=3)    -> results/samples.jsonl

Direct and chain-of-thought prompts only; the ignore prompt is a control and is left out to
save GPU time. Every step skips work that is already stored, so the script can be rerun.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = [
    ("Qwen/Qwen2.5-0.5B-Instruct", "16"),
    ("Qwen/Qwen2.5-1.5B-Instruct", "8"),
    ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "8"),
]
SETS = [
    ("data/contrast_redraw.jsonl", "results/generations_redraw.jsonl"),
    ("data/contrast_large.jsonl", "results/generations_large.jsonl"),
]


def run(cmd: list[str]) -> None:
    print("STEP", " ".join(cmd[1:]), flush=True)
    result = subprocess.run(cmd, cwd=ROOT)
    if result.returncode != 0:
        print(f"FAILED ({result.returncode}): {' '.join(cmd[1:])}", flush=True)
        sys.exit(result.returncode)


def main() -> None:
    py = sys.executable
    for data, out in SETS:
        for model, bs in MODELS:
            run([py, "run_eval.py", "--model", model, "--prompts", "direct", "cot",
                 "--batch-size", bs, "--data", data, "--out", out])
    for model, bs in MODELS:
        run([py, "sample_eval.py", "--model", model, "--batch-size", "4" if bs == "8" else "8"])
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
