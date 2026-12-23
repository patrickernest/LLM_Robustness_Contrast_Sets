"""Check the report's key findings against the robustness runs.

Columns:
  main     - the report's set, greedy decoding (results/generations.jsonl)
  redraw   - a new random draw of the same design (results/generations_redraw.jsonl)
  large    - two-digit operands (results/generations_large.jsonl)
  sampled  - main set, temperature 0.7, mean accuracy over k samples (results/samples.jsonl)
  cot2     - main set, second step-by-step wording (results/generations_cot2.jsonl)
  direct2  - main set, second direct wording (results/generations_direct2.jsonl)

Writes results/robustness_sets.csv and prints the table. Cells that a run does not cover are blank.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCES = {
    "main": ROOT / "results" / "generations.jsonl",
    "redraw": ROOT / "results" / "generations_redraw.jsonl",
    "large": ROOT / "results" / "generations_large.jsonl",
    "sampled": ROOT / "results" / "samples.jsonl",
    # Second step-by-step wording ("Let's think step by step"), main set, key conditions only.
    # Its rows are compared with the main chain-of-thought rows.
    "cot2": ROOT / "results" / "generations_cot2.jsonl",
    # Second direct wording ("What is the answer? Give just the number."), same conditions.
    # Its rows are compared with the main direct rows.
    "direct2": ROOT / "results" / "generations_direct2.jsonl",
}
SECOND_WORDING = {"cot2": "cot", "direct2": "direct"}
MODELS = [
    ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen 0.5B"),
    ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen 1.5B"),
    ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "SmolLM2"),
]
# (metric key, label, condition, kind); kind "acc" = accuracy, "repeat" = answers equal to the
# original question's gold, "subtract" = gold minus the no-op number.
METRICS = [
    ("original", "original", "original", "acc"),
    ("star_first", "distractor, first", "distractor_start", "acc"),
    ("star_middle", "distractor, middle", "irrelevant_number", "acc"),
    ("noop", "no-op clause", "noop", "acc"),
    ("noop_subtract", "no-op: subtracts the number", "noop", "subtract"),
    ("qt", "question target", "question_target", "acc"),
    ("qt_repeat", "question target: repeats old answer", "question_target", "repeat"),
]
CONDITIONS = None  # every condition present counts toward consistency


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def value(row: dict, kind: str) -> bool:
    if kind == "acc":
        return bool(row["correct"])
    if kind == "repeat":
        return row["pred"] == row["slots"]["gold_original"]
    if kind == "subtract":
        return row["pred"] == row["gold"] - row["slots"]["noop"]
    raise ValueError(kind)


def main() -> None:
    data = {name: load(path) for name, path in SOURCES.items()}
    cells = defaultdict(list)  # (source, model, prompt, metric) -> values
    for name, rows in data.items():
        for r in rows:
            prompt = SECOND_WORDING.get(r["prompt"], r["prompt"])
            for key, _, cond, kind in METRICS:
                if r["condition"] == cond:
                    cells[(name, r["model"], prompt, key)].append(value(r, kind))

    # Full-set contrast consistency for the greedy sets (all 13 versions of a story correct).
    consistency = {}
    for name in ("main", "redraw", "large"):
        bases = defaultdict(lambda: defaultdict(list))
        for r in data[name]:
            bases[(r["model"], r["prompt"])][r["base_id"]].append(r["correct"])
        for (model, prompt), b in bases.items():
            full = [v for v in b.values() if len(v) == 13]
            if full:
                consistency[(name, model, prompt)] = (sum(all(v) for v in full), len(full))

    out = []
    for model, short in MODELS:
        for prompt in ("direct", "cot"):
            for key, label, _, _ in METRICS:
                rec = {"model": short, "prompt": prompt, "metric": label}
                for name in SOURCES:
                    vals = cells.get((name, model, prompt, key))
                    rec[name] = round(100 * sum(vals) / len(vals), 1) if vals else ""
                out.append(rec)
            rec = {"model": short, "prompt": prompt, "metric": "all 13 versions right (of 64)"}
            for name in SOURCES:
                c = consistency.get((name, model, prompt))
                rec[name] = c[0] if c else ""
            out.append(rec)

    path = ROOT / "results" / "robustness_sets.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "prompt", "metric", *SOURCES])
        w.writeheader()
        w.writerows(out)
    print(f"{'model':10} {'prompt':6} {'metric':38} " + " ".join(f"{s:>8}" for s in SOURCES))
    for r in out:
        print(
            f"{r['model']:10} {r['prompt']:6} {r['metric']:38} "
            + " ".join(f"{str(r[s]):>8}" for s in SOURCES)
        )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
