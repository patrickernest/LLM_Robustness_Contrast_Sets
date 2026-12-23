"""Exact McNemar tests on paired predictions from results/generations.jsonl.

Two comparisons share items, so they are paired:
  prompts - two prompts, same model, same condition (64 items)
  edits   - one edit against the original item, same model and prompt (64 bases)

The exact test uses only the discordant pairs: b items right under A and wrong
under B, c items the other way. Two-sided p = min(1, 2 * P[Binom(b+c, 0.5) <= min(b, c)]).
Writes results/mcnemar.csv. The p column is uncorrected; p_holm applies Holm's
correction across all rows.
"""

from __future__ import annotations

import argparse
import csv
import json
from itertools import combinations
from math import comb
from pathlib import Path


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def holm(pvalues: list[float]) -> list[float]:
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted = [0.0] * len(pvalues)
    running = 0.0
    m = len(pvalues)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=root / "results" / "generations.jsonl")
    parser.add_argument("--out", type=Path, default=root / "results" / "mcnemar.csv")
    args = parser.parse_args()

    correct = {}
    for line in args.results.open(encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            correct[(r["model"], r["prompt"], r["base_id"], r["condition"])] = bool(r["correct"])

    models = sorted({k[0] for k in correct})
    prompts = sorted({k[1] for k in correct})
    bases = sorted({k[2] for k in correct})
    conditions = sorted({k[3] for k in correct})

    rows = []

    def add(kind, model, a_label, b_label, condition, pairs):
        b = sum(x and not y for x, y in pairs)
        c = sum(y and not x for x, y in pairs)
        rows.append(
            {
                "kind": kind,
                "model": model,
                "a": a_label,
                "b": b_label,
                "condition": condition,
                "n": len(pairs),
                "acc_a": sum(x for x, _ in pairs) / len(pairs),
                "acc_b": sum(y for _, y in pairs) / len(pairs),
                "a_only": b,
                "b_only": c,
                "p": mcnemar_exact(b, c),
            }
        )

    for model in models:
        for cond in conditions:
            for pa, pb in combinations(prompts, 2):
                pairs = [
                    (correct[(model, pa, base, cond)], correct[(model, pb, base, cond)])
                    for base in bases
                    if (model, pa, base, cond) in correct and (model, pb, base, cond) in correct
                ]
                if pairs:
                    add("prompts", model, pa, pb, cond, pairs)
        for prompt in prompts:
            for cond in conditions:
                if cond == "original":
                    continue
                pairs = [
                    (
                        correct[(model, prompt, base, "original")],
                        correct[(model, prompt, base, cond)],
                    )
                    for base in bases
                    if (model, prompt, base, "original") in correct
                    and (model, prompt, base, cond) in correct
                ]
                if pairs:
                    add("edits", model, f"{prompt}:original", f"{prompt}:{cond}", cond, pairs)

    for row, adj in zip(rows, holm([r["p"] for r in rows])):
        row["p_holm"] = adj

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} tests to {args.out}")


if __name__ == "__main__":
    main()
