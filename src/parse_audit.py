"""Audit how each stored answer was parsed and whether the reply hit the token cap.

Reads results/generations.jsonl (left unchanged) and writes results/parse_audit.csv
with one row per model, prompt, and condition. The scored prediction is the one in
generations.jsonl; this script only checks it.

Columns:
  accuracy         - the score used in the report
  format_accuracy  - correct and taken from the requested Final: line
  n_boxed, n_last_int - answers taken from \\boxed{} or from the last integer instead
  n_hit_cap        - replies that used the whole token budget (cut off)
  n_eq_change      - predictions that would change if "Final: a + b = c" were read as c
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

from parsing import FORMAT_PARSES, parse_answer

MAX_NEW_TOKENS = {"direct": 192, "cot": 256, "ignore": 192}


def eq_reading(text: str) -> int | None:
    """The number after the last '=' on the last Final: line that starts with a number."""
    lines = [
        line
        for line in re.findall(r"Final:[^\n]*", text, flags=re.IGNORECASE)
        if re.match(r"Final:\s*\**\s*\$?\s*-?\d+", line, flags=re.IGNORECASE)
    ]
    if not lines or "=" not in lines[-1]:
        return None
    nums = re.findall(r"-?\d+", lines[-1].split("=")[-1])
    return int(nums[0]) if nums else None


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=root / "results" / "generations.jsonl")
    parser.add_argument("--out", type=Path, default=root / "results" / "parse_audit.csv")
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.results.open(encoding="utf-8") if line.strip()]

    # Older rows have no token count, so re-tokenize the completion with the model's tokenizer.
    tokenizers = {}
    if any("hit_cap" not in r for r in rows):
        from transformers import AutoTokenizer

        for name in {r["model"] for r in rows}:
            try:
                tokenizers[name] = AutoTokenizer.from_pretrained(name, local_files_only=True)
            except OSError:
                tokenizers[name] = AutoTokenizer.from_pretrained(name)

    buckets = defaultdict(list)
    mismatches = 0
    for r in rows:
        pred, how = parse_answer(r["completion"])
        if pred != r["pred"]:
            mismatches += 1
        if "hit_cap" in r:
            hit_cap = bool(r["hit_cap"])
        else:
            # The decoded text drops the end-of-turn token, so a reply that stopped on its
            # own re-tokenizes to fewer tokens than the cap.
            n = len(tokenizers[r["model"]](r["completion"], add_special_tokens=False)["input_ids"])
            hit_cap = n >= MAX_NEW_TOKENS[r["prompt"]]
        alt = eq_reading(r["completion"])
        buckets[(r["model"], r["prompt"], r["condition"])].append(
            {
                "correct": r["correct"],
                "format": how in FORMAT_PARSES,
                "how": how,
                "hit_cap": hit_cap,
                "eq_change": alt is not None and alt != r["pred"],
                "eq_correct": (alt if alt is not None else r["pred"]) == r["gold"],
            }
        )

    out = []
    for (model, prompt, condition), group in sorted(buckets.items()):
        n = len(group)
        out.append(
            {
                "model": model,
                "prompt": prompt,
                "condition": condition,
                "n": n,
                "accuracy": sum(g["correct"] for g in group) / n,
                "n_format": sum(g["format"] for g in group),
                "format_accuracy": sum(g["correct"] and g["format"] for g in group) / n,
                "n_boxed": sum(g["how"] == "boxed" for g in group),
                "n_last_int": sum(g["how"] == "last_int" for g in group),
                "n_fail": sum(g["how"] == "fail" for g in group),
                "n_hit_cap": sum(g["hit_cap"] for g in group),
                "n_hit_cap_correct": sum(g["hit_cap"] and g["correct"] for g in group),
                "n_eq_change": sum(g["eq_change"] for g in group),
                "eq_accuracy": sum(g["eq_correct"] for g in group) / n,
            }
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        writer.writeheader()
        writer.writerows(out)

    print(f"{mismatches} stored predictions differ from the current parser")
    print(f"{'model':24} {'prompt':7} n  format boxed last_int hit_cap(correct) eq_change")
    totals = defaultdict(lambda: defaultdict(int))
    for row in out:
        t = totals[(row["model"].split("/")[-1], row["prompt"])]
        for key in (
            "n",
            "n_format",
            "n_boxed",
            "n_last_int",
            "n_hit_cap",
            "n_hit_cap_correct",
            "n_eq_change",
        ):
            t[key] += row[key]
    for (model, prompt), t in sorted(totals.items()):
        print(
            f"{model:24} {prompt:7} {t['n']} {t['n_format']:4} {t['n_boxed']:5} "
            f"{t['n_last_int']:6} "
            f"{t['n_hit_cap']:5} ({t['n_hit_cap_correct']}) {t['n_eq_change']:5}"
        )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
