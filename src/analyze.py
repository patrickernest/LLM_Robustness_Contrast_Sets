"""Summaries for the contrast-set evaluation."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def load_rows(path: Path, model: str | None) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if model is None or row["model"] == model:
                rows.append(row)
    return rows


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float | None, float | None]:
    """95% Wilson score interval for k successes in n trials."""
    if n <= 0:
        return None, None
    p = k / n
    z2 = z * z
    denom = 1 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    margin = z * math.sqrt((p * (1 - p) + z2 / (4 * n)) / n) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def trap_name(row: dict) -> str:
    if row["pred"] is None:
        return "unparsed"
    if row["correct"]:
        return "correct"
    slots = row["slots"]
    pred = row["pred"]
    noop = slots.get("noop")
    if row["condition"] == "noop" and isinstance(noop, int):
        if pred == row["gold"] - noop:
            return "noop_subtract"
        if pred == row["gold"] + noop:
            return "noop_add"
        if pred == noop:
            return "copied_noop"
    named = {
        "copied_distractor": slots["distractor"],
        "copied_x": slots["x"],
        "copied_y": slots["y"],
        "copied_z": slots["z"],
        "gold_original": slots["gold_original"],
        "gold_question": slots["gold_question"],
        "gold_rescale": slots["gold_rescale"],
    }
    if slots["z"] is not None:
        named["intermediate_sum"] = slots["x"] + slots["y"]
    for name, value in named.items():
        if value is not None and pred == value and name != "correct":
            # Prefer a label that is not also the gold for this row.
            if value != row["gold"]:
                return name
    return "other_wrong"


def paired_stats(rows: list[dict]) -> list[dict]:
    """Compare each edit to the original item under the same model and prompt."""
    index = {(r["model"], r["prompt"], r["item_id"]): r for r in rows}
    buckets = defaultdict(list)
    for row in rows:
        if row["condition"] == "original":
            continue
        original = index.get((row["model"], row["prompt"], f"{row['base_id']}-original"))
        if original is None:
            continue
        pred_changed = row["pred"] != original["pred"]
        kept_correct = bool(original["correct"] and row["correct"])
        broke_correct = bool(original["correct"] and not row["correct"])
        fixed_wrong = bool(not original["correct"] and row["correct"])
        buckets[
            (row["model"], row["prompt"], row["family"], row["condition"], row["edit_class"])
        ].append(
            {
                "pred_changed": pred_changed,
                "kept_correct": kept_correct,
                "broke_correct": broke_correct,
                "fixed_wrong": fixed_wrong,
                "original_correct": original["correct"],
                "correct": row["correct"],
            }
        )
    summary = []
    for key, pairs in sorted(buckets.items()):
        model, prompt, family, condition, edit_class = key
        n = len(pairs)
        n_correct = sum(p["correct"] for p in pairs)
        n_orig_correct = sum(p["original_correct"] for p in pairs)
        lo, hi = wilson_interval(n_correct, n)
        summary.append(
            {
                "model": model,
                "prompt": prompt,
                "family": family,
                "condition": condition,
                "edit_class": edit_class,
                "n": n,
                "n_correct": n_correct,
                "accuracy": n_correct / n,
                "acc_low": lo,
                "acc_high": hi,
                "pred_change_rate": sum(p["pred_changed"] for p in pairs) / n,
                "n_original_correct": n_orig_correct,
                "stay_correct_given_original_correct": (
                    sum(p["kept_correct"] for p in pairs) / n_orig_correct
                    if n_orig_correct
                    else None
                ),
                "break_rate_given_original_correct": (
                    sum(p["broke_correct"] for p in pairs) / n_orig_correct
                    if n_orig_correct
                    else None
                ),
            }
        )
    return summary


def accuracy_table(rows: list[dict]) -> list[dict]:
    buckets = defaultdict(list)
    for row in rows:
        buckets[(row["model"], row["prompt"], row["condition"], row["edit_class"])].append(row)
    table = []
    for key, group in sorted(buckets.items()):
        model, prompt, condition, edit_class = key
        n = len(group)
        k = sum(r["correct"] for r in group)
        lo, hi = wilson_interval(k, n)
        table.append(
            {
                "model": model,
                "prompt": prompt,
                "condition": condition,
                "edit_class": edit_class,
                "n": n,
                "n_correct": k,
                "accuracy": k / n,
                "acc_low": lo,
                "acc_high": hi,
                "parse_fail": sum(r["parse"] == "fail" for r in group) / n,
                "used_final_tag": sum(r["parse"] == "final_tag" for r in group) / n,
            }
        )
    return table


TRAP_COLUMNS = [
    "correct",
    "copied_distractor",
    "copied_noop",
    "noop_subtract",
    "noop_add",
    "copied_x",
    "copied_y",
    "copied_z",
    "intermediate_sum",
    "gold_original",
    "gold_question",
    "gold_rescale",
    "other_wrong",
    "unparsed",
]

# The nine conditions from the first experiment, used so consistency can be
# compared before and after the three added tests.
ORIGINAL_CONDITIONS = [
    "original",
    "rename",
    "relexicalize",
    "reorder",
    "typo",
    "irrelevant",
    "irrelevant_number",
    "rescale",
    "question_target",
]
INVARIANT_CONDITIONS = [
    "original",
    "rename",
    "relexicalize",
    "reorder",
    "typo",
    "typo_swap",
    "irrelevant",
    "irrelevant_number",
    "distractor_start",
    "distractor_end",
    "noop",
]
VARIANT_CONDITIONS = ["rescale", "question_target"]


def error_type_table(rows: list[dict]) -> list[dict]:
    buckets = defaultdict(lambda: defaultdict(int))
    for row in rows:
        key = (row["model"], row["prompt"], row["family"], row["condition"], row["edit_class"])
        buckets[key][row["trap"]] += 1
    table = []
    for key, counts in sorted(buckets.items()):
        model, prompt, family, condition, edit_class = key
        n = sum(counts.values())
        record = {
            "model": model,
            "prompt": prompt,
            "family": family,
            "condition": condition,
            "edit_class": edit_class,
            "n": n,
        }
        for name in TRAP_COLUMNS:
            record[name] = counts.get(name, 0)
        table.append(record)
    return table


def _rate(flags: list[bool]) -> tuple[int, int, float | None, float | None, float | None]:
    n = len(flags)
    k = sum(flags)
    lo, hi = wilson_interval(k, n)
    return k, n, (k / n if n else None), lo, hi


def consistency_table(rows: list[dict]) -> list[dict]:
    """Gardner contrast consistency: a base passes only if every member is correct.

    Full-set consistency uses every condition. Invariance consistency uses the
    original item and every label-preserving edit. Directional consistency uses
    the two edits whose gold answer changes. The original-nine rate uses only
    the conditions from the first experiment.
    """
    grouped: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for row in rows:
        grouped[(row["model"], row["prompt"], row["base_id"])][row["condition"]] = row

    buckets: dict[tuple, list[dict]] = defaultdict(list)
    for (model, prompt, _base_id), items in grouped.items():
        buckets[(model, prompt)].append(items)

    table = []
    for (model, prompt), bases in sorted(buckets.items()):

        def passes(conditions: list[str], items: dict[str, dict] = None) -> bool:
            return all(cond in items and items[cond]["correct"] for cond in conditions)

        full = [passes(INVARIANT_CONDITIONS + VARIANT_CONDITIONS, items) for items in bases]
        inv = [passes(INVARIANT_CONDITIONS, items) for items in bases]
        directional = [passes(VARIANT_CONDITIONS, items) for items in bases]
        original_nine = [passes(ORIGINAL_CONDITIONS, items) for items in bases]
        record = {"model": model, "prompt": prompt, "n_bases": len(bases)}
        for name, flags in (
            ("full_set", full),
            ("invariance", inv),
            ("directional", directional),
            ("original_nine", original_nine),
        ):
            k, n, rate, lo, hi = _rate(flags)
            record[f"{name}_correct"] = k
            record[f"{name}_n"] = n
            record[f"{name}_rate"] = rate
            record[f"{name}_low"] = lo
            record[f"{name}_high"] = hi
        table.append(record)
    return table


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def example_bank(rows: list[dict], limit: int = 6) -> dict:
    """Illustrative cases the report needs: invariant breaks and variant misses."""
    index = {(r["model"], r["prompt"], r["item_id"]): r for r in rows}
    breaks = []
    misses = []
    for row in rows:
        original = index.get((row["model"], row["prompt"], f"{row['base_id']}-original"))
        if original is None or row["condition"] == "original":
            continue
        record = {
            "model": row["model"],
            "prompt": row["prompt"],
            "item_id": row["item_id"],
            "condition": row["condition"],
            "gold": row["gold"],
            "pred": row["pred"],
            "original_gold": original["gold"],
            "original_pred": original["pred"],
            "trap": trap_name(row),
            "completion": row["completion"][:500],
        }
        if row["edit_class"] == "invariant" and original["correct"] and not row["correct"]:
            breaks.append(record)
        if (
            row["edit_class"] == "variant"
            and original["correct"]
            and row["pred"] == original["pred"]
            and row["pred"] != row["gold"]
        ):
            misses.append(record)
    return {"invariant_breaks": breaks[:limit], "variant_misses": misses[:limit]}


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=root / "results" / "generations.jsonl")
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    rows = load_rows(args.results, args.model)
    if not rows:
        raise SystemExit(f"no rows in {args.results}")
    for row in rows:
        row["trap"] = trap_name(row)

    acc = accuracy_table(rows)
    paired = paired_stats(rows)
    errors = error_type_table(rows)
    consistency = consistency_table(rows)
    out_dir = root / "results"
    write_csv(out_dir / "accuracy.csv", acc)
    write_csv(out_dir / "paired.csv", paired)
    write_csv(out_dir / "error_types.csv", errors)
    write_csv(out_dir / "consistency.csv", consistency)
    examples = example_bank(rows)
    (out_dir / "examples.json").write_text(json.dumps(examples, indent=2), encoding="utf-8")

    print("accuracy by model, prompt, and condition")
    for row in acc:
        short = row["model"].split("/")[-1]
        print(
            f"{short:28} {row['prompt']:8} {row['condition']:20} {row['edit_class']:10} "
            f"{row['n_correct']:3}/{row['n']:<3} acc={row['accuracy']:.3f} "
            f"[{row['acc_low']:.3f}, {row['acc_high']:.3f}]"
        )
    print("\ncontrast consistency (a base counts only if every member is correct)")
    for row in consistency:
        short = row["model"].split("/")[-1]
        print(
            f"{short:28} {row['prompt']:8} "
            f"full={row['full_set_correct']}/{row['full_set_n']} "
            f"inv={row['invariance_correct']}/{row['invariance_n']} "
            f"dir={row['directional_correct']}/{row['directional_n']} "
            f"original9={row['original_nine_correct']}/{row['original_nine_n']}"
        )
    print("\npairwise change vs original, averaged over families")
    folded = defaultdict(list)
    for row in paired:
        folded[(row["prompt"], row["condition"], row["edit_class"])].append(row)
    for key, group in sorted(folded.items()):
        prompt, condition, edit_class = key
        n = sum(r["n"] for r in group)
        acc_n = sum(r["accuracy"] * r["n"] for r in group) / n
        ch_n = sum(r["pred_change_rate"] * r["n"] for r in group) / n
        orig_n = sum(r["n_original_correct"] for r in group)
        stay_n = sum(
            (r["stay_correct_given_original_correct"] or 0) * r["n_original_correct"] for r in group
        )
        stay = stay_n / orig_n if orig_n else float("nan")
        print(
            f"{prompt:8} {condition:20} {edit_class:10} acc={acc_n:.3f} "
            f"pred_changed={ch_n:.3f} stay_if_orig_ok={stay:.3f} n={n}"
        )


if __name__ == "__main__":
    main()
