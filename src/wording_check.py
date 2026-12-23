"""Paired comparison of each second prompt wording with the main wording.

For every model, key condition, and second wording (cot2 against cot, direct2 against direct),
the same 64 stories are answered under both wordings. The script reports both accuracies, the
discordant pairs (stories right only under the main wording, right only under the new one), and
an exact two-sided McNemar p-value. Writes results/wording_check.csv.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from significance import mcnemar_exact

ROOT = Path(__file__).resolve().parent
PAIRS = {"cot2": "cot", "direct2": "direct"}
FILES = {"cot2": "generations_cot2.jsonl", "direct2": "generations_direct2.jsonl"}
SHORT = {
    "Qwen/Qwen2.5-0.5B-Instruct": "Qwen-0.5B",
    "Qwen/Qwen2.5-1.5B-Instruct": "Qwen-1.5B",
    "HuggingFaceTB/SmolLM2-1.7B-Instruct": "SmolLM2",
}


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def main() -> None:
    main_rows = {
        (r["model"], r["prompt"], r["item_id"]): r["correct"]
        for r in load(ROOT / "results" / "generations.jsonl")
    }
    out = []
    for new, old in PAIRS.items():
        groups: dict[tuple[str, str], list[tuple[bool, bool]]] = {}
        for r in load(ROOT / "results" / FILES[new]):
            ref = main_rows.get((r["model"], old, r["item_id"]))
            if ref is None:
                continue
            groups.setdefault((r["model"], r["condition"]), []).append(
                (bool(ref), bool(r["correct"]))
            )
        for (model, cond), pairs in sorted(groups.items()):
            n = len(pairs)
            only_old = sum(a and not b for a, b in pairs)
            only_new = sum(b and not a for a, b in pairs)
            out.append(
                {
                    "model": SHORT.get(model, model),
                    "wording": new,
                    "compared_with": old,
                    "condition": cond,
                    "n": n,
                    "acc_main": round(100 * sum(a for a, _ in pairs) / n, 1),
                    "acc_new": round(100 * sum(b for _, b in pairs) / n, 1),
                    "right_only_main": only_old,
                    "right_only_new": only_new,
                    "p_mcnemar": round(mcnemar_exact(only_old, only_new), 4),
                }
            )
    path = ROOT / "results" / "wording_check.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(
            f"{r['model']:10} {r['wording']:8} {r['condition']:18} {r['acc_main']:6} -> "
            f"{r['acc_new']:6}"
            f"  ({r['right_only_main']} vs {r['right_only_new']}, p={r['p_mcnemar']})"
        )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
