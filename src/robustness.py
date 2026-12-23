"""Re-score every reply three ways, to check that no conclusion rests on the answer parser.

    lenient   - the report's scoring: Final: line, else \\boxed{}, else last integer
    checked   - Final: or \\boxed{} as before; any other reply uses the model's own
                second-stage answer (results/extracted.jsonl, from extract_answers);
                a reply cut off at the token cap counts as no answer
    strict    - only an answer on a Final: line or in \\boxed{} counts; everything else is wrong

Writes results/robustness.csv (accuracy per model, prompt, condition under each rule) and
prints contrast consistency under each rule.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from parsing import parse_answer

ROOT = Path(__file__).resolve().parent
MAX_NEW = {"direct": 192, "cot": 256, "ignore": 192}
EXPLICIT = {"final_tag", "final_line", "boxed"}


def main() -> None:
    rows = [
        json.loads(l)
        for l in (ROOT / "results" / "generations.jsonl").open(encoding="utf-8")
        if l.strip()
    ]
    extracted = {}
    path = ROOT / "results" / "extracted.jsonl"
    if path.exists():
        for l in path.open(encoding="utf-8"):
            x = json.loads(l)
            extracted[(x["model"], x["prompt"], x["item_id"])] = x["extracted"]

    tokenizers = {}
    if any("hit_cap" not in r for r in rows):
        from transformers import AutoTokenizer

        for name in {r["model"] for r in rows if "hit_cap" not in r}:
            tokenizers[name] = AutoTokenizer.from_pretrained(name, local_files_only=True)

    missing = 0
    scored = []
    for r in rows:
        _, how = parse_answer(r["completion"])
        if "hit_cap" in r:
            cut = bool(r["hit_cap"])
        else:
            n = len(tokenizers[r["model"]](r["completion"], add_special_tokens=False)["input_ids"])
            cut = n >= MAX_NEW[r["prompt"]]
        lenient = r["pred"] == r["gold"]
        strict = lenient and how in EXPLICIT
        if how in EXPLICIT:
            checked = lenient
        elif cut:
            checked = False
        else:
            key = (r["model"], r["prompt"], r["item_id"])
            if key not in extracted:
                missing += 1
                checked = lenient
            else:
                checked = extracted[key] == r["gold"]
        scored.append({**r, "lenient": lenient, "checked": checked, "strict": strict})
    if missing:
        print(f"note: {missing} replies have no second-stage extraction; run extract_answers first")

    cells = defaultdict(list)
    for s in scored:
        cells[(s["model"], s["prompt"], s["condition"])].append(s)
    out = []
    for (model, prompt, cond), group in sorted(cells.items()):
        n = len(group)
        out.append(
            {
                "model": model,
                "prompt": prompt,
                "condition": cond,
                "n": n,
                "lenient": sum(g["lenient"] for g in group) / n,
                "checked": sum(g["checked"] for g in group) / n,
                "strict": sum(g["strict"] for g in group) / n,
            }
        )
    with (ROOT / "results" / "robustness.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)

    bases = defaultdict(lambda: defaultdict(dict))
    for s in scored:
        bases[(s["model"], s["prompt"])][s["base_id"]][s["condition"]] = s
    print("full-set contrast consistency (bases out of 64): lenient / checked / strict")
    for (model, prompt), b in sorted(bases.items()):
        res = []
        for rule in ("lenient", "checked", "strict"):
            res.append(sum(all(c[rule] for c in conds.values()) for conds in b.values()))
        print(f"  {model.split('/')[-1]:24} {prompt:7} " + " / ".join(map(str, res)))
    print("wrote results/robustness.csv")


if __name__ == "__main__":
    main()
