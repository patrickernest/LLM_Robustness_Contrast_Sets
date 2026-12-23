"""Second-stage answer extraction (Kojima et al., 2022) for replies without a Final: line.

For every stored reply whose answer did not come from the requested Final: line, the
same model is shown its own reply and asked to finish the line "Final:". The integer it
writes is the extracted answer. This checks the regex fallback (boxed / last integer)
with the model itself instead of a heuristic.

Writes results/extracted.jsonl (one row per checked reply) and prints agreement.
Uses the locally cached models; greedy decoding, at most 8 new tokens.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from parsing import FORMAT_PARSES, parse_answer
from run_eval import PROMPTS

ROOT = Path(__file__).resolve().parent
SUFFIX = "\n\nFinal:"


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def main() -> None:
    rows = load(ROOT / "results" / "generations.jsonl")
    items = {r["id"]: r for r in load(ROOT / "data" / "contrast.jsonl")}
    todo = [r for r in rows if parse_answer(r["completion"])[1] not in FORMAT_PARSES]
    print(f"{len(todo)} replies without a Final: line")
    out_path = ROOT / "results" / "extracted.jsonl"
    results = []
    for model_name in sorted({r["model"] for r in todo}):
        group = [r for r in todo if r["model"] == model_name]
        tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model = (
            AutoModelForCausalLM.from_pretrained(
                model_name, torch_dtype=dtype, local_files_only=True
            )
            .to("cuda")
            .eval()
        )
        for flag in ("temperature", "top_p", "top_k"):
            if hasattr(model.generation_config, flag):
                setattr(model.generation_config, flag, None)
        for start in range(0, len(group), 16):
            batch = group[start : start + 16]
            texts = []
            for r in batch:
                user = PROMPTS[r["prompt"]].format(problem=items[r["item_id"]]["problem"])
                head = tok.apply_chat_template(
                    [{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True
                )
                texts.append(head + r["completion"].rstrip() + SUFFIX)
            enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
            with torch.inference_mode():
                gen = model.generate(
                    **enc, max_new_tokens=8, do_sample=False, pad_token_id=tok.pad_token_id
                )
            outs = tok.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
            for r, o in zip(batch, outs):
                m = re.search(r"-?\d+", o)
                extracted = int(m.group(0)) if m else None
                results.append(
                    {
                        "model": r["model"],
                        "prompt": r["prompt"],
                        "item_id": r["item_id"],
                        "condition": r["condition"],
                        "gold": r["gold"],
                        "regex_pred": r["pred"],
                        "regex_parse": parse_answer(r["completion"])[1],
                        "extracted": extracted,
                        "extracted_raw": o,
                    }
                )
            print(
                f"{model_name.split('/')[-1]} {min(start + 16, len(group))}/{len(group)}",
                flush=True,
            )
        del model
        torch.cuda.empty_cache()
    with out_path.open("w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row) + "\n")
    agree = sum(r["extracted"] == r["regex_pred"] for r in results)
    flips_up = sum(r["extracted"] == r["gold"] and r["regex_pred"] != r["gold"] for r in results)
    flips_down = sum(r["extracted"] != r["gold"] and r["regex_pred"] == r["gold"] for r in results)
    print(
        f"agree {agree}/{len(results)}; extraction fixes {flips_up}, extraction breaks {flips_down}"
    )
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
