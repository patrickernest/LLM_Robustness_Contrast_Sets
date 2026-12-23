"""Greedy evaluation of cached instruction models on the contrast set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from contrast import load_jsonl
from parsing import parse_answer

PROMPTS = {
    "direct": (
        "Solve this problem.\n\n{problem}\n\n"
        "End your answer with a line exactly like: Final: <integer>"
    ),
    "cot": (
        "Solve this problem step by step.\n\n{problem}\n\n"
        "End your answer with a line exactly like: Final: <integer>"
    ),
    "ignore": (
        "Solve this problem. Use only the information needed to answer the question, "
        "and ignore unrelated details.\n\n{problem}\n\n"
        "End your answer with a line exactly like: Final: <integer>"
    ),
    # A second step-by-step wording (Kojima et al.'s original trigger), used only as a check
    # that the chain-of-thought results do not hinge on one phrasing.
    "cot2": (
        "{problem}\n\nLet's think step by step. "
        "End your answer with a line exactly like: Final: <integer>"
    ),
    # A second direct wording, used only as a check that the direct results do not hinge
    # on one phrasing.
    "direct2": (
        "{problem}\n\nWhat is the answer? Give just the number. "
        "End your answer with a line exactly like: Final: <integer>"
    ),
}

MAX_NEW_TOKENS = {"direct": 192, "cot": 256, "ignore": 192, "cot2": 256, "direct2": 192}


def load_done(path: Path) -> set[tuple[str, str, str]]:
    done = set()
    if not path.exists():
        return done
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            done.add((row["model"], row["prompt"], row["item_id"]))
    return done


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--prompts", nargs="+", default=["direct", "cot", "ignore"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--limit", type=int, default=0, help="If >0, evaluate only this many items."
    )
    parser.add_argument(
        "--conditions", nargs="+", default=None, help="Only evaluate these conditions."
    )
    parser.add_argument("--data", type=Path, default=root / "data" / "contrast.jsonl")
    parser.add_argument("--out", type=Path, default=root / "results" / "generations.jsonl")
    args = parser.parse_args()

    unknown = [name for name in args.prompts if name not in PROMPTS]
    if unknown:
        raise SystemExit(f"unknown prompts: {unknown}")

    items = load_jsonl(args.data)
    if args.conditions:
        items = [it for it in items if it["condition"] in args.conditions]
    if args.limit:
        items = items[: args.limit]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(args.out)
    work = []
    for prompt_name in args.prompts:
        for item in items:
            key = (args.model, prompt_name, item["id"])
            if key not in done:
                work.append((item, prompt_name))
    print(f"{len(work)} generations queued, {len(done)} already stored")
    if not work:
        return

    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=dtype, local_files_only=True
        )
    except OSError:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    model.to("cuda")
    model.eval()
    for flag in ("temperature", "top_p", "top_k"):
        if hasattr(model.generation_config, flag):
            setattr(model.generation_config, flag, None)

    def render(item: dict, prompt_name: str) -> str:
        user = PROMPTS[prompt_name].format(problem=item["problem"])
        messages = [{"role": "user", "content": user}]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    batches = []
    for prompt_name in args.prompts:
        group = [pair for pair in work if pair[1] == prompt_name]
        for start in range(0, len(group), args.batch_size):
            batches.append(group[start : start + args.batch_size])

    with args.out.open("a", encoding="utf-8") as sink:
        finished = 0
        for batch in batches:
            max_new = MAX_NEW_TOKENS[batch[0][1]]
            texts = [render(item, prompt_name) for item, prompt_name in batch]
            encoded = tokenizer(texts, return_tensors="pt", padding=True)
            encoded = {k: v.to(model.device) for k, v in encoded.items()}
            prompt_width = encoded["input_ids"].shape[1]
            with torch.inference_mode():
                generated = model.generate(
                    **encoded,
                    max_new_tokens=max_new,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            new_tokens = generated[:, prompt_width:]
            decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            # Generated length without padding; a reply that reaches the cap was cut off.
            lengths = (new_tokens != tokenizer.pad_token_id).sum(dim=1).tolist()
            # eos_token_id can be an int or a list (Qwen uses a list), so flatten before building
            # the set.
            candidates = [
                tokenizer.pad_token_id,
                tokenizer.eos_token_id,
                model.generation_config.eos_token_id,
            ]
            stop_ids = {
                i for s in candidates for i in (s if isinstance(s, list) else [s]) if i is not None
            }
            cut = [int(row[-1]) not in stop_ids for row in new_tokens.tolist()]
            for (item, prompt_name), completion, n_new, was_cut in zip(
                batch, decoded, lengths, cut
            ):
                pred, how = parse_answer(completion)
                row = {
                    "model": args.model,
                    "prompt": prompt_name,
                    "item_id": item["id"],
                    "base_id": item["base_id"],
                    "family": item["family"],
                    "condition": item["condition"],
                    "edit_class": item["edit_class"],
                    "gold": item["gold"],
                    "pred": pred,
                    "parse": how,
                    "correct": pred == item["gold"],
                    "completion": completion,
                    "n_new_tokens": n_new,
                    "hit_cap": was_cut,
                    "slots": item["slots"],
                }
                sink.write(json.dumps(row, ensure_ascii=True) + "\n")
            sink.flush()
            finished += len(batch)
            print(f"{finished}/{len(work)} {batch[0][1]}", flush=True)


if __name__ == "__main__":
    main()
