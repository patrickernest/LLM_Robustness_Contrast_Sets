"""Sampled (non-greedy) answers for a subset of conditions, to check that results are not an
artifact of greedy decoding.

Each item gets K answers drawn at temperature T with nucleus sampling, with a fixed torch seed.
Rows go to results/samples.jsonl (one row per answer, with a `sample` index); items already
stored for a model and prompt are skipped, so a run can be resumed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from contrast import load_jsonl
from parsing import parse_answer
from run_eval import MAX_NEW_TOKENS, PROMPTS

ROOT = Path(__file__).resolve().parent
DEFAULT_CONDITIONS = ["original", "noop", "question_target", "irrelevant_number"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts", nargs="+", default=["direct", "cot"])
    parser.add_argument("--conditions", nargs="+", default=DEFAULT_CONDITIONS)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=388)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "contrast.jsonl")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "samples.jsonl")
    args = parser.parse_args()

    items = [it for it in load_jsonl(args.data) if it["condition"] in args.conditions]
    done = set()
    if args.out.exists():
        for line in args.out.open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                done.add((r["model"], r["prompt"], r["item_id"]))
    work = [(it, p) for p in args.prompts for it in items if (args.model, p, it["id"]) not in done]
    print(f"{len(work)} items x {args.k} samples queued", flush=True)
    if not work:
        return

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = (
        AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, local_files_only=True)
        .to("cuda")
        .eval()
    )
    torch.manual_seed(args.seed)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    finished = 0
    with args.out.open("a", encoding="utf-8") as sink:
        for prompt_name in args.prompts:
            group = [w for w in work if w[1] == prompt_name]
            for start in range(0, len(group), args.batch_size):
                batch = group[start : start + args.batch_size]
                texts = [
                    tok.apply_chat_template(
                        [
                            {
                                "role": "user",
                                "content": PROMPTS[prompt_name].format(problem=it["problem"]),
                            }
                        ],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    for it, _ in batch
                ]
                enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
                with torch.inference_mode():
                    gen = model.generate(
                        **enc,
                        do_sample=True,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        top_k=0,
                        num_return_sequences=args.k,
                        max_new_tokens=MAX_NEW_TOKENS[prompt_name],
                        pad_token_id=tok.pad_token_id,
                    )
                outs = tok.batch_decode(
                    gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True
                )
                for i, (it, _) in enumerate(batch):
                    for s in range(args.k):
                        completion = outs[i * args.k + s]
                        pred, how = parse_answer(completion)
                        row = {
                            "model": args.model,
                            "prompt": prompt_name,
                            "item_id": it["id"],
                            "base_id": it["base_id"],
                            "family": it["family"],
                            "condition": it["condition"],
                            "sample": s,
                            "temperature": args.temperature,
                            "gold": it["gold"],
                            "pred": pred,
                            "parse": how,
                            "correct": pred == it["gold"],
                            "completion": completion,
                            "slots": it["slots"],
                        }
                        sink.write(json.dumps(row, ensure_ascii=True) + "\n")
                sink.flush()
                finished += len(batch)
                print(f"{finished}/{len(work)} {prompt_name}", flush=True)


if __name__ == "__main__":
    main()
