"""Task 3: run Qwen on one (domain, prompt kind, seed) and write predictions. Usman.

  python src/qwen_generate_usman.py --domain fin --kind zeroshot
  python src/qwen_generate_usman.py --domain bc5cdr --kind demos10 --seed 43
  python src/qwen_generate_usman.py --domain fin --kind zeroshot --mock --n 20   # no GPU / no model

Output dir: results/usman/qwen/{domain}_qwen_{kind}_{seed}/
  predictions_{domain}_test.jsonl   {"id","tokens","pred_tags"}  (evaluator format, only these 3 fields)
  raw_outputs.jsonl                 raw model text + status (ok / unaligned / invalid_json)
  metrics.json                      counts, invalid rates, latency, GPU-hours, model revision, quick exact-span F1
BC5CDR uses a fixed random sample of 1000 test sentences (written to results/usman/qwen/bc5cdr_test_sample1000.jsonl,
use that file as --gold for the evaluator). FIN uses the full 305-sentence test set.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from llm_align_usman import convert, gold_entities
from llm_prompts_usman import PROMPT_KINDS, build_messages

SAMPLE_N, SAMPLE_SEED = 1000, 0


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def get_test_rows(domain, out_root):
    rows = load_jsonl(f"data/processed/{domain}/test.jsonl")
    if domain == "bc5cdr" and len(rows) > SAMPLE_N:
        idx = sorted(random.Random(SAMPLE_SEED).sample(range(len(rows)), SAMPLE_N))
        rows = [rows[i] for i in idx]
        gold_path = Path(out_root) / "bc5cdr_test_sample1000.jsonl"
        if not gold_path.exists():
            gold_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows


def spans(tags):
    out, start = set(), None
    for i, t in enumerate(list(tags) + ["O"]):
        if t == "B-ENTITY" or t == "O":
            if start is not None:
                out.add((start, i)); start = None
            if t == "B-ENTITY":
                start = i
    return out


def quick_f1(gold_rows, pred_tags):
    tp = fp = fn = 0
    for r, p in zip(gold_rows, pred_tags):
        g, s = spans(r["span_tags"]), spans(p)
        tp += len(g & s); fp += len(s - g); fn += len(g - s)
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": pr, "recall": rc, "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0}


def mock_generate(rows):
    outs = []
    for i, r in enumerate(rows):
        if i % 7 == 3:
            outs.append("Sorry, I cannot do that")
        elif i % 11 == 5:
            outs.append(json.dumps(gold_entities(r["tokens"], r["span_tags"]) + ["zzzz-not-in-sentence"]))
        else:
            outs.append(json.dumps(gold_entities(r["tokens"], r["span_tags"])))
    return outs


def hf_generate(prompts, args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    load_s = time.perf_counter() - t0

    texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
             for m in prompts]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))   # similar lengths together
    outs = [None] * len(texts)
    torch.cuda.synchronize(); t1 = time.perf_counter()
    for b in range(0, len(order), args.batch_size):
        idx = order[b:b + args.batch_size]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True).to("cuda")
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        for i, g in zip(idx, gen):
            outs[i] = tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"  batch {b // args.batch_size + 1}/{-(-len(order) // args.batch_size)}", flush=True)
    torch.cuda.synchronize()
    return outs, load_s, time.perf_counter() - t1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--domain", required=True, choices=["bc5cdr", "fin"])
    p.add_argument("--kind", required=True, choices=PROMPT_KINDS)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--revision", default=None, help="pin the exact HF commit hash")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--n", type=int, default=None, help="smoke test: only first N sentences")
    p.add_argument("--out-root", default="results/usman/qwen")
    p.add_argument("--mock", action="store_true")
    args = p.parse_args()

    out = Path(args.out_root) / f"{args.domain}_qwen_{args.kind}_{args.seed}{'_mock' if args.mock else ''}"
    if (out / "metrics.json").exists():
        print("skip, already done:", out); return
    out.mkdir(parents=True, exist_ok=True)

    rows = get_test_rows(args.domain, args.out_root)
    if args.n:
        rows = rows[:args.n]
    prompts = [build_messages(args.domain, args.kind, r["tokens"], args.seed) for r in rows]
    print(f"{args.domain} / {args.kind} / seed {args.seed}: {len(rows)} sentences")

    if args.mock:
        raws, load_s, gen_s = mock_generate(rows), 0.0, 0.0
    else:
        raws, load_s, gen_s = hf_generate(prompts, args)

    preds, status = [], []
    for r, raw in zip(rows, raws):
        tags, st = convert(r["tokens"], raw)
        preds.append(tags); status.append(st)

    with open(out / f"predictions_{args.domain}_test.jsonl", "w") as f:
        for r, tags in zip(rows, preds):
            f.write(json.dumps({"id": r["id"], "tokens": r["tokens"], "pred_tags": tags}) + "\n")
    with open(out / "raw_outputs.jsonl", "w") as f:
        for r, raw, st in zip(rows, raws, status):
            f.write(json.dumps({"id": r["id"], "raw": raw, "status": st}, ensure_ascii=False) + "\n")

    n = len(rows)
    n_json = status.count("invalid_json"); n_unal = status.count("unaligned")
    metrics = {
        "domain": args.domain, "prompt": args.kind, "seed": args.seed, "sentences": n,
        "model": args.model, "revision": args.revision, "mock": args.mock,
        "invalid_json": n_json, "unaligned": n_unal,
        "invalid_rate_json": n_json / n, "invalid_rate_total": (n_json + n_unal) / n,
        "load_seconds": load_s, "generation_seconds": gen_s,
        "latency_per_sentence_s": gen_s / n,
        "gpu_hours": (load_s + gen_s) / 3600,
        "quick_exact_span": quick_f1(rows, preds),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
