"""LoRA fine-tuning of Qwen3-8B on k target sentences (professor: "want to see Qwen fine-tuning").

Same model revision, test rows, subsets (results/usman/subsets/{domain}_train_{k}_{seed}.jsonl),
zero-shot system prompt, JSON output format and converter as Task 3. So "Qwen LoRA-10"
is directly comparable to "Qwen 10-demo" (same 10 sentences, used as weights instead of context).

LoRA is implemented here (no peft in the shared env): rank 16, alpha 32, dropout 0.05 on
q/k/v/o/gate/up/down projections; base weights frozen in bf16; loss only on the answer.
Epochs scale with k so every run sees ~200-400 sentence passes: k=10 -> 20, k=25 -> 10, k=100 -> 4.
After training the adapters are merged and the test set is decoded greedily.

  python src/qwen_lora_kaimal.py --domain fin --k 10 --seed 42
Output: results/kaimal/qwen_lora/{domain}_lora{k}_{seed}/  predictions, raw_outputs, metrics, train_log
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from llm_prompts_usman import build_messages, gold_entities, load_jsonl  # noqa: E402
from qwen_generate_usman import convert, get_test_rows, quick_f1  # noqa: E402

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
EPOCHS = {10: 20, 25: 10, 50: 6, 100: 4}


class LoRALinear(nn.Module):
    def __init__(self, base, r=16, alpha=32, dropout=0.05):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        y = self.base(x)
        z = self.drop(x).to(torch.float32) @ self.A.T @ self.B.T
        return y + (self.scale * z).to(y.dtype)

    def merged(self):
        with torch.no_grad():
            self.base.weight += (self.scale * self.B @ self.A).to(self.base.weight.dtype)
        return self.base


def swap(model, fn):
    for name, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            new = fn(child_name, child)
            if new is not None:
                setattr(mod, child_name, new)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--domain", required=True, choices=["bc5cdr", "fin"])
    p.add_argument("--k", type=int, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--revision", default=None)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--n", type=int, default=None, help="smoke test: first N test sentences")
    p.add_argument("--out-root", default="results/kaimal/qwen_lora")
    p.add_argument("--source-n", type=int, default=0,
                   help="first train 1 epoch on this many CoNLL sentences (fairness control)")
    args = p.parse_args()

    out = Path(args.out_root) / (f"{args.domain}_lora{args.k}_{args.seed}" + (f"_conll{args.source_n}" if args.source_n else ""))
    if (out / "metrics.json").exists():
        print("skip, already done:", out); return
    out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed); torch.manual_seed(args.seed)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision,
                                                 torch_dtype=torch.bfloat16, device_map="cuda")
    for prm in model.parameters():
        prm.requires_grad_(False)
    swap(model, lambda n, c: LoRALinear(c) if n in TARGETS and isinstance(c, nn.Linear) else None)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False
    params = [q for q in model.parameters() if q.requires_grad]
    print(f"trainable params: {sum(q.numel() for q in params):,}", flush=True)

    # Training examples: zero-shot prompt -> gold JSON answer; loss on answer tokens only.
    def encode(rows, domain):
        ex = []
        for d in rows:
            msgs = build_messages(domain, "zeroshot", d["tokens"])
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            answer = json.dumps(gold_entities(d["tokens"], d["span_tags"]), ensure_ascii=False) + tok.eos_token
            pi, ai = tok(prompt, add_special_tokens=False).input_ids, tok(answer, add_special_tokens=False).input_ids
            ex.append((torch.tensor(pi + ai), torch.tensor([-100] * len(pi) + ai)))
        return ex

    def train_stage(examples, epochs, name):
        """Fresh optimizer + warmup/linear-decay schedule per stage."""
        total = math.ceil(len(examples) * epochs / args.grad_accum)
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / max(1, total // 10)) * max(0.0, (total - s) / total))
        model.train(); out_log = []
        for ep in range(epochs):
            random.shuffle(examples); losses = []
            for i, (ids, lab) in enumerate(examples):
                loss = model(input_ids=ids[None].cuda(), labels=lab[None].cuda()).loss / args.grad_accum
                loss.backward(); losses.append(loss.item() * args.grad_accum)
                if (i + 1) % args.grad_accum == 0 or i + 1 == len(examples):
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step(); sched.step(); opt.zero_grad()
                if name == "source" and (i + 1) % 250 == 0:
                    print(f"  source {i + 1}/{len(examples)} loss {sum(losses[-250:]) / 250:.4f}", flush=True)
            out_log.append({"stage": name, "epoch": ep + 1, "loss": sum(losses) / len(losses)})
            print(f"{name} epoch {ep + 1}/{epochs} loss {out_log[-1]['loss']:.4f}", flush=True)
        return out_log

    log, t1 = [], time.perf_counter()
    if args.source_n:
        # Control: news (CoNLL) stage first, like RoBERTa's source model. Same prompt/label
        # names as FIN (person, organization, location, miscellaneous), 1 epoch, fixed sample.
        src = load_jsonl(Path("data/processed/conll2003/train.jsonl"))
        random.Random(0).shuffle(src)
        log += train_stage(encode(src[:args.source_n], "fin"), 1, "source")
    train = load_jsonl(Path("results/usman/subsets") / f"{args.domain}_train_{args.k}_{args.seed}.jsonl")
    epochs = args.epochs or EPOCHS.get(args.k, max(3, 200 // args.k))
    log += train_stage(encode(train, args.domain), epochs, "target")
    train_s = time.perf_counter() - t1

    # Merge adapters and decode the test set exactly like Task 3's hf_generate.
    swap(model, lambda n, c: c.merged() if isinstance(c, LoRALinear) else None)
    model.eval(); model.config.use_cache = True
    rows = get_test_rows(args.domain, "results/usman/qwen")[:args.n]
    texts = [tok.apply_chat_template(build_messages(args.domain, "zeroshot", r["tokens"]), tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False) for r in rows]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    raws, t2 = [None] * len(texts), time.perf_counter()
    for b in range(0, len(order), args.batch_size):
        idx = order[b:b + args.batch_size]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True).to("cuda")
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        for i, g in zip(idx, gen):
            raws[i] = tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True)
    gen_s = time.perf_counter() - t2

    preds, status = zip(*[convert(r["tokens"], raw) for r, raw in zip(rows, raws)])
    with open(out / f"predictions_{args.domain}_test.jsonl", "w") as f:
        for r, t in zip(rows, preds):
            f.write(json.dumps({"id": r["id"], "tokens": r["tokens"], "pred_tags": list(t)}) + "\n")
    with open(out / "raw_outputs.jsonl", "w") as f:
        for r, raw, st in zip(rows, raws, status):
            f.write(json.dumps({"id": r["id"], "raw": raw, "status": st}, ensure_ascii=False) + "\n")
    m = {"domain": args.domain, "k": args.k, "seed": args.seed, "source_n": args.source_n, "epochs": epochs, "lr": args.lr,
         "lora": {"r": 16, "alpha": 32, "dropout": 0.05, "targets": TARGETS}, "revision": args.revision,
         "sentences": len(rows), "status_counts": {s: status.count(s) for s in set(status)},
         "train_seconds": train_s, "generation_seconds": gen_s,
         "gpu_hours": (time.perf_counter() - t0) / 3600, "train_log": log,
         "quick_exact_span": quick_f1(rows, list(preds))}
    (out / "metrics.json").write_text(json.dumps(m, indent=2))
    print(json.dumps(m, indent=2), flush=True)


if __name__ == "__main__":
    main()
