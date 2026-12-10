"""Qwen with GPT-NER-style inline output (addresses: "JSON is a weaker format").

Same model, revision, test rows, demonstrations, guideline and decoding as Task 3
(src/qwen_generate_usman.py); only the output format changes. The model rewrites
the sentence and marks each entity as @@entity## (Wang et al., GPT-NER).

  python src/qwen_inline_kaimal.py --domain fin --kind zeroshot
  python src/qwen_inline_kaimal.py --domain fin --kind demos10 --seed 43
  python src/qwen_inline_kaimal.py --domain fin --kind zeroshot --mock --n 20   # no GPU

Output: results/kaimal/qwen_inline/{domain}_inline_{kind}_{seed}/
  predictions_{domain}_test.jsonl  raw_outputs.jsonl  metrics.json
Status per sentence: ok (exact copy, positional tags) | fallback (text changed,
marked strings aligned by string match, as in Task 3) | invalid (no usable output).
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from llm_align_usman import align  # noqa: E402
from llm_prompts_usman import PROMPT_KINDS, load_jsonl  # noqa: E402
from qwen_generate_usman import get_test_rows, hf_generate, quick_f1  # noqa: E402

LABEL_NAMES = {"bc5cdr": "chemical, disease",
               "fin": "person, organization, location, miscellaneous"}
SYSTEM = (
    "You are an expert annotator for named entity recognition. You are given one sentence. "
    "Rewrite the sentence exactly as given, token for token, but surround every entity mention "
    "with @@ and ##, for example: @@Columbus## is a city . Do not change, add or remove any other "
    "text. If there are no entities, copy the sentence unchanged. Output only the rewritten sentence."
)


def mark(tokens, tags):
    out, i = [], 0
    while i < len(tokens):
        if tags[i] == "B-ENTITY":
            j = i + 1
            while j < len(tokens) and tags[j] == "I-ENTITY":
                j += 1
            out.append("@@" + " ".join(tokens[i:j]) + "##")
            i = j
        else:
            out.append(tokens[i]); i += 1
    return " ".join(out)


def build_messages(domain, kind, tokens, seed, root="."):
    sys_text = SYSTEM + f"\n\nEntity types to extract: {LABEL_NAMES[domain]}."
    if kind == "guideline":
        sys_text += "\n\nAnnotation guideline:\n" + (
            Path(root) / "docs" / f"qwen_guideline_{domain}_usman.txt").read_text().strip()
    msgs = [{"role": "system", "content": sys_text}]
    if kind.startswith("demos"):
        demos = load_jsonl(Path(root) / "results/usman/subsets" / f"{domain}_train_{kind[5:]}_{seed}.jsonl")
        for d in demos:
            msgs.append({"role": "user", "content": "Sentence: " + " ".join(d["tokens"])})
            msgs.append({"role": "assistant", "content": mark(d["tokens"], d["span_tags"])})
    msgs.append({"role": "user", "content": "Sentence: " + " ".join(tokens)})
    return msgs


def convert(tokens, raw):
    """Inline text -> (BIO tags, status)."""
    if raw is None:
        return ["O"] * len(tokens), "invalid"
    t = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip().splitlines()
    t = t[0] if t else ""
    if t.lower().startswith("sentence:"):
        t = t[9:].strip()
    # Positional: strip markers; if the remaining text equals the input, tag by position.
    flat_in = "".join(re.sub(r"\s+", "", x) for x in tokens)
    starts, ends, pos = {}, {}, 0
    for i, tok in enumerate(tokens):
        starts[pos] = i; pos += len(re.sub(r"\s+", "", tok)); ends[pos] = i
    chars, marks, k, open_at = [], [], 0, None
    s = re.sub(r"\s+", "", t)
    while k < len(s):
        if s.startswith("@@", k):
            open_at = len(chars); k += 2
        elif s.startswith("##", k) and open_at is not None:
            marks.append((open_at, len(chars))); open_at = None; k += 2
        else:
            chars.append(s[k]); k += 1
    if "".join(chars) == flat_in:
        tags = ["O"] * len(tokens)
        for a, b in marks:
            if a in starts and b in ends and b > a:
                i, j = starts[a], ends[b]
                if all(x == "O" for x in tags[i:j + 1]):
                    tags[i] = "B-ENTITY"
                    for m in range(i + 1, j + 1):
                        tags[m] = "I-ENTITY"
        return tags, "ok"
    # Fallback: model altered the text; align the marked strings like Task 3 does.
    ents = re.findall(r"@@(.+?)##", t)
    if not ents:  # text changed and nothing usable marked (e.g. a refusal)
        return ["O"] * len(tokens), "invalid"
    tags, _ = align(tokens, ents)
    return tags, "fallback"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--domain", required=True, choices=["bc5cdr", "fin"])
    p.add_argument("--kind", required=True, choices=PROMPT_KINDS)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--revision", default=None)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--out-root", default="results/kaimal/qwen_inline")
    p.add_argument("--mock", action="store_true")
    args = p.parse_args()

    out = Path(args.out_root) / f"{args.domain}_inline_{args.kind}_{args.seed}{'_mock' if args.mock else ''}"
    if (out / "metrics.json").exists():
        print("skip, already done:", out); return
    out.mkdir(parents=True, exist_ok=True)
    # Same sentences as Task 3 (BC5CDR: the fixed 1,000-sentence sample).
    rows = get_test_rows(args.domain, "results/usman/qwen")
    if args.n:
        rows = rows[:args.n]
    prompts = [build_messages(args.domain, args.kind, r["tokens"], args.seed) for r in rows]
    print(f"{args.domain} / {args.kind} / seed {args.seed}: {len(rows)} sentences", flush=True)

    if args.mock:
        raws = [mark(r["tokens"], r["span_tags"]) for r in rows]
        load_s = gen_s = 0.0
    else:
        raws, load_s, gen_s = hf_generate(prompts, args)

    preds, status = zip(*[convert(r["tokens"], raw) for r, raw in zip(rows, raws)])
    with open(out / f"predictions_{args.domain}_test.jsonl", "w") as f:
        for r, tags in zip(rows, preds):
            f.write(json.dumps({"id": r["id"], "tokens": r["tokens"], "pred_tags": list(tags)}) + "\n")
    with open(out / "raw_outputs.jsonl", "w") as f:
        for r, raw, st in zip(rows, raws, status):
            f.write(json.dumps({"id": r["id"], "raw": raw, "status": st}, ensure_ascii=False) + "\n")
    n = len(rows)
    metrics = {
        "domain": args.domain, "prompt": args.kind, "format": "inline @@##", "seed": args.seed,
        "sentences": n, "model": args.model, "revision": args.revision, "mock": args.mock,
        "ok": status.count("ok"), "fallback": status.count("fallback"), "invalid": status.count("invalid"),
        "invalid_rate": status.count("invalid") / n,
        "load_seconds": load_s, "generation_seconds": gen_s, "gpu_hours": (load_s + gen_s) / 3600,
        "quick_exact_span": quick_f1(rows, list(preds)),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
