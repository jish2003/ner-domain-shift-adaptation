"""Does the FIN guideline rule generalize to role words it does not name?

Same model, prompt and JSON format as Task 3's "guideline" run; only the example
role words in the guideline sentence change:
  full        : "... such as Borrower, Lender and Bank."      (original)
  no_lender   : "... such as Borrower and Bank."              (Lender held out, 64 gold spans)
  no_borrower : "... such as Lender and Bank."                (Borrower held out, 131 gold spans)
  no_examples : rule stated, no role word named
If recall on a held-out word stays near the 'full' run, the model learned the rule,
not the listed words. Output: results/kaimal/guideline_holdout/fin_{variant}/
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from llm_prompts_usman import SYSTEM, LABEL_NAMES, user_text  # noqa: E402
from qwen_generate_usman import convert, get_test_rows, hf_generate, quick_f1  # noqa: E402

ORIG = "such as Borrower, Lender and Bank."
VARIANTS = {
    "full": ORIG,
    "no_lender": "such as Borrower and Bank.",
    "no_borrower": "such as Lender and Bank.",
    "no_examples": "",
}


def guideline(variant):
    g = Path("docs/qwen_guideline_fin_usman.txt").read_text().strip()
    assert ORIG in g
    new = VARIANTS[variant]
    if not new:  # drop the example clause entirely
        g = g.replace(" even though these are ordinary words, " + ORIG, " even though these are ordinary words.")
        assert "Borrower" not in g and "Lender" not in g
    else:
        g = g.replace(ORIG, new)
    return g


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True, choices=list(VARIANTS))
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--revision", default=None)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--print-only", action="store_true")
    args = p.parse_args()

    sys_text = SYSTEM + f"\n\nEntity types to extract: {LABEL_NAMES['fin']}." + \
        "\n\nAnnotation guideline:\n" + guideline(args.variant)
    if args.print_only:
        print(sys_text); return
    out = Path("results/kaimal/guideline_holdout") / f"fin_{args.variant}"
    if (out / "metrics.json").exists():
        print("skip, already done:", out); return
    out.mkdir(parents=True, exist_ok=True)
    rows = get_test_rows("fin", "results/usman/qwen")[:args.n]
    prompts = [[{"role": "system", "content": sys_text},
                {"role": "user", "content": user_text(r["tokens"])}] for r in rows]
    raws, load_s, gen_s = hf_generate(prompts, args)
    preds, status = zip(*[convert(r["tokens"], raw) for r, raw in zip(rows, raws)])
    with open(out / "predictions_fin_test.jsonl", "w") as f:
        for r, t in zip(rows, preds):
            f.write(json.dumps({"id": r["id"], "tokens": r["tokens"], "pred_tags": list(t)}) + "\n")
    with open(out / "raw_outputs.jsonl", "w") as f:
        for r, raw, st in zip(rows, raws, status):
            f.write(json.dumps({"id": r["id"], "raw": raw, "status": st}, ensure_ascii=False) + "\n")
    m = {"variant": args.variant, "guideline": guideline(args.variant), "sentences": len(rows),
         "revision": args.revision, "status_counts": {s: status.count(s) for s in set(status)},
         "gpu_hours": (load_s + gen_s) / 3600, "quick_exact_span": quick_f1(rows, list(preds))}
    (out / "metrics.json").write_text(json.dumps(m, indent=2))
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
