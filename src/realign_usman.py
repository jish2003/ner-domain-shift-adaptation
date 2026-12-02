"""Re-convert saved Qwen raw outputs with case-insensitive matching (no GPU needed). Usman.

Originals are untouched. For each results/usman/qwen/<run>/ this writes
  predictions_<domain>_test_ci.jsonl   (evaluator format)
  metrics_ci.json                      (invalid/unaligned counts + quick exact-span F1, case-insensitive)
and prints original vs case-insensitive side by side.
Rule: tokens and the model's raw text are both lowercased before the normal aligner runs.
"""
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from llm_align_usman import convert
from qwen_generate_usman import quick_f1


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]


gold_by_dom = {}
print(f"{'run':32} {'F1 orig':>8} {'F1 ci':>7} {'unal orig':>9} {'unal ci':>8}")
for d in sorted(glob.glob("results/usman/qwen/*_qwen_*/")):
    if not Path(d, "metrics.json").exists() or d.rstrip("/").endswith("_mock"):
        continue
    dom = Path(d).name.split("_")[0]
    if dom not in gold_by_dom:
        gold_by_dom[dom] = {r["id"]: r for r in load(f"data/processed/{dom}/test.jsonl")}
    preds = load(d + f"predictions_{dom}_test.jsonl")
    raws = {r["id"]: r["raw"] for r in load(d + "raw_outputs.jsonl")}
    new, status, gold_rows = [], [], []
    for p in preds:
        tags, st = convert([t.lower() for t in p["tokens"]], raws[p["id"]].lower())
        new.append({"id": p["id"], "tokens": p["tokens"], "pred_tags": tags})
        status.append(st)
        gold_rows.append(gold_by_dom[dom][p["id"]])
    with open(d + f"predictions_{dom}_test_ci.jsonl", "w") as f:
        for r in new:
            f.write(json.dumps(r) + "\n")
    orig = json.load(open(d + "metrics.json"))
    q = quick_f1(gold_rows, [r["pred_tags"] for r in new])
    m = {"invalid_json": status.count("invalid_json"), "unaligned": status.count("unaligned"),
         "sentences": len(new), "quick_exact_span": q, "rule": "case-insensitive"}
    Path(d, "metrics_ci.json").write_text(json.dumps(m, indent=2))
    print(f"{Path(d).name:32} {orig['quick_exact_span']['f1']:8.4f} {q['f1']:7.4f} "
          f"{orig['unaligned']:>9} {m['unaligned']:>8}")
