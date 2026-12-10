"""Rule ablation on FIN and bootstrap confidence intervals.

1. Rule ablation (FIN): drop contract-role spans (Borrower, Lender, Bank, ...)
   from BOTH gold and predictions, then rescore. The F1 change measures how much
   of the gap comes from that one annotation convention, without any error labels.
2. Bootstrap: 95% CIs over test sentences for the mean F1 across seeds, plus
   paired CIs for key differences.

Reads existing prediction files only. Writes results/kaimal/rule_ablation/.
Scoring = strict exact span with BIO repair (spans() from evaluate_shamsheer).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from evaluate_shamsheer import spans  # noqa: E402

OUT = ROOT / "results/kaimal/rule_ablation"
ROLES = {"borrower", "borrowers", "lender", "lenders", "bank", "banks"}
SEEDS = (42, 43, 44)
N_BOOT = 2000
R = ROOT / "results"


def runs(d):
    """name -> list of prediction files (one per seed)."""
    return {
        "RoBERTa source-only": [R / f"moyn/news_sourceonly_full_{s}/predictions_{d}_test.jsonl" for s in SEEDS],
        "RoBERTa 10-shot": [R / f"usman/{d}_fewshot_10_{s}/predictions_{d}_test_bio.jsonl" for s in SEEDS],
        "RoBERTa 25-shot": [R / f"usman/{d}_fewshot_25_{s}/predictions_{d}_test_bio.jsonl" for s in SEEDS],
        "RoBERTa 100-shot": [R / f"usman/{d}_fewshot_100_{s}/predictions_{d}_test_bio.jsonl" for s in SEEDS],
        "RoBERTa 100-shot (seed 42)": [R / f"usman/{d}_fewshot_100_42/predictions_{d}_test_bio.jsonl"],
        **{f"RoBERTa-noCoNLL {k}-shot": [R / f"kaimal/roberta_noinit/{d}_fewshot_{k}_{s}/predictions_{d}_test.jsonl" for s in SEEDS]
           for k in (10, 25, 100)},
        **{f"Qwen LoRA-CoNLL {k}": [R / f"kaimal/qwen_lora/{d}_lora{k}_{s}_conll2000/predictions_{d}_test.jsonl" for s in SEEDS]
           for k in (10, 25, 100)},
        "GLiNER zero-shot": [R / f"moyn/gliner/zeroshot_{d}/predictions_{d}_test.jsonl"],
        "GLiNER 10-shot": [R / f"moyn/gliner/{d}_10_{s}/predictions_{d}_test.jsonl" for s in SEEDS],
        "Qwen zero-shot": [R / f"usman/qwen/{d}_qwen_zeroshot_42/predictions_{d}_test.jsonl"],
        "Qwen guideline": [R / f"usman/qwen/{d}_qwen_guideline_42/predictions_{d}_test.jsonl"],
        "Qwen 10-demo": [R / f"usman/qwen/{d}_qwen_demos10_{s}/predictions_{d}_test.jsonl" for s in SEEDS],
        "Qwen 25-demo": [R / f"usman/qwen/{d}_qwen_demos25_{s}/predictions_{d}_test.jsonl" for s in SEEDS],
        "Qwen-inline zero-shot": [R / f"kaimal/qwen_inline/{d}_inline_zeroshot_42/predictions_{d}_test.jsonl"],
        "Qwen-inline guideline": [R / f"kaimal/qwen_inline/{d}_inline_guideline_42/predictions_{d}_test.jsonl"],
        "Qwen-inline 10-demo": [R / f"kaimal/qwen_inline/{d}_inline_demos10_{s}/predictions_{d}_test.jsonl" for s in SEEDS],
        "Qwen LoRA-10": [R / f"kaimal/qwen_lora/{d}_lora10_{s}/predictions_{d}_test.jsonl" for s in SEEDS],
        "Qwen LoRA-25": [R / f"kaimal/qwen_lora/{d}_lora25_{s}/predictions_{d}_test.jsonl" for s in SEEDS],
        "Qwen LoRA-100 (1 seed)": [R / f"kaimal/qwen_lora/{d}_lora100_42/predictions_{d}_test.jsonl"],
        **{f"Qwen guideline-{v}": [R / f"kaimal/guideline_holdout/{d}_{v}/predictions_{d}_test.jsonl"]
           for v in ("full", "no_lender", "no_borrower", "no_examples")},
    }


def read(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def is_role(tokens, s, e):
    return all(t.lower() in ROLES for t in tokens[s:e])


def counts(gold_rows, pred_path, ids, ablate):
    """Per-sentence (tp, fp, fn) arrays aligned to ids."""
    pred = {r["id"]: r for r in read(pred_path)}
    out = np.zeros((len(ids), 3))
    for i, sid in enumerate(ids):
        g = gold_rows[sid]
        toks = g["tokens"]
        gs, _ = spans(g["span_tags"], repair=True)
        p = pred.get(sid)
        ps = spans(p["pred_tags"], repair=True)[0] if p and len(p["pred_tags"]) == len(toks) else set()
        if ablate:
            gs = {x for x in gs if not is_role(toks, x[1], x[2])}
            ps = {x for x in ps if not is_role(toks, x[1], x[2])}
        tp = len(gs & ps)
        out[i] = (tp, len(ps) - tp, len(gs) - tp)
    return out


def f1(c):
    tp, fp, fn = c[..., 0], c[..., 1], c[..., 2]
    d = 2 * tp + fp + fn
    return np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0)


def analyse(d, ablate, rng_seed=0):
    gold = {r["id"]: r for r in read(ROOT / f"data/processed/{d}/test.jsonl")}
    table = {}
    for name, files in runs(d).items():
        files = [f for f in files if f.exists()]
        if not files:
            continue
        ids = [r["id"] for r in read(files[0])]  # Qwen BC5CDR = its 1,000-sentence sample
        per_seed = np.stack([counts(gold, f, ids, ablate) for f in files])  # seeds x n x 3
        table[name] = (ids, per_seed)
    # Bootstrap: same resampled sentence indices for every run that shares the id set.
    res, boots = {}, {}
    for name, (ids, c) in table.items():
        rng = np.random.default_rng(rng_seed + len(ids))
        idx = rng.integers(0, len(ids), size=(N_BOOT, len(ids)))
        point = f1(c.sum(1)).mean()
        b = f1(c[:, idx, :].sum(2)).mean(0)  # mean over seeds per bootstrap sample
        boots[name] = (tuple(ids), b)
        res[name] = {
            "f1": round(100 * point, 1),
            "ci95": [round(100 * np.percentile(b, 2.5), 1), round(100 * np.percentile(b, 97.5), 1)],
            "seeds": len(c), "sentences": len(ids),
            "gold_spans": int(c[0, :, 0].sum() + c[0, :, 2].sum()),
        }
    return res, boots


def diff(boots, a, b):
    if a not in boots or b not in boots or boots[a][0] != boots[b][0]:
        return None
    x = 100 * (boots[a][1] - boots[b][1])
    return {"diff": round(float(x.mean()), 1),
            "ci95": [round(float(np.percentile(x, 2.5)), 1), round(float(np.percentile(x, 97.5)), 1)],
            "p_le_0": round(float((x <= 0).mean()), 3)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"roles": sorted(ROLES), "n_boot": N_BOOT,
              "note": "F1 = mean over available seeds; CI = sentence bootstrap of that mean."}
    for d in ("fin", "bc5cdr"):
        full, bfull = analyse(d, ablate=False)
        report[d] = {"full": full}
        pairs = [("RoBERTa 10-shot", "Qwen 10-demo"), ("RoBERTa 10-shot", "GLiNER 10-shot"),
                 ("GLiNER 10-shot", "Qwen 10-demo"), ("Qwen 25-demo", "Qwen 10-demo"),
                 ("Qwen guideline", "Qwen zero-shot"),
                 ("Qwen-inline 10-demo", "Qwen 10-demo"), ("Qwen-inline zero-shot", "Qwen zero-shot"),
                 ("Qwen-inline guideline", "Qwen guideline"), ("RoBERTa 10-shot", "Qwen-inline 10-demo"),
                 ("Qwen LoRA-10", "Qwen 10-demo"), ("Qwen LoRA-25", "Qwen 25-demo"), ("Qwen LoRA-25", "Qwen LoRA-10"),
                 ("RoBERTa 10-shot", "Qwen LoRA-10"), ("GLiNER 10-shot", "Qwen LoRA-10"),
                 ("RoBERTa 25-shot", "Qwen LoRA-25"), ("Qwen LoRA-100 (1 seed)", "RoBERTa 100-shot (seed 42)"),
                 ("RoBERTa-noCoNLL 10-shot", "Qwen LoRA-10"), ("RoBERTa-noCoNLL 25-shot", "Qwen LoRA-25"),
                 ("RoBERTa 10-shot", "RoBERTa-noCoNLL 10-shot"), ("RoBERTa 25-shot", "RoBERTa-noCoNLL 25-shot"),
                 ("RoBERTa 100-shot", "RoBERTa-noCoNLL 100-shot"),
                 ("RoBERTa 10-shot", "Qwen LoRA-CoNLL 10"), ("RoBERTa 25-shot", "Qwen LoRA-CoNLL 25"),
                 ("RoBERTa 100-shot (seed 42)", "Qwen LoRA-CoNLL 100"),
                 ("Qwen LoRA-CoNLL 10", "Qwen LoRA-10"), ("Qwen LoRA-CoNLL 25", "Qwen LoRA-25"),
                 ("Qwen LoRA-CoNLL 100", "Qwen LoRA-100 (1 seed)")]
        report[d]["paired_diffs"] = {f"{a} - {b}": diff(bfull, a, b) for a, b in pairs}
        if d == "fin":
            abl, babl = analyse(d, ablate=True)
            report[d]["roles_removed"] = abl
            report[d]["gain_from_removing_roles"] = {
                k: round(abl[k]["f1"] - full[k]["f1"], 1) for k in abl}
            report[d]["paired_diffs_roles_removed"] = {
                f"{a} - {b}": diff(babl, a, b) for a, b in pairs}
    (OUT / "results.json").write_text(json.dumps(report, indent=2))

    for d in ("fin", "bc5cdr"):
        print(f"\n== {d.upper()} ==")
        print(f"{'run':22s} {'F1':>6s} {'95% CI':>14s}" + ("   roles removed      gain" if d == "fin" else ""))
        for k, v in report[d]["full"].items():
            line = f"{k:22s} {v['f1']:6.1f} {str(v['ci95']):>14s}"
            if d == "fin":
                a = report[d]["roles_removed"][k]
                line += f"   {a['f1']:5.1f} {str(a['ci95']):>14s} {report[d]['gain_from_removing_roles'][k]:+6.1f}"
            print(line)
        for key in [k for k in report[d] if k.startswith("paired")]:
            print(f"  {key}:")
            for p, v in report[d][key].items():
                if v:
                    print(f"    {p:36s} {v['diff']:+6.1f}  CI {v['ci95']}")
    print(f"\nwrote {OUT / 'results.json'}")


if __name__ == "__main__":
    main()
