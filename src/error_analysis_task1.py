"""Task 1 (error decomposition): extract, count, and sample RoBERTa span errors.

Read-only on existing data/predictions; writes to results/kaimal/task1/.

    source setup.sh
    python src/error_analysis_task1.py                       # Task 1 RoBERTa runs
    python src/error_analysis_task1.py --out results/<you>/task5 \\
        --run bc5cdr qwen_zeroshot results/<you>/qwen/predictions_bc5cdr_test.jsonl \\
        --run fin gliner_10_42 results/<you>/gliner/predictions_fin_test.jsonl results/usman/subsets/fin_train_10_42.jsonl

Error types (per sentence, untyped span_tags, BIO repair as in team scores):
  boundary : gold span that overlaps a predicted span but is not an exact match
  fn       : gold span with no overlapping predicted span
  fp       : predicted span with no overlapping gold span
"""
import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_shamsheer import spans  # same span logic as reported scores

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/kaimal/task1"
SAMPLE_N, SAMPLE_SEED = 100, 0
DOMAINS = ["bc5cdr", "fin"]
FEWSHOT_SEEDS = [42, 43, 44]


def load(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def span_set(tags):
    return {(s, e) for _, s, e in spans(tags, repair=True)[0]}


def native_types(row):
    try:
        typed = spans(row["native_tags"], typed=True, repair=True)[0]
    except ValueError:
        return {}
    return {(s, e): t for t, s, e in typed}


def overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1]


def text(tokens, sp):
    return " ".join(tokens[sp[0]:sp[1]])


def mark(tokens, gold, pred):
    """Context with gold spans in [ ] and predicted spans in { }."""
    out = []
    for i, tok in enumerate(tokens):
        pre = "".join("{" for s, e in pred if s == i) + "".join("[" for s, e in gold if s == i)
        post = "".join("]" for s, e in gold if e == i + 1) + "".join("}" for s, e in pred if e == i + 1)
        out.append(pre + tok + post)
    return " ".join(out)


def errors_for(gold_rows, pred_path):
    preds = {r["id"]: r for r in load(pred_path)}
    errs, stats = [], Counter()
    for g in gold_rows:
        p = preds[g["id"]]
        assert p["tokens"] == g["tokens"], g["id"]
        gs, ps = span_set(g["span_tags"]), span_set(p["pred_tags"])
        types = native_types(g)
        stats["gold"] += len(gs); stats["pred"] += len(ps); stats["tp"] += len(gs & ps)
        ctx = mark(g["tokens"], gs, ps)
        for sp in sorted(gs - ps):
            hit = [q for q in ps - gs if overlaps(sp, q)]
            kind = "boundary" if hit else "fn"
            stats[kind] += 1
            errs.append(dict(id=g["id"], error_type=kind, gold_span=f"{sp[0]}-{sp[1]}",
                             gold_text=text(g["tokens"], sp), native_type=types.get(sp, ""),
                             pred_text=" | ".join(text(g["tokens"], q) for q in hit),
                             context=ctx, label="", note=""))
        for sp in sorted(ps - gs):
            if not any(overlaps(sp, q) for q in gs):
                stats["fp"] += 1
                errs.append(dict(id=g["id"], error_type="fp", gold_span="", gold_text="",
                                 native_type="", pred_text=text(g["tokens"], sp),
                                 context=ctx, label="", note=""))
    return errs, stats


def surface_set(rows):
    return {text(r["tokens"], sp).lower() for r in rows for sp in span_set(r["span_tags"])}


def seen_unseen_recall(gold_rows, pred_path, seen):
    preds = {r["id"]: r for r in load(pred_path)}
    c = Counter()
    for g in gold_rows:
        ps = span_set(preds[g["id"]]["pred_tags"])
        for sp in span_set(g["span_tags"]):
            k = "seen" if text(g["tokens"], sp).lower() in seen else "unseen"
            c[k + "_n"] += 1
            c[k + "_tp"] += sp in ps
    return {k: dict(n=c[k + "_n"], recall=round(c[k + "_tp"] / c[k + "_n"], 4) if c[k + "_n"] else None)
            for k in ("seen", "unseen")}


def write_sample(errs, path):
    """Stratified sample: equal share per error type (~34/33/33), leftovers refilled."""
    rng, sample = random.Random(SAMPLE_SEED), []
    by_type = {t: [e for e in errs if e["error_type"] == t] for t in ("fn", "fp", "boundary")}
    for i, (t, pool) in enumerate(by_type.items()):
        k = SAMPLE_N // 3 + (i < SAMPLE_N % 3)
        sample += rng.sample(pool, min(k, len(pool)))
    rest = [e for e in errs if e not in sample]
    sample += rng.sample(rest, min(SAMPLE_N - len(sample), len(rest)))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sample[0]))
        w.writeheader(); w.writerows(sample)


def default_runs():
    """The RoBERTa runs analysed in Task 1: (domain, name, pred_path, seen_train_path, sample?)."""
    runs = []
    for d in DOMAINS:
        runs.append((d, "source_only", ROOT / f"results/moyn/news_sourceonly_full_42/predictions_{d}_test.jsonl",
                     ROOT / "data/processed/conll2003/train.jsonl", True))
        for s in FEWSHOT_SEEDS:
            runs.append((d, f"fewshot10_{s}", ROOT / f"results/usman/{d}_fewshot_10_{s}/predictions_{d}_test_bio.jsonl",
                         ROOT / f"results/usman/subsets/{d}_train_10_{s}.jsonl", s == 42))
    return runs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs="+", action="append", metavar="ARG",
                    help="DOMAIN NAME PRED_JSONL [SEEN_TRAIN_JSONL]; repeatable. "
                         "SEEN_TRAIN = sentences the model was trained/prompted on (default: CoNLL train). "
                         "Without --run, the Task 1 RoBERTa runs are used.")
    ap.add_argument("--out", default=str(OUT), help="output directory")
    args = ap.parse_args()

    if args.run:
        runs = []
        for r in args.run:
            if len(r) not in (3, 4) or r[0] not in DOMAINS:
                ap.error(f"--run needs DOMAIN(bc5cdr|fin) NAME PRED [SEEN_TRAIN], got {r}")
            seen = Path(r[3]) if len(r) == 4 else ROOT / "data/processed/conll2003/train.jsonl"
            runs.append((r[0], r[1], Path(r[2]), seen, True))
    else:
        runs = default_runs()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"counts": {}, "seen_unseen": {}}
    gold_cache, seen_cache = {}, {}

    for d, name, path, seen_path, sample in runs:
        gold = gold_cache.setdefault(d, load(ROOT / f"data/processed/{d}/test.jsonl"))
        errs, st = errors_for(gold, path)
        p = st["tp"] / st["pred"] if st["pred"] else 0
        r = st["tp"] / st["gold"]
        st = dict(st, precision=round(p, 4), recall=round(r, 4),
                  f1=round(2 * p * r / (p + r), 4) if p + r else 0)
        summary["counts"][f"{d}/{name}"] = st
        print(f"{d:7s} {name:13s} " + " ".join(f"{k}={v}" for k, v in st.items()))

        if sample:
            write_sample(errs, out / f"errors_{d}_{name}.csv")

        if seen_path not in seen_cache:
            seen_cache[seen_path] = surface_set(load(seen_path))
        summary["seen_unseen"][f"{d}/{name}"] = seen_unseen_recall(gold, path, seen_cache[seen_path])
        print(f"        seen/unseen recall: {summary['seen_unseen'][f'{d}/{name}']}")

    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nwrote {out}")

if __name__ == "__main__":
    main()
