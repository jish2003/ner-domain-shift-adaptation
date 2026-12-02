"""Task 1 / Task 5: data-backed vocab/rule/boundary/other labels for error CSVs.

    source setup.sh
    python src/autolabel_task1.py results/kaimal/task1/errors_*_*.csv        # writes *_labeled.csv
    python src/autolabel_task1.py --summary results/kaimal/task1/summary.json results/kaimal/task1/errors_*.csv

CSV names must be errors_<domain>_<run>.csv (as written by error_analysis_task1.py).
Labels are heuristic suggestions (label_auto) with the evidence used; humans
verify a sample. The original `label`/`note` columns are left untouched.

Rules (agreed after the 50-row blind check, 2026-11-19)
  boundary: one predicted span covers 2+ gold spans (dataset splits it) -> rule
            otherwise                                                 -> boundary
  fn: bc5cdr (all gold are chemicals/diseases = domain terms)         -> vocab
      fin: text tagged as entity in CoNLL train                       -> other
           all tokens are ordinary English (seen in CoNLL text)        -> rule (Borrower, Lender)
           otherwise (unfamiliar name)                                 -> vocab
  fp: target usually tags this text (gold suspect)                    -> other
      single char / all-caps header word                              -> other (noise)
      otherwise (plausible entity outside the dataset's scope)        -> rule
"""
import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_shamsheer import spans

ROOT = Path(__file__).resolve().parent.parent
LABELS = ("vocab", "rule", "boundary", "other")


def load(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


class Index:
    """Lowercased token vocabulary, tagged-span counts, and raw n-gram counts."""

    def __init__(self, rows):
        self.rows = rows
        self.vocab = {t.lower() for r in rows for t in r["tokens"]}
        self.tagged = Counter(" ".join(r["tokens"][s:e]).lower()
                              for r in rows for _, s, e in spans(r["span_tags"], repair=True)[0])
        self._ngram = {}

    def occurrences(self, text):
        """How many times the token sequence appears anywhere in the split."""
        if text not in self._ngram:
            q = text.split()
            n = len(q)
            self._ngram[text] = sum(
                1 for r in self.rows for i in range(len(r["tokens"]) - n + 1)
                if [t.lower() for t in r["tokens"][i:i + n]] == q)
        return self._ngram[text]


def merged_gold(context, gold_text):
    """True if one predicted {...} span covers 2+ gold [...] spans incl. this one."""
    for seg in re.findall(r"\{([^{}]*)\}", context):
        if seg.count("[") >= 2 and gold_text in re.sub(r"[\[\]]", "", seg):
            return True
    return False


def label_row(row, conll, target, domain):
    """Definitions agreed after the 50-row blind check (2026-11-19), see labeling guide."""
    kind = row["error_type"]
    if kind == "boundary":
        ev = f"gold='{row['gold_text']}' pred='{row['pred_text']}'"
        if merged_gold(row["context"], row["gold_text"]):
            return "rule", ev + " (model merged gold spans the dataset splits)"
        return "boundary", ev

    text = (row["gold_text"] if kind == "fn" else row["pred_text"]).strip()
    low = text.lower()
    toks = low.split()
    oov = sum(t not in conll.vocab for t in toks) / max(len(toks), 1)
    news_tag = conll.tagged[low]

    if kind == "fn":
        ev = f"conll_oov={oov:.2f} conll_tagged={news_tag}"
        if domain == "bc5cdr":  # every gold entity is a chemical/disease: a domain term
            return "vocab", ev + " (biomedical term)"
        if news_tag:
            return "other", ev + " (known news entity, still missed)"
        if oov == 0:
            return "rule", ev + " (ordinary English word the dataset tags)"
        return "vocab", ev + " (unfamiliar name)"

    tgt_tag = target.tagged[low]
    untagged = max(target.occurrences(low) - tgt_tag, 0)
    ev = f"target_tagged={tgt_tag} target_untagged={untagged} conll_tagged={news_tag} conll_oov={oov:.2f}"
    if tgt_tag and tgt_tag >= untagged:
        return "other", ev + " (target usually tags this: gold suspect)"
    if len(text) <= 1 or (text.isupper() and len(text) > 4 and text.isalpha() and oov == 0):
        return "other", ev + " (single char / all-caps header word: noise)"
    return "rule", ev + " (plausible entity outside the dataset's scope)"


def tally(paths, summary_path):
    counts = json.load(open(summary_path))["counts"]
    out = {}
    for p in paths:
        m = re.match(r"errors_(\w+?)_(.+)_labeled\.csv$", Path(p).name)
        key = f"{m[1]}/{m[2]}"
        rows = list(csv.DictReader(open(p)))
        col = lambda r: (r["label"] or r["label_auto"]).strip()  # human label wins
        total = {l: 0.0 for l in LABELS}
        for t in ("fn", "fp", "boundary"):
            sub = [r for r in rows if r["error_type"] == t]
            for l in LABELS:  # reweight sample shares by the true error-type count
                total[l] += counts[key][t] * sum(col(r) == l for r in sub) / len(sub) if sub else 0
        n = sum(total.values())
        out[key] = {"sample": dict(Counter(col(r) for r in rows)),
                    "weighted_pct": {l: round(100 * v / n, 1) for l, v in total.items()}}
        print(f"{key:24s} sample={out[key]['sample']}  weighted%={out[key]['weighted_pct']}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+", help="errors_<domain>_<run>.csv files")
    ap.add_argument("--summary", help="summary.json: also print reweighted label shares")
    args = ap.parse_args()

    conll = Index(load(ROOT / "data/processed/conll2003/train.jsonl"))
    targets, labeled = {}, []
    for p in args.csv:
        p = Path(p)
        if p.name.endswith("_labeled.csv"):
            continue
        domain = p.name.split("_")[1]
        if domain not in targets:
            targets[domain] = Index(load(ROOT / f"data/processed/{domain}/train.jsonl"))
        rows = list(csv.DictReader(open(p)))
        for r in rows:
            r["label_auto"], r["evidence"] = label_row(r, conll, targets[domain], domain)
        dst = p.with_name(p.stem + "_labeled.csv")
        with open(dst, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
        labeled.append(dst)
        print(f"{dst.name}: {dict(Counter(r['label_auto'] for r in rows))}")

    if args.summary:
        res = tally(labeled, args.summary)
        json.dump(res, open(Path(args.summary).with_name("label_tally.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
