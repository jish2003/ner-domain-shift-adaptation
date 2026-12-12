"""Check final report numbers against saved predictions and the shared evaluator."""

from collections import Counter, defaultdict
import argparse
import csv
import json
from pathlib import Path
import statistics
import sys

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
parser.add_argument("--data-root", type=Path, help="Processed data folder; defaults to ROOT/data/processed")
parser.add_argument("--output", type=Path, help="Output folder; defaults to ROOT/results/shamsheer/final_report")
args = parser.parse_args()
ROOT = args.root.resolve()
DATA = args.data_root.resolve() if args.data_root else ROOT / "data/processed"
OUT = args.output.resolve() if args.output else ROOT / "results/shamsheer/final_report"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))
from evaluate_shamsheer import read_jsonl, score, spans
from rule_ablation_kaimal import runs, ROLES


def category(tokens, entity):
    return all(token.lower() in ROLES for token in tokens[entity[1]:entity[2]])


def counts(gold, predictions, ids, mode="all"):
    result = []
    for sid in ids:
        g = gold[sid]
        gs = spans(g["span_tags"])[0]
        ps = spans(predictions[sid]["pred_tags"], repair=True)[0]
        if mode != "all":
            keep = mode == "roles"
            gs = {x for x in gs if category(g["tokens"], x) == keep}
            ps = {x for x in ps if category(g["tokens"], x) == keep}
        result.append((len(gs & ps), len(ps - gs), len(gs - ps)))
    return np.asarray(result, dtype=np.int64)


def f1(c):
    tp, fp, fn = np.moveaxis(c, -1, 0)
    return np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp, dtype=float), where=(2 * tp + fp + fn) != 0)


def kappa(pairs):
    a, b = zip(*pairs)
    n = len(a)
    observed = sum(x == y for x, y in pairs) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in ca.keys() | cb.keys()) / n ** 2
    return {"n": n, "agreement": observed, "kappa": (observed - expected) / (1 - expected)}


def main():
    published = json.loads((ROOT / "results/kaimal/rule_ablation/results.json").read_text())
    summary = {"runs": {}, "matched": {}, "paired": {}, "checks": []}
    score_rows = []
    matrices = {}
    sample = read_jsonl(ROOT / "results/usman/qwen/bc5cdr_test_sample1000.jsonl")
    old_rows = list(csv.DictReader((ROOT / "results/shamsheer/task6/scores.csv").open(newline="")))
    gold_sets = {domain: read_jsonl(DATA / domain / "test.jsonl") for domain in ("conll2003", "bc5cdr", "fin")}
    last_file, last_prediction = None, None
    for row in old_rows:
        path = ROOT / row["prediction_file"]
        if path != last_file:
            last_prediction = read_jsonl(path)
            last_file = path
        gold = sample if row["evaluation_set"] == "shared_1000" else gold_sets[row["domain"]]
        prediction = {sid: last_prediction[sid] for sid in gold}
        for mode, prefix in (("exact", "strict"), ("overlap", "relaxed")):
            report = score(gold, prediction, bio_policy="repair", span_match=mode)
            if report["gold_fingerprint"] != row["gold_fingerprint"]:
                raise ValueError(f"Changed gold fingerprint: {path}")
            for metric in ("tp", "fp", "fn", "precision", "recall", "f1"):
                if abs(report["micro"][metric] - float(row[prefix + "_" + metric])) > 1e-12:
                    raise ValueError(f"Original table does not reproduce: {path}, {prefix}, {metric}")
    summary["existing_score_rows_verified"] = len(old_rows)
    for domain in ("fin", "bc5cdr"):
        gold = read_jsonl(DATA / domain / "test.jsonl")
        common_ids = sorted(gold if domain == "fin" else sample)
        if domain == "bc5cdr":
            assert len(sample) == 1000
            assert all(sample[k]["tokens"] == gold[k]["tokens"] and sample[k]["span_tags"] == gold[k]["span_tags"] for k in sample)
        for condition, candidates in runs(domain).items():
            files = [p for p in candidates if p.is_file()]
            if not files:
                continue
            full_scores = []
            group = defaultdict(list)
            for path in files:
                prediction = read_jsonl(path)
                if set(prediction) not in (set(gold), set(sample) if domain == "bc5cdr" else set(gold)):
                    raise ValueError(f"Unexpected test IDs: {path}")
                selected_gold = {k: gold[k] for k in prediction}
                strict = score(selected_gold, prediction, bio_policy="repair")
                full_scores.append(strict["micro"]["f1"] * 100)
                matched = {k: prediction[k] for k in common_ids}
                common_gold = {k: gold[k] for k in common_ids}
                for mode in ("exact", "overlap"):
                    report = score(common_gold, matched, bio_policy="repair", span_match=mode)
                    score_rows.append({"domain": domain, "condition": condition, "file": path.relative_to(ROOT).as_posix(), "sentences": len(common_ids), "match": mode, "repairs": report["repaired_prediction_transitions"], **report["micro"]})
                for mode in (("all", "roles", "nonroles") if domain == "fin" else ("all",)):
                    group[mode].append(counts(gold, prediction, common_ids, mode))
            expected = published[domain]["full"].get(condition)
            if expected and abs(statistics.mean(full_scores) - expected["f1"]) > .051:
                raise ValueError(f"Published F1 mismatch: {domain} {condition}: {full_scores} vs {expected}")
            summary["runs"][domain + ":" + condition] = {"seeds": len(files), "sentences": len(prediction), "f1": statistics.mean(full_scores), "sd": statistics.stdev(full_scores) if len(files) > 1 else None}
            for mode, values in group.items():
                array = np.stack(values)
                matrix_key = domain + ":" + condition + ":" + mode
                matrices[matrix_key] = array
                scores = 100 * f1(array.sum(axis=1))
                total = array.sum(axis=1)
                rng = np.random.default_rng(len(common_ids))
                idx = rng.integers(0, len(common_ids), size=(2000, len(common_ids)))
                boot = 100 * f1(array[:, idx, :].sum(axis=2)).mean(axis=0)
                summary["matched"][matrix_key] = {"f1": float(scores.mean()), "sd": float(scores.std(ddof=1)) if len(scores) > 1 else None, "seeds": len(scores), "sentences": len(common_ids), "ci95": np.percentile(boot, [2.5, 97.5]).tolist(), "precision": float(np.mean(total[:, 0] / np.maximum(total[:, 0] + total[:, 1], 1)) * 100), "recall": float(np.mean(total[:, 0] / np.maximum(total[:, 0] + total[:, 2], 1)) * 100), "gold_spans": int(total[0, 0] + total[0, 2]), "seed_counts": total.tolist()}
                matrices[matrix_key + ":boot"] = boot
    comparisons = [
        ("RoBERTa 10-shot", "Qwen 10-demo"),
        ("RoBERTa 10-shot", "Qwen-inline 10-demo"),
        ("RoBERTa 10-shot", "GLiNER 10-shot"),
        ("Qwen-inline 10-demo", "Qwen 10-demo"),
        ("Qwen guideline", "Qwen zero-shot"),
        ("Qwen guideline-full", "Qwen guideline-no_examples"),
        ("Qwen LoRA-100 (1 seed)", "RoBERTa 100-shot (seed 42)"),
        ("RoBERTa-noCoNLL 10-shot", "Qwen LoRA-10"),
        ("RoBERTa 10-shot", "RoBERTa-noCoNLL 10-shot"),
        ("Qwen LoRA-CoNLL 10", "Qwen LoRA-10"),
    ]
    for domain in ("fin", "bc5cdr"):
        for mode in (("all", "roles", "nonroles") if domain == "fin" else ("all",)):
            for a, b in comparisons:
                ka, kb = f"{domain}:{a}:{mode}", f"{domain}:{b}:{mode}"
                if ka not in summary["matched"] or kb not in summary["matched"]:
                    continue
                diff = matrices[ka + ":boot"] - matrices[kb + ":boot"]
                summary["paired"][f"{domain}:{mode}:{a} - {b}"] = {"difference": summary["matched"][ka]["f1"] - summary["matched"][kb]["f1"], "ci95": np.percentile(diff, [2.5, 97.5]).tolist()}
    labels = list(csv.DictReader((ROOT / "results/kaimal/labeler_check/labeled_60_kaimal.csv").open(encoding="utf-8-sig", newline="")))
    summary["label_check"] = {}
    for field in ("human_label_firstpass", "human_label"):
        pairs = [(r[field], r["label_auto"]) for r in labels if r[field] in {"vocab", "rule", "boundary", "other"}]
        summary["label_check"][field] = kappa(pairs)
    fp = list(csv.DictReader((ROOT / "results/kaimal/rule_ablation/fin_fp_check.csv").open(encoding="utf-8-sig", newline="")))
    summary["fin_fp_check"] = dict(Counter(r["label_kaimal"] for r in fp))
    summary["checks"] = ["Exact sentence IDs, token order, tag lengths and strict gold BIO checked by the shared evaluator", "Matched BC5CDR sample equals the original gold data", "All released rule-ablation point estimates reproduce within rounding", "Human-label agreement independently recomputed from the saved rows"]
    (OUT / "verified_results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    with (OUT / "verified_scores.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=score_rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(score_rows)
    print(json.dumps({"conditions": len(summary["runs"]), "score_rows": len(score_rows), "label_check": summary["label_check"], "fp_audit": summary["fin_fp_check"]}, indent=2))


if __name__ == "__main__":
    main()
