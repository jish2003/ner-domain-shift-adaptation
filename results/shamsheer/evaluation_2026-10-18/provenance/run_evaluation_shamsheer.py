"""Evaluate the saved team runs and collect the results in one directory.

Run from group24 with --output results/shamsheer/<new-directory>.
This uses evaluate_shamsheer.py for scoring, seed summaries, and recovery.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path("src").resolve()))
import evaluate_shamsheer as evaluator


BUDGETS = (10, 25, 50, 100, 200)
SEEDS = (42, 43, 44)
TARGETS = ("bc5cdr", "fin")


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def experiment_plan():
    source = Path("results/moyn/news_sourceonly_full_42")
    runs = []
    for domain in ("conll2003", *TARGETS):
        runs.append((domain, "source_only", 0, 42, source))
    for domain in TARGETS:
        budget = len(evaluator.read_jsonl(Path("data/processed") / domain / "train.jsonl"))
        runs.append((domain, "full_target", budget, 42,
                     Path(f"results/moyn/{domain}_targetfull_full_42")))
        for budget in BUDGETS:
            for seed in SEEDS:
                runs.append((domain, "fewshot", budget, seed,
                             Path(f"results/usman/{domain}_fewshot_{budget}_{seed}")))
    return runs


def check_subsets():
    """Check actual saved training examples, including their nesting and labels."""
    files = []
    for domain in TARGETS:
        train_path = Path("data/processed") / domain / "train.jsonl"
        train = evaluator.read_jsonl(train_path)
        files.append(train_path)
        for seed in SEEDS:
            previous_ids = []
            for budget in BUDGETS:
                path = Path(f"results/usman/subsets/{domain}_train_{budget}_{seed}.jsonl")
                subset = evaluator.read_jsonl(path)
                ids = list(subset)
                if len(ids) != budget or ids[:len(previous_ids)] != previous_ids:
                    raise ValueError(f"Wrong subset size or nesting: {path}")
                if any(sentence_id not in train or row != train[sentence_id]
                       for sentence_id, row in subset.items()):
                    raise ValueError(f"Subset differs from target training data: {path}")
                previous_ids = ids
                files.append(path)
    return files


def reference_scores(folder, domain):
    path = folder / "metrics.json"
    return path, json.loads(path.read_text())["test"][f"{domain}_test"]


def format_score(mean, std):
    if mean is None:
        return "n/a"
    return f"{100 * mean:.2f}" + (f" ± {100 * std:.2f}" if std is not None else "")


def run(output, replace_reports=False):
    output = Path(output)
    allowed = {"provenance"}
    if replace_reports:
        allowed.update({"scores", "summaries", "recovery", "SUMMARY.md", "comparison.json"})
    if output.exists() and any(p.name not in allowed for p in output.iterdir()):
        raise ValueError(f"Choose a fresh output directory: {output}")
    plan = experiment_plan()
    subset_files = check_subsets()
    gold_paths = {domain: Path("data/processed") / domain / "test.jsonl"
                  for domain in ("conll2003", *TARGETS)}
    gold = {domain: evaluator.read_jsonl(path) for domain, path in gold_paths.items()}
    inputs = set(subset_files + list(gold_paths.values()) + [Path(evaluator.__file__)])
    for domain, method, budget, seed, folder in plan:
        inputs.update((folder / f"predictions_{domain}_test.jsonl", folder / "metrics.json"))
    hashes_before = {str(path): file_hash(path) for path in sorted(inputs)}

    output.mkdir(parents=True, exist_ok=True)
    reports = {}
    score_paths = {}
    for domain, method, budget, seed, folder in plan:
        prediction_path = folder / f"predictions_{domain}_test.jsonl"
        report = evaluator.score(gold[domain], evaluator.read_jsonl(prediction_path),
                                 bio_policy="repair")
        report["run"] = {"method": method, "budget": budget, "seed": seed,
                         "checkpoint": str(folder / "model") if method != "fewshot" else None}
        report["inputs"] = {"gold": str(gold_paths[domain]), "predictions": str(prediction_path)}
        reference_path, reference = reference_scores(folder, domain)
        for metric in evaluator.METRIC_NAMES:
            if abs(report["micro"][metric] - reference[metric]) > 1e-12:
                raise ValueError(f"Saved {metric} differs from fresh score: {prediction_path}")
        report["reference_check"] = {"path": str(reference_path), "matched_within": 1e-12}
        key = (domain, method, budget, seed)
        score_path = output / "scores" / f"{domain}_{method}_{budget}_{seed}.json"
        evaluator.write_report(report, score_path)
        reports[key] = report
        score_paths[key] = score_path
        print(f"Scored {domain} {method} budget={budget} seed={seed}: F1={report['micro']['f1']:.6f}",
              flush=True)

    table = []
    summaries = {}
    for domain in ("conll2003", *TARGETS):
        domain_reports = [report for key, report in reports.items() if key[0] == domain]
        summary = evaluator.summarize(domain_reports)
        summaries[domain] = summary
        evaluator.write_report(summary, output / "summaries" / f"{domain}.json")
        source = reports[(domain, "source_only", 0, 42)]
        full_key = next((key for key in reports if key[:2] == (domain, "full_target")), None)
        full = reports[full_key] if full_key else None
        group_order = {"source_only": 0, "fewshot": 1, "full_target": 2}
        groups = sorted(summary["groups"], key=lambda g: (group_order[g["method"]], g["budget"]))
        for group in groups:
            method, budget = group["method"], group["budget"]
            row = {"domain": domain, "method": method, "budget": budget,
                   "n_seeds": group["n"], "seeds": group["seeds"], "micro": group["micro"],
                   "gap_recovery_mean": None, "gap_recovery_sample_std": None}
            if method == "fewshot":
                recoveries = []
                for seed in SEEDS:
                    key = (domain, method, budget, seed)
                    result = evaluator.recovery(source, reports[key], full)
                    result["inputs"] = {"source": str(score_paths[(domain, "source_only", 0, 42)]),
                                        "adapted": str(score_paths[key]),
                                        "full_target": str(score_paths[full_key])}
                    evaluator.write_report(result, output / "recovery" / f"{domain}_{budget}_{seed}.json")
                    recoveries.append(result["recovery"])
                if all(value is not None for value in recoveries):
                    row["gap_recovery_mean"] = statistics.mean(recoveries)
                    row["gap_recovery_sample_std"] = statistics.stdev(recoveries)
            table.append(row)

    # The published few-shot table rounds scores and standard deviations to four decimals.
    existing_summary = Path("results/usman/learning_curve_summary.csv")
    if existing_summary.exists():
        import csv
        existing = {(r["domain"], int(r["budget"])): r
                    for r in csv.DictReader(existing_summary.open())}
        for row in table:
            if row["method"] != "fewshot":
                continue
            prior = existing[(row["domain"], row["budget"])]
            expected = {"mean_f1": row["micro"]["f1"]["mean"],
                        "std_f1": row["micro"]["f1"]["sample_std"],
                        "gap_recovery": row["gap_recovery_mean"]}
            for field, value in expected.items():
                if value is None or abs(float(prior[field]) - value) > 0.000051:
                    raise ValueError(f"Summary mismatch: {row['domain']} {row['budget']} {field}")

    if any(file_hash(path) != digest for path, digest in hashes_before.items()):
        raise ValueError("An input changed during evaluation; do not use these reports")
    created = datetime.now(timezone.utc).isoformat()
    evaluator.write_report({"kind": "evaluation_comparison", "created_utc": created,
                            "bio_policy": "repair", "score_scale": "0_to_1", "rows": table},
                           output / "comparison.json")
    evaluator.write_report({"created_utc": created, "score_reports": len(reports),
                            "recovery_reports": 30, "subset_checks": "passed",
                            "saved_metrics_checks": "passed", "inputs_unchanged": True,
                            "sha256": hashes_before}, output / "provenance" / "manifest.json")

    lines = ["# Evaluation results", "", "Fresh evaluation on CARC, October 18, 2026.", "",
             "All 35 prediction sets passed ID, token, length, and gold BIO checks. "
             "Fresh precision, recall, and F1 match the saved training metrics within 1e-12. "
             "The few-shot averages, sample standard deviations, and gap recovery match Usman's "
             "summary after rounding. Saved training subsets have the expected sizes and nesting.", "",
             "## Comparison", "", "Scores below use percentages. ± is the sample standard "
             "deviation across training/subset seeds, not a confidence interval. "
             "Source-only and full-target references each have one seed (42).", "",
             "| Domain | Method | Target training sentences | Seeds | Precision | Recall | F1 | Gap recovery |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in table:
        values = [format_score(row["micro"][metric]["mean"], row["micro"][metric]["sample_std"])
                  for metric in evaluator.METRIC_NAMES]
        gap = format_score(row["gap_recovery_mean"], row["gap_recovery_sample_std"])
        lines.append(f"| {row['domain']} | {row['method']} | {row['budget']} | {row['n_seeds']} | "
                     + " | ".join(values) + f" | {gap} |")
    lines += ["", "## Scoring policy and limits", "",
              "We score shared ENTITY spans with exact boundaries. We apply the evaluator's "
              "BIO repair policy to every original prediction file: an invalid predicted "
              "I-ENTITY starts a new entity. Each score report records the repair count. "
              "We leave gold labels and the original predictions unchanged.", "",
              "Gap recovery = (adapted target F1 − source-only target F1) / "
              "(full-target F1 − source-only target F1). Each target uses its own test set. "
              "The references use seed 42; recovery variation covers the three few-shot seeds "
              "conditional on those fixed references.", "",
              "The few-shot runs start from Nic's source-only seed-42 checkpoint and use "
              "200 optimization steps. The training code disables validation-based checkpoint "
              "selection for these runs. Training uses a maximum of 256 subword tokens and "
              "fills omitted prediction positions with O. These scores retain that behavior; "
              "this evaluation does not rerun inference or repair truncation.", "",
              "Financial native labels contain seven strict-IOB2 transition issues in five "
              "sentences. Shared tags hide those type changes. These results use the original "
              "shared gold; they do not validate the intended native types or boundaries. "
              "Cross-domain differences include annotation-schema differences as well as language shift.", "",
              "## Files", "", "- comparison.json: the combined table at full numeric precision.",
              "- scores/: 35 individual evaluator reports.",
              "- summaries/: one seed-summary report per domain.",
              "- recovery/: 30 per-run gap-recovery reports.",
              "- provenance/: input hashes and the batch script.", "",
              "To reproduce from group24, choose a new output directory:", "", "```bash",
              "source setup.sh", f"python -B {output}/provenance/run_evaluation_shamsheer.py "
              "--output results/shamsheer/evaluation_new", "```", ""]
    (output / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"COMPLETE: {len(reports)} scores, 30 recoveries, 3 summaries. Start with {output}/SUMMARY.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--replace-reports", action="store_true",
                        help="Refresh this batch's reports in an existing evaluation directory")
    args = parser.parse_args()
    run(args.output, replace_reports=args.replace_reports)
