"""Task 6: score saved runs, collect costs, and record reproducibility evidence.

Run from group24: python -B src/task6_shamsheer.py
Use --allow-missing-baselines while seeds 43/44 are pending. No training or
submission happens here. Outputs are scores.csv, costs.csv and provenance.json.
"""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess

from evaluate_shamsheer import fingerprint, read_jsonl, score


DOMAINS = ("bc5cdr", "fin")
SEEDS = (42, 43, 44)
BUDGETS = (10, 25, 50, 100, 200)
STRATEGIES = ("entity_rich", "diverse", "uncertainty", "diverse_len10", "uncertainty_len10")


@dataclass(frozen=True)
class Run:
    model: str
    method: str
    domain: str
    budget: int
    seed: int
    folder: Path

    @property
    def prediction(self):
        return self.folder / f"predictions_{self.domain}_test.jsonl"


def inventory(root):
    runs = []

    def add(model, method, domain, budget, seed, folder):
        run = Run(model, method, domain, budget, seed, root / folder)
        if run.prediction.exists():
            runs.append(run)
        elif run.folder.exists():
            raise ValueError(f"Incomplete run: {run.prediction}")

    for seed in SEEDS:
        for model, prefix in (("RoBERTa", ""), ("DeBERTa-v3", "deberta_")):
            for domain in ("conll2003", *DOMAINS):
                add(model, "source_only", domain, 0, seed,
                    f"results/moyn/{prefix}news_sourceonly_full_{seed}")
            for domain, size in (("bc5cdr", 5228), ("fin", 1018)):
                add(model, "full_target", domain, size, seed,
                    f"results/moyn/{prefix}{domain}_targetfull_full_{seed}")
        for domain in DOMAINS:
            for budget in BUDGETS:
                add("RoBERTa", "random", domain, budget, seed,
                    f"results/usman/{domain}_fewshot_{budget}_{seed}")
                add("GLiNER", "fewshot", domain, budget, seed,
                    f"results/moyn/gliner/{domain}_{budget}_{seed}")
                for strategy in STRATEGIES:
                    add("RoBERTa", strategy, domain, budget, seed,
                        f"results/jishan/runs/{strategy}/{domain}_{strategy}_{budget}_{seed}")
            for kind, budget in (("demos10", 10), ("demos25", 25)):
                add("Qwen3-8B", kind, domain, budget, seed,
                    f"results/usman/qwen/{domain}_qwen_{kind}_{seed}")
    for domain, size in (("bc5cdr", 5228), ("fin", 1018)):
        add("GLiNER", "zeroshot", domain, 0, 42, f"results/moyn/gliner/zeroshot_{domain}")
        add("GLiNER", "full_target", domain, size, 42, f"results/moyn/gliner/full_{domain}_42")
        for kind in ("zeroshot", "guideline"):
            add("Qwen3-8B", kind, domain, 0, 42, f"results/usman/qwen/{domain}_qwen_{kind}_42")
    return runs


def file_record(path, root):
    return {"path": str(path.relative_to(root)), "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def command_output(arguments, root):
    result = subprocess.run(arguments, cwd=root, text=True, capture_output=True)
    return result.stdout.strip() if result.returncode == 0 else {"unavailable": result.stderr.strip()}


def package_versions():
    versions = {"python": platform.python_version()}
    for name in ("torch", "transformers", "gliner", "tokenizers", "seqeval", "numpy"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fin_transitions(datasets):
    cases = []
    for (domain, split), sentences in datasets.items():
        if domain != "fin":
            continue
        for sentence in sentences.values():
            tags = sentence["native_tags"]
            for index, tag in enumerate(tags):
                previous = tags[index - 1] if index else "O"
                if tag.startswith("I-") and previous not in ("B-" + tag[2:], tag):
                    cases.append({"split": split, "id": sentence["id"], "token_index": index,
                                  "token": sentence["tokens"][index], "previous_tag": previous,
                                  "tag": tag})
    return cases


def seed_summaries(rows):
    groups = defaultdict(list)
    for row in rows:
        key = tuple(row[name] for name in ("model", "method", "domain", "budget", "evaluation_set"))
        groups[key].append(row)
    summaries = []
    for key, group in sorted(groups.items()):
        summary = dict(zip(("model", "method", "domain", "budget", "evaluation_set"), key))
        summary.update(n=len(group), seeds=sorted(row["seed"] for row in group))
        for field in ("strict_f1", "relaxed_f1", "f1_difference"):
            values = [row[field] for row in group]
            summary[field + "_mean"] = statistics.mean(values)
            summary[field + "_sample_std"] = statistics.stdev(values) if len(values) > 1 else None
        summaries.append(summary)
    return summaries


def run_cost(run, metadata, timing, root):
    test = metadata.get("test", {}).get(f"{run.domain}_test", {})
    row = {"scope": "run_measured", "model": run.model, "method": run.method,
           "domain": run.domain, "budget": run.budget, "seed": run.seed,
           "run_folder": str(run.folder.relative_to(root)), "gpu_type": "",
           "gpu_hours": metadata.get("gpu_hours", ""),
           "train_seconds": metadata.get("train_seconds", ""),
           "inference_seconds": metadata.get("generation_seconds", test.get("inference_seconds", "")),
           "latency_seconds_per_sentence": metadata.get("latency_per_sentence_s", test.get("latency_per_sentence", "")),
           "invalid_output_rate": metadata.get("invalid_rate_total", ""),
           "invalid_json": metadata.get("invalid_json", ""),
           "unaligned": metadata.get("unaligned", ""),
           "sentences": metadata.get("sentences", test.get("sentences", "")),
           "measured_seconds": timing.get(run.folder.name, ""), "notes": ""}
    if run.model == "Qwen3-8B":
        row["notes"] = "GPU-hours include loading and generation; latency measures generation. Batch size varies by prompt."
    elif run.model == "GLiNER":
        row["notes"] = "GPU-hours include training and test inference; exclude loading and validation threshold tuning. JSON validity is not applicable."
    elif row["measured_seconds"] != "":
        row["notes"] = "Driver time includes subprocess startup, training and evaluation; inference latency was not recorded."
    else:
        row["notes"] = "Per-run GPU-hours and inference latency were not recorded; see allocated job costs where available. JSON validity is not applicable."
    if run.method == "source_only":
        row["domain"] = "all_three"
        row["notes"] += " This shared run predicts all three test domains."
    return row


def slurm_costs(root):
    files = set(root.glob("logs/moyn_*.out")) | set(root.glob("logs/jishan*.out"))
    files |= set(root.glob("results/jishan/*.out")) | set(root.glob("results/usman/qwen/slurm-*.out"))
    ids = sorted({match[1] for path in files
                  if (match := re.search(r"(?:^|[_-])([1-9]\d{5,})(?:_\d+)?\.out$", path.name))})
    if not ids or not shutil.which("sacct"):
        return [], {"available": False, "reason": "No sacct or matching job logs"}
    command = ["sacct", "-X", "-S", "2026-10-01", "-j", ",".join(ids), "-n", "-P",
               "-o", "JobIDRaw,JobName,State,ElapsedRaw,AllocTRES%200"]
    output = command_output(command, root)
    if not isinstance(output, str):
        return [], output
    rows = []
    for line in output.splitlines():
        job, name, state, elapsed, resources = line.split("|", 4)
        allocations = dict(item.split("=", 1) for item in resources.split(",") if "=" in item)
        gpu_count = int(allocations.get("gres/gpu", 0))
        if not gpu_count:
            continue
        gpu_types = [key.removeprefix("gres/gpu:") for key in allocations if key.startswith("gres/gpu:")]
        model = ("Qwen3-8B" if "qwen" in name else "DeBERTa-v3" if "deberta" in name
                 else "GLiNER" if "gliner" in name
                 else "RoBERTa" if name in ("source_only", "target_full") or "jishan" in name
                 else "unclassified")
        rows.append({"scope": "job_allocated", "model": model, "job_id": job,
                     "method": name, "state": state, "gpu_type": ",".join(gpu_types),
                     "gpu_count": gpu_count, "elapsed_seconds": int(elapsed),
                     "gpu_hours": gpu_count * int(elapsed) / 3600,
                     "notes": "Allocation includes startup and all runs in this job. Includes failed/time-limited jobs. Do not add to measured-run costs."})
    return rows, {"command": command, "raw_output": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path("results/shamsheer/task6"))
    parser.add_argument("--allow-missing-baselines", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    output = (root / args.output).resolve()
    if not output.is_relative_to(root / "results" / "shamsheer"):
        parser.error("Output must be under results/shamsheer")
    datasets = {(domain, split): read_jsonl(root / f"data/processed/{domain}/{split}.jsonl")
                for domain in ("conll2003", *DOMAINS) for split in ("train", "validation", "test")}
    sample_path = root / "results/usman/qwen/bc5cdr_test_sample1000.jsonl"
    sample = read_jsonl(sample_path)
    if len(sample) != 1000 or not set(sample) <= set(datasets[("bc5cdr", "test")]):
        raise ValueError("Expected the fixed 1,000-sentence Qwen BC5CDR sample")
    for sentence_id, sentence in sample.items():
        original = datasets[("bc5cdr", "test")][sentence_id]
        if any(sentence[field] != original[field] for field in ("tokens", "span_tags")):
            raise ValueError(f"Sample differs from original gold: {sentence_id}")
    runs = inventory(root)
    missing = [f"results/moyn/{name}_{seed}" for seed in SEEDS
               for name in ("news_sourceonly_full", "bc5cdr_targetfull_full", "fin_targetfull_full")
               if not (root / f"results/moyn/{name}_{seed}/metrics.json").exists()]
    if missing and not args.allow_missing_baselines:
        raise ValueError(f"Missing RoBERTa baselines: {missing}")
    timing_path = root / "results/jishan/timing.csv"
    with timing_path.open(newline="") as handle:
        timing = {row["run"]: float(row["seconds"]) for row in csv.DictReader(handle)}
    rows, costs, inputs, legacy_checks = [], [], [], 0
    subsets = {}
    full_scores = {}
    seen_costs = set()
    for run in runs:
        predictions = read_jsonl(run.prediction)
        full = datasets[(run.domain, "test")]
        if set(predictions) == set(full):
            views = [("full", full, predictions)]
            if run.domain == "bc5cdr":
                views.append(("shared_1000", sample, {key: predictions[key] for key in sample}))
        elif run.domain == "bc5cdr" and set(predictions) == set(sample):
            views = [("shared_1000", sample, predictions)]
        else:
            raise ValueError(f"Unexpected test IDs: {run.prediction}")
        metadata_path = run.folder / "metrics.json"
        metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
        inputs.append({**file_record(run.prediction, root), "prediction_fingerprint": fingerprint(predictions, "pred_tags"),
                       "run_metadata": metadata,
                       "metadata_file": file_record(metadata_path, root) if metadata_path.exists() else None})
        if run.budget in BUDGETS and run.method != "full_target":
            if run.method in STRATEGIES:
                subset = root / f"results/jishan/subsets/{run.method}/{run.domain}_train_{run.budget}_{run.seed}.jsonl"
            else:
                subset = root / f"results/usman/subsets/{run.domain}_train_{run.budget}_{run.seed}.jsonl"
            if subset not in subsets:
                subset_rows = read_jsonl(subset)
                subsets[subset] = {**file_record(subset, root), "ids": sorted(subset_rows),
                                   "gold_fingerprint": fingerprint(subset_rows, "span_tags")}
        if run.folder not in seen_costs:
            costs.append(run_cost(run, metadata, timing, root))
            seen_costs.add(run.folder)
        for label, gold, selected in views:
            strict = score(gold, selected, bio_policy="repair")
            relaxed = score(gold, selected, bio_policy="repair", span_match="overlap")
            row = {"model": run.model, "method": run.method, "domain": run.domain,
                   "budget": run.budget, "seed": run.seed, "evaluation_set": label,
                   "sentences": len(gold), "gold_fingerprint": strict["gold_fingerprint"],
                   "prediction_file": str(run.prediction.relative_to(root)),
                   "prediction_bio_repairs": strict["repaired_prediction_transitions"]}
            row.update({f"strict_{key}": value for key, value in strict["micro"].items()})
            row.update({f"relaxed_{key}": value for key, value in relaxed["micro"].items()})
            row["f1_difference"] = row["relaxed_f1"] - row["strict_f1"]
            rows.append(row)
            if label == "full":
                full_scores[str(run.prediction.relative_to(root))] = strict
        print(f"Scored {run.model} {run.method} {run.domain} {run.budget} seed {run.seed}", flush=True)
    for directory in ("results/shamsheer/evaluation_2026-10-18/scores", "results/moyn/evaluation_task4/scores"):
        for path in sorted((root / directory).glob("*.json")):
            old = json.loads(path.read_text())
            key = old.get("inputs", {}).get("predictions")
            if key in full_scores:
                current = full_scores[key]
                if old["gold_fingerprint"] != current["gold_fingerprint"] or old["micro"] != current["micro"]:
                    raise ValueError(f"Exact-score regression: {path}")
                legacy_checks += 1
    allocated, accounting = slurm_costs(root)
    costs.extend(allocated)
    sources = [path for folder in ("src", "scripts", "docs") for path in sorted((root / folder).rglob("*"))
               if path.is_file() and path.suffix in (".py", ".sbatch", ".md", ".txt") and "__pycache__" not in path.parts]
    provenance = {"created_utc": datetime.now(timezone.utc).isoformat(),
                  "command": "python -B src/task6_shamsheer.py" + (" --allow-missing-baselines" if args.allow_missing_baselines else ""),
                  "root": str(root), "score_scale": "0_to_1", "bio_policy": "repair",
                  "matching": {"strict": "Exact boundaries", "relaxed": "Maximum one-to-one same-type matching with at least one overlapping original token"},
                  "missing_roberta_baselines": missing, "legacy_exact_reports_reproduced": legacy_checks,
                  "datasets": [{**file_record(root / f"data/processed/{domain}/{split}.jsonl", root),
                                "sentences": len(data), "gold_fingerprint": fingerprint(data, "span_tags")}
                               for (domain, split), data in datasets.items()],
                  "bc5cdr_shared_sample": {**file_record(sample_path, root), "ids": sorted(sample), "gold_fingerprint": fingerprint(sample, "span_tags")},
                  "fin_native_bio_transitions": fin_transitions(datasets),
                  "source_files": [file_record(path, root) for path in sources],
                  "inputs": inputs, "seed_summaries": seed_summaries(rows), "slurm": accounting,
                  "training_subsets": list(subsets.values()),
                  "baseline_submission_commands": [f"sbatch --export=ALL,SEED={seed} scripts/{script}"
                                                   for seed in (43, 44)
                                                   for script in ("moyn_source_only.sbatch", "moyn_target_full.sbatch")],
                  "git_revision": command_output(["git", "-c", f"safe.directory={root}", "rev-parse", "HEAD"], root),
                  "git_status": command_output(["git", "-c", f"safe.directory={root}", "status", "--short"], root),
                  "evaluation_environment": package_versions(),
                  "released_prompt_sources": {str(path.relative_to(root)): path.read_text()
                                              for path in [*sorted((root / "docs").glob("qwen_guideline_*_usman.txt")),
                                                           root / "src/llm_prompts_usman.py"] if path.exists()}}
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "scores.csv", rows)
    write_csv(output / "costs.csv", costs)
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2, allow_nan=False) + "\n")
    print(f"Saved {len(rows)} score rows and {len(costs)} cost rows to {output}")
    print(f"Reproduced {legacy_checks} existing exact-span reports; {len(missing)} baseline folders pending")


if __name__ == "__main__":
    main()
