"""Score NER predictions using exact spans or one-to-one token overlap.

Run with --help for commands. See docs/README_evaluation_shamsheer.md for usage.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

VERSION = "1.0"
METRIC_NAMES = ("precision", "recall", "f1")


def read_jsonl(path):
    """Read sentences into a dictionary keyed by their original IDs."""
    sentences = {}
    with Path(path).open(encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            location = f"{path}:{line_number}"
            if not line.strip():
                raise ValueError(f"{location}: blank lines are not allowed")
            sentence = json.loads(line)
            if not isinstance(sentence, dict):
                raise ValueError(f"{location}: expected a JSON object")

            sentence_id = sentence.get("id")
            if not isinstance(sentence_id, str) or not sentence_id.strip():
                raise ValueError(f"{location}: id must be a nonempty string")
            if sentence_id in sentences:
                raise ValueError(f"{location}: duplicate id {sentence_id!r}")

            tokens = sentence.get("tokens")
            if not isinstance(tokens, list) or not tokens:
                raise ValueError(f"{location}: tokens must be a nonempty list of strings")
            if any(not isinstance(token, str) or not token for token in tokens):
                raise ValueError(f"{location}: tokens must be a nonempty list of strings")

            sentences[sentence_id] = sentence

    if not sentences:
        raise ValueError(f"{path}: empty file")
    return sentences


def spans(tags, *, typed=False, repair=False, context="tags"):
    """Return (type, start, end) spans, with end excluded, and a BIO repair count."""
    if not isinstance(tags, list):
        raise ValueError(f"{context}: tags must be a list")

    entities = set()
    repair_count = 0
    active_type = None
    start_index = None

    # A final O closes an entity that reaches the end of the sentence.
    for index, tag in enumerate(tags + ["O"]):
        if tag == "O":
            prefix, entity_type = "O", None
        elif isinstance(tag, str) and len(tag) > 2 and tag[:2] in ("B-", "I-"):
            prefix, entity_type = tag[0], tag[2:]
            if any(character.isspace() for character in entity_type):
                raise ValueError(f"{context}: invalid tag {tag!r} at token {index}")
            if not typed and entity_type != "ENTITY":
                raise ValueError(
                    f"{context}: shared task requires O/B-ENTITY/I-ENTITY; got {tag!r}"
                )
        else:
            raise ValueError(f"{context}: invalid tag {tag!r} at token {index}")

        if prefix == "I" and active_type != entity_type:
            if not repair:
                raise ValueError(
                    f"{context}: invalid BIO transition {tag!r} at token {index}"
                )
            prefix = "B"
            repair_count += 1

        if active_type is not None and (prefix != "I" or active_type != entity_type):
            entities.add((active_type, start_index, index))
            active_type, start_index = None, None

        if prefix == "B":
            active_type, start_index = entity_type, index

    return entities, repair_count


def row_spans(sentence, field, *, typed=False, repair=False):
    """Check tag alignment before extracting one sentence's entities."""
    tags = sentence.get(field)
    context = f"{sentence['id']} / {field}"
    if not isinstance(tags, list) or len(tags) != len(sentence["tokens"]):
        raise ValueError(f"{context}: tag count must equal original token count")
    return spans(tags, typed=typed, repair=repair, context=context)


def fingerprint(sentences, field):
    """Hash the gold IDs, tokens, and tags, independent of sentence order."""
    digest = hashlib.sha256()
    for sentence_id in sorted(sentences):
        sentence = sentences[sentence_id]
        content = [sentence_id, sentence["tokens"], sentence[field]]
        encoded = json.dumps(content, ensure_ascii=False, separators=(",", ":"))
        digest.update(encoded.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def metrics(tp, fp, fn):
    """Compute entity precision, recall, and F1; use zero for empty denominators."""
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1,
    }


def overlap_matches(expected, predicted):
    """Count a maximum one-to-one matching of same-type overlapping spans."""
    gold = sorted(expected)
    assigned = {}

    def assign(prediction, visited):
        entity_type, start, end = prediction
        for index, (gold_type, gold_start, gold_end) in enumerate(gold):
            if index in visited or entity_type != gold_type:
                continue
            if start >= gold_end or gold_start >= end:
                continue
            visited.add(index)
            if index not in assigned or assign(assigned[index], visited):
                assigned[index] = prediction
                return True
        return False

    return sum(assign(prediction, set()) for prediction in sorted(predicted))


def score(gold, predictions, *, typed=False, bio_policy="strict", span_match="exact"):
    """Match entities within each sentence, keeping the original token positions."""
    if not gold or not predictions:
        raise ValueError("Gold and predictions must both be nonempty")
    missing_ids = set(gold) - set(predictions)
    extra_ids = set(predictions) - set(gold)
    if missing_ids or extra_ids:
        raise ValueError(
            f"ID mismatch: missing={sorted(missing_ids)[:5]}, "
            f"unexpected={sorted(extra_ids)[:5]}"
        )
    if bio_policy not in ("strict", "repair"):
        raise ValueError("Unknown BIO policy")
    if span_match not in ("exact", "overlap"):
        raise ValueError("Unknown span matching policy")

    gold_field = "native_tags" if typed else "span_tags"
    prediction_field = "pred_native_tags" if typed else "pred_tags"
    counts = defaultdict(Counter)
    repair_count = 0
    token_count = 0

    for sentence_id, sentence in gold.items():
        prediction = predictions[sentence_id]
        if sentence["tokens"] != prediction["tokens"]:
            raise ValueError(f"{sentence_id}: tokens differ from gold (including order/case)")

        expected, _ = row_spans(sentence, gold_field, typed=typed)
        predicted, repairs = row_spans(
            prediction, prediction_field, typed=typed, repair=bio_policy == "repair"
        )
        repair_count += repairs
        token_count += len(sentence["tokens"])

        for entity_type in {span[0] for span in expected | predicted}:
            gold_type = {span for span in expected if span[0] == entity_type}
            pred_type = {span for span in predicted if span[0] == entity_type}
            tp = (len(gold_type & pred_type) if span_match == "exact"
                  else overlap_matches(gold_type, pred_type))
            counts[entity_type].update(
                tp=tp, fp=len(pred_type) - tp, fn=len(gold_type) - tp
            )

    per_type = {}
    totals = Counter()
    for entity_type, type_counts in sorted(counts.items()):
        per_type[entity_type] = metrics(
            type_counts["tp"], type_counts["fp"], type_counts["fn"]
        )
        totals.update(type_counts)

    macro = {}
    for name in METRIC_NAMES:
        macro[name] = statistics.mean(row[name] for row in per_type.values()) if per_type else 0.0

    domains = {row["domain"] for row in gold.values() if isinstance(row.get("domain"), str)}
    return {
        "schema_version": VERSION,
        "kind": "ner_score",
        "task": "typed" if typed else "shared_span",
        "domains": sorted(domains),
        "gold_fingerprint": fingerprint(gold, gold_field),
        "sentences": len(gold),
        "tokens": token_count,
        "bio_policy": bio_policy,
        "span_match": span_match,
        "repaired_prediction_transitions": repair_count,
        "micro": metrics(totals["tp"], totals["fp"], totals["fn"]),
        "macro": macro,
        "per_type": per_type,
        "zero_division": 0,
        "score_scale": "0_to_1",
    }


def validate_dataset(path):
    """Check strict BIO tags and the mapping from native types to ENTITY."""
    sentences = read_jsonl(path)
    entity_count = 0
    token_count = 0
    for sentence in sentences.values():
        shared_entities, _ = row_spans(sentence, "span_tags")
        native_entities, _ = row_spans(sentence, "native_tags", typed=True)
        mapped_tags = [
            "O" if tag == "O" else tag[0] + "-ENTITY"
            for tag in sentence["native_tags"]
        ]
        if mapped_tags != sentence["span_tags"]:
            raise ValueError(f"{sentence['id']}: native_tags and span_tags disagree")

        shared_boundaries = {(start, end) for _, start, end in shared_entities}
        native_boundaries = {(start, end) for _, start, end in native_entities}
        if shared_boundaries != native_boundaries:
            raise ValueError(f"{sentence['id']}: mapped entity boundaries disagree")

        entity_count += len(shared_entities)
        token_count += len(sentence["tokens"])

    return {
        "path": str(path), "sentences": len(sentences), "tokens": token_count,
        "entities": entity_count, "gold_fingerprint": fingerprint(sentences, "span_tags"),
        "status": "valid",
    }


def load_score(path):
    """Read a score report for gap recovery or seed summaries."""
    report = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(report, dict):
        raise ValueError(f"{path}: not a supported evaluator score report")
    if report.get("kind") != "ner_score" or report.get("schema_version") != VERSION:
        raise ValueError(f"{path}: not a supported evaluator score report")
    if report.get("span_match", "exact") not in ("exact", "overlap"):
        raise ValueError(f"{path}: unknown span matching policy")

    required_fields = ("gold_fingerprint", "task", "bio_policy", "sentences", "tokens", "run")
    for field in required_fields:
        if field not in report:
            raise ValueError(f"{path}: missing report field {field}")
    if not isinstance(report["run"], dict) or not isinstance(report.get("micro"), dict):
        raise ValueError(f"{path}: invalid run or micro metrics object")

    for name in METRIC_NAMES:
        value = report["micro"].get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{path}: invalid micro {name}")
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{path}: invalid micro {name}")
    return report


def require_comparable(reports):
    if not reports:
        raise ValueError("At least one score report is required")
    fields = ("gold_fingerprint", "task", "bio_policy", "sentences", "tokens")
    for field in fields:
        if any(report[field] != reports[0][field] for report in reports[1:]):
            raise ValueError(f"Reports are not comparable: different {field}")
    if any(report.get("span_match", "exact") != reports[0].get("span_match", "exact")
           for report in reports[1:]):
        raise ValueError("Reports are not comparable: different span_match")


def recovery(source, adapted, full):
    """Measure the fraction of the target F1 gap recovered by adaptation."""
    require_comparable([source, adapted, full])
    source_f1 = source["micro"]["f1"]
    adapted_f1 = adapted["micro"]["f1"]
    full_target_f1 = full["micro"]["f1"]
    gap = full_target_f1 - source_f1
    recovered_fraction = (adapted_f1 - source_f1) / gap if gap > 0 else None
    return {
        "kind": "gap_recovery", "schema_version": VERSION,
        "gold_fingerprint": source["gold_fingerprint"], "task": source["task"],
        "span_match": source.get("span_match", "exact"),
        "source_f1": source_f1, "adapted_f1": adapted_f1,
        "full_target_f1": full_target_f1, "gap": gap,
        "recovery": recovered_fraction,
        "status": "defined" if gap > 0 else "undefined_nonpositive_reference_gap",
        "note": "Recovery can be negative or greater than 1; values are not clipped.",
    }


def summarize(reports):
    """Group runs by method and budget, then average their scores across seeds."""
    require_comparable(reports)
    groups = {}
    for report in reports:
        run = report["run"]
        if not run.get("method") or run.get("seed") is None:
            raise ValueError("Each report needs method and seed metadata for summarization")
        group_key = (run["method"], run.get("budget"))
        seed_reports = groups.setdefault(group_key, {})
        if run["seed"] in seed_reports:
            raise ValueError(f"Duplicate seed {run['seed']} for {group_key}")
        seed_reports[run["seed"]] = report

    summaries = []
    for method, budget in sorted(groups, key=lambda key: (key[0], str(key[1]))):
        seed_reports = groups[(method, budget)]
        averaged_metrics = {}
        for name in METRIC_NAMES:
            values = [report["micro"][name] for report in seed_reports.values()]
            averaged_metrics[name] = {
                "mean": statistics.mean(values),
                "sample_std": statistics.stdev(values) if len(values) > 1 else None,
            }
        summaries.append({
            "method": method, "budget": budget, "n": len(seed_reports),
            "seeds": sorted(seed_reports), "micro": averaged_metrics,
        })
    return {
        "kind": "seed_summary", "schema_version": VERSION,
        "gold_fingerprint": reports[0]["gold_fingerprint"], "groups": summaries,
        "span_match": reports[0].get("span_match", "exact"),
        "note": "Mean and sample standard deviation across seeds, computed from each run's scores.",
    }


def write_report(report, path):
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    output.write_text(text + "\n", encoding="utf-8")


def check_output_path(output, inputs):
    output_path = Path(output).resolve()
    if any(Path(path).resolve() == output_path for path in inputs):
        raise ValueError("Output must not overwrite an input file")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    scoring = commands.add_parser("score", help="Score exact or overlapping entity spans")
    scoring.add_argument("--gold", required=True)
    scoring.add_argument("--pred", required=True)
    scoring.add_argument("--output", required=True)
    scoring.add_argument(
        "--typed", action="store_true", help="Use native_tags and pred_native_tags"
    )
    scoring.add_argument("--bio-policy", choices=("strict", "repair"), default="strict")
    scoring.add_argument("--span-match", choices=("exact", "overlap"), default="exact",
                         help="Overlap gives full credit to one-to-one overlapping spans")
    scoring.add_argument("--method", required=True)
    scoring.add_argument(
        "--budget", type=int, help="Labeled target training sentences; source-only=0"
    )
    scoring.add_argument("--seed", type=int)
    scoring.add_argument("--checkpoint", help="Model or checkpoint identifier")

    validation = commands.add_parser("validate", help="Check processed gold data")
    validation.add_argument("--input", nargs="+", required=True)
    validation.add_argument("--output", required=True)

    recovering = commands.add_parser("recovery", help="Calculate target-domain gap recovery")
    recovering.add_argument("--source", required=True)
    recovering.add_argument("--adapted", required=True)
    recovering.add_argument("--full-target", required=True)
    recovering.add_argument("--output", required=True)

    summary = commands.add_parser("summarize", help="Average scores across seeds")
    summary.add_argument("--input", nargs="+", required=True)
    summary.add_argument("--output", required=True)
    return parser


def run_command(args):
    if args.command == "score":
        check_output_path(args.output, [args.gold, args.pred])
        if args.budget is not None and args.budget < 0:
            raise ValueError("Budget must be nonnegative")
        result = score(
            read_jsonl(args.gold), read_jsonl(args.pred),
            typed=args.typed, bio_policy=args.bio_policy,
            span_match=args.span_match,
        )
        result["run"] = {
            "method": args.method, "budget": args.budget,
            "seed": args.seed, "checkpoint": args.checkpoint,
        }
        result["inputs"] = {"gold": args.gold, "predictions": args.pred}
        return result

    if args.command == "validate":
        check_output_path(args.output, args.input)
        return {
            "kind": "dataset_validation", "schema_version": VERSION,
            "files": [validate_dataset(path) for path in args.input],
        }

    if args.command == "recovery":
        check_output_path(args.output, [args.source, args.adapted, args.full_target])
        result = recovery(
            load_score(args.source), load_score(args.adapted), load_score(args.full_target)
        )
        result["inputs"] = {
            "source": args.source, "adapted": args.adapted, "full_target": args.full_target,
        }
        return result

    check_output_path(args.output, args.input)
    return summarize([load_score(path) for path in args.input])


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        result = run_command(args)
        write_report(result, args.output)
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    except (ValueError, OSError, KeyError, TypeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

