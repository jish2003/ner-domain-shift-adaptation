"""Check the evaluator against the team's processed datasets.

These checks use gold tags and generated predictions to test the scoring code.
"""

import argparse
import hashlib
from pathlib import Path
import random
import sys

import evaluate_shamsheer as evaluator

EXPECTED = {
    "conll2003": {"train": 14041, "validation": 3250, "test": 3453},
    "bc5cdr": {"train": 5228, "validation": 5330, "test": 5865},
    "fin": {"train": 1018, "validation": 150, "test": 305},
}


def load_seqeval():
    """Use seqeval as a reference scorer when the environment includes it."""
    try:
        from seqeval.metrics import precision_score, recall_score, f1_score
        from seqeval.scheme import IOB2
    except ImportError:
        return None
    return {
        "precision": precision_score,
        "recall": recall_score,
        "f1": f1_score,
        "scheme": IOB2,
    }


def find_native_bio_issues(sentences):
    issues = []
    for sentence in sentences.values():
        tags = sentence.get("native_tags")
        if not isinstance(tags, list):
            continue

        previous_type = None
        for index, tag in enumerate(tags):
            if not isinstance(tag, str):
                previous_type = None
                continue
            if tag.startswith("I-") and previous_type != tag[2:]:
                issues.append({
                    "id": sentence["id"],
                    "token_index": index,
                    "previous_tag": tags[index - 1] if index else None,
                    "tag": tag,
                })
            previous_type = None if tag == "O" else tag[2:]
    return issues


def check_native_labels(gold, predictions, path):
    try:
        evaluator.validate_dataset(path)
        result = evaluator.score(gold, predictions, typed=True)
        if result["micro"]["f1"] != 1:
            raise ValueError("Typed gold-against-itself F1 should be 1")
        return {"selfcheck_typed_f1": result["micro"]["f1"]}
    except ValueError as error:
        return {
            "selfcheck_typed_f1": None,
            "native_validation_error": str(error),
            "native_bio_issues": find_native_bio_issues(gold),
        }


def make_perturbed_predictions(gold):
    """Create repeatable missed entities, boundary errors, and extra entities."""
    random_generator = random.Random(544)
    predictions = {}

    for sentence_number, (sentence_id, sentence) in enumerate(gold.items()):
        tags = ["O"] * len(sentence["tokens"])
        gold_entities, _ = evaluator.row_spans(sentence, "span_tags")

        for _, start, end in sorted(gold_entities):
            if random_generator.random() < 0.5:
                continue
            if end - start > 1 and random_generator.random() < 0.5:
                end -= 1
            tags[start] = "B-ENTITY"
            tags[start + 1:end] = ["I-ENTITY"] * (end - start - 1)

        # Add a false positive to some sentences with an O token.
        if sentence_number % 10 == 0:
            for index, tag in enumerate(sentence["span_tags"]):
                if tag == "O":
                    tags[index] = "B-ENTITY"
                    break

        predictions[sentence_id] = {
            "id": sentence_id,
            "tokens": sentence["tokens"],
            "pred_tags": tags,
        }
    return predictions


def compare_with_seqeval(gold, predictions, measured, reference_scorer):
    true_tags = [sentence["span_tags"] for sentence in gold.values()]
    predicted_tags = [predictions[sentence_id]["pred_tags"] for sentence_id in gold]
    reference_scores = {}

    for name in evaluator.METRIC_NAMES:
        metric = reference_scorer[name]
        reference_scores[name] = metric(
            true_tags, predicted_tags,
            mode="strict", scheme=reference_scorer["scheme"], zero_division=0,
        )
        if abs(measured["micro"][name] - reference_scores[name]) >= 1e-12:
            raise ValueError(f"{name} differs from the seqeval reference score")
    return reference_scores


def check_split(path, expected_count, split, reference_scorer):
    gold = evaluator.read_jsonl(path)
    if len(gold) != expected_count:
        raise ValueError("Sentence count differs from team inventory")

    # Reverse the records to check that scoring uses IDs rather than file order.
    perfect_predictions = {}
    for sentence_id, sentence in reversed(list(gold.items())):
        perfect_predictions[sentence_id] = {
            "id": sentence_id,
            "tokens": sentence["tokens"],
            "pred_tags": sentence["span_tags"],
            "pred_native_tags": sentence["native_tags"],
        }

    shared_result = evaluator.score(gold, perfect_predictions)
    entity_count = shared_result["micro"]["tp"]
    if entity_count == 0 or shared_result["micro"]["f1"] != 1:
        raise ValueError("Shared gold-against-itself F1 should be 1 for this split")

    result = {
        "sentences": len(gold),
        "entities": entity_count,
        "tokens": shared_result["tokens"],
        "gold_fingerprint": shared_result["gold_fingerprint"],
        "selfcheck_shared_f1": shared_result["micro"]["f1"],
    }
    result.update(check_native_labels(gold, perfect_predictions, path))

    all_o_predictions = {}
    for sentence_id, sentence in gold.items():
        all_o_predictions[sentence_id] = {
            "id": sentence_id,
            "tokens": sentence["tokens"],
            "pred_tags": ["O"] * len(sentence["tokens"]),
        }
    all_o_result = evaluator.score(gold, all_o_predictions)
    all_o_counts = all_o_result["micro"]
    if all_o_counts["tp"] != 0 or all_o_counts["fp"] != 0:
        raise ValueError("All-O predictions should have no correct or extra entities")
    if all_o_counts["fn"] != entity_count:
        raise ValueError("All-O predictions should miss every gold entity")
    result["all_o_f1"] = all_o_counts["f1"]

    if split == "test":
        changed_predictions = make_perturbed_predictions(gold)
        measured = evaluator.score(gold, changed_predictions)
        result["fabricated_perturbation_micro"] = measured["micro"]
        if reference_scorer is not None:
            result["seqeval_reference"] = compare_with_seqeval(
                gold, changed_predictions, measured, reference_scorer
            )
            result["seqeval_match"] = True

    result["file_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    result["shared_checks_passed"] = True
    result["status"] = (
        "native_annotations_flagged" if "native_validation_error" in result else "passed"
    )
    return result


def run(root):
    root = Path(root)
    reference_scorer = load_seqeval()
    report = {
        "kind": "team_dataset_evaluator_checks",
        "files": [],
        "note": "Evaluator checks using gold tags and generated predictions.",
        "seqeval_available": reference_scorer is not None,
    }

    for domain, splits in EXPECTED.items():
        for split, expected_count in splits.items():
            relative_path = f"data/processed/{domain}/{split}.jsonl"
            path = root / relative_path
            result = {"file": relative_path, "expected_sentences": expected_count}
            try:
                result.update(check_split(path, expected_count, split, reference_scorer))
            except (ValueError, OSError, KeyError, TypeError) as error:
                result.update({
                    "status": "failed",
                    "shared_checks_passed": False,
                    "error": str(error),
                })

            report["files"].append(result)
            detail = result.get("error", result.get("native_validation_error", ""))
            print(
                f"{domain}/{split}: {result['status']} "
                f"sentences={result.get('sentences', '?')} "
                f"entities={result.get('entities', '?')} {detail}",
                flush=True,
            )

    report["passed"] = all(result["status"] == "passed" for result in report["files"])
    report["shared_checks_passed"] = all(
        result["shared_checks_passed"] for result in report["files"]
    )
    report["total_sentences"] = sum(result.get("sentences", 0) for result in report["files"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--output", default="results/shamsheer/team_dataset_checks.json")
    args = parser.parse_args()

    report = run(args.root)
    evaluator.write_report(report, args.output)
    print(
        f"Shared-span checks passed: {report['shared_checks_passed']}; "
        f"all checks passed: {report['passed']}; report: {args.output}"
    )
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    sys.exit(main())
