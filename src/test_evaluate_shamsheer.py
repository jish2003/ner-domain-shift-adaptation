"""Tests for span scoring, input validation, and command-line usage.

Run: python -m unittest discover -s src -p test_evaluate_shamsheer.py -v
"""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import check_team_data_shamsheer as team
from evaluate_shamsheer import (
    fingerprint,
    load_score,
    overlap_matches,
    read_jsonl,
    recovery,
    score,
    spans,
    summarize,
    validate_dataset,
)


def make_sentence(tags, sentence_id="s1"):
    return {
        "id": sentence_id,
        "tokens": [f"word_{index}" for index in range(len(tags))],
        "span_tags": tags,
        "native_tags": [tag.replace("ENTITY", "ORG") for tag in tags],
    }


def by_id(sentence):
    return {sentence["id"]: sentence}


def make_prediction(sentence, tags=None):
    return {
        "id": sentence["id"],
        "tokens": sentence["tokens"],
        "pred_tags": sentence["span_tags"] if tags is None else tags,
    }


def make_score_report(f1, seed=1, method="fewshot", budget=10):
    return {
        "schema_version": "1.0",
        "kind": "ner_score",
        "gold_fingerprint": "same-test",
        "task": "shared_span",
        "bio_policy": "strict",
        "sentences": 5,
        "tokens": 20,
        "micro": {"precision": f1, "recall": f1, "f1": f1},
        "run": {"seed": seed, "method": method, "budget": budget},
    }


class SpanTests(unittest.TestCase):
    def test_multi_token_adjacent_and_final_entities(self):
        tags = ["B-ENTITY", "I-ENTITY", "B-ENTITY", "O", "B-ENTITY"]
        entities, repairs = spans(tags)

        self.assertEqual(entities, {("ENTITY", 0, 2), ("ENTITY", 2, 3), ("ENTITY", 4, 5)})
        self.assertEqual(repairs, 0)

    def test_invalid_transitions_strict_and_explicit_repair(self):
        with self.assertRaisesRegex(ValueError, "BIO transition"):
            spans(["O", "I-ENTITY"])

        entities, repairs = spans(["O", "I-ENTITY"], repair=True)
        self.assertEqual(entities, {("ENTITY", 1, 2)})
        self.assertEqual(repairs, 1)

        entities, repairs = spans(["B-ORG", "I-PER"], typed=True, repair=True)
        self.assertEqual(entities, {("ORG", 0, 1), ("PER", 1, 2)})
        self.assertEqual(repairs, 1)

    def test_bad_tag_and_native_tags_rejected_in_shared_mode(self):
        invalid_sequences = [["ENTITY"], [1], ["B-"], ["B-ORG"], ["B-EN TITY"]]
        for tags in invalid_sequences:
            with self.subTest(tags=tags), self.assertRaises(ValueError):
                spans(tags)

    def test_all_o(self):
        self.assertEqual(spans(["O", "O"]), (set(), 0))

    def test_random_bio_roundtrip_against_known_spans(self):
        random_generator = random.Random(544)
        for _ in range(200):
            tags = ["O"] * 25
            expected_spans = set()
            index = 0
            while index < len(tags):
                if random_generator.random() < 0.4:
                    end = min(index + random_generator.randint(1, 4), len(tags))
                    tags[index] = "B-ENTITY"
                    tags[index + 1:end] = ["I-ENTITY"] * (end - index - 1)
                    expected_spans.add(("ENTITY", index, end))
                    index = end
                else:
                    index += 1
            self.assertEqual(spans(tags)[0], expected_spans)


class ScoringTests(unittest.TestCase):
    def assert_entity_counts(self, result, tp, fp, fn):
        self.assertEqual(result["micro"]["tp"], tp)
        self.assertEqual(result["micro"]["fp"], fp)
        self.assertEqual(result["micro"]["fn"], fn)

    def test_perfect(self):
        gold = make_sentence(["B-ENTITY", "I-ENTITY", "O", "B-ENTITY"])
        result = score(by_id(gold), by_id(make_prediction(gold)))

        self.assert_entity_counts(result, tp=2, fp=0, fn=0)
        self.assertEqual(result["micro"]["precision"], 1)
        self.assertEqual(result["micro"]["recall"], 1)
        self.assertEqual(result["micro"]["f1"], 1)

    def test_hand_calculated_partial_match(self):
        gold = make_sentence(["B-ENTITY", "I-ENTITY", "O", "B-ENTITY", "O", "O"])
        prediction = make_prediction(
            gold, ["B-ENTITY", "I-ENTITY", "O", "O", "O", "B-ENTITY"]
        )
        result = score(by_id(gold), by_id(prediction))

        self.assert_entity_counts(result, tp=1, fp=1, fn=1)
        self.assertEqual(result["micro"]["precision"], 0.5)
        self.assertEqual(result["micro"]["recall"], 0.5)
        self.assertEqual(result["micro"]["f1"], 0.5)

    def test_boundary_error_is_fp_and_fn(self):
        gold = make_sentence(["B-ENTITY", "I-ENTITY"])
        prediction = make_prediction(gold, ["B-ENTITY", "O"])
        result = score(by_id(gold), by_id(prediction))

        self.assert_entity_counts(result, tp=0, fp=1, fn=1)
        self.assertEqual(result["micro"]["f1"], 0)

    def test_missed_entities(self):
        gold = make_sentence(["B-ENTITY", "O"])
        prediction = make_prediction(gold, ["O", "O"])
        result = score(by_id(gold), by_id(prediction))

        self.assert_entity_counts(result, tp=0, fp=0, fn=1)
        self.assertEqual(result["micro"]["recall"], 0)

    def test_no_entity_sentences_count_false_positives(self):
        gold = make_sentence(["O", "O"])
        prediction = make_prediction(gold, ["B-ENTITY", "O"])
        result = score(by_id(gold), by_id(prediction))

        self.assert_entity_counts(result, tp=0, fp=1, fn=0)
        self.assertEqual(result["micro"]["f1"], 0)

        empty_result = score(by_id(gold), by_id(make_prediction(gold)))
        self.assertEqual(empty_result["micro"]["f1"], 0)

    def test_sentences_do_not_merge_or_share_spans(self):
        first = make_sentence(["B-ENTITY"], "a")
        second = make_sentence(["O"], "b")
        gold = {"a": first, "b": second}
        predictions = {
            "a": make_prediction(first, ["O"]),
            "b": make_prediction(second, ["B-ENTITY"]),
        }
        result = score(gold, predictions)

        self.assert_entity_counts(result, tp=0, fp=1, fn=1)

    def test_reordered_records_and_fingerprint(self):
        sentences = [make_sentence(["B-ENTITY"], "a"), make_sentence(["O"], "b")]
        gold = {sentence["id"]: sentence for sentence in sentences}
        reversed_gold = dict(reversed(list(gold.items())))
        predictions = {
            sentence["id"]: make_prediction(sentence)
            for sentence in reversed(sentences)
        }

        self.assertEqual(
            fingerprint(gold, "span_tags"),
            fingerprint(reversed_gold, "span_tags"),
        )
        self.assertEqual(score(gold, predictions)["micro"]["f1"], 1)

    def test_ids_tokens_and_lengths_fail(self):
        gold = make_sentence(["B-ENTITY", "O"])
        invalid_predictions = [
            {"id": "wrong", "tokens": gold["tokens"], "pred_tags": gold["span_tags"]},
            {"id": "s1", "tokens": ["different", "word_1"], "pred_tags": gold["span_tags"]},
            {"id": "s1", "tokens": gold["tokens"], "pred_tags": ["O"]},
        ]
        for prediction in invalid_predictions:
            with self.subTest(prediction=prediction), self.assertRaises(ValueError):
                score(by_id(gold), by_id(prediction))

    def test_missing_sentence_fails(self):
        first = make_sentence(["O"], "a")
        second = make_sentence(["O"], "b")
        with self.assertRaisesRegex(ValueError, "ID mismatch"):
            score({"a": first, "b": second}, by_id(make_prediction(first)))

    def test_gold_cannot_be_repaired(self):
        gold = make_sentence(["I-ENTITY"])
        with self.assertRaisesRegex(ValueError, "BIO transition"):
            score(by_id(gold), by_id(make_prediction(gold)), bio_policy="repair")

    def test_pred_repair_reported(self):
        gold = make_sentence(["B-ENTITY"])
        prediction = make_prediction(gold, ["I-ENTITY"])
        result = score(by_id(gold), by_id(prediction), bio_policy="repair")

        self.assertEqual(result["repaired_prediction_transitions"], 1)
        self.assertEqual(result["micro"]["f1"], 1)

    def test_typed_confusion_and_macro(self):
        gold = {
            "id": "s1",
            "tokens": ["Alice", "Acme", "Paris"],
            "native_tags": ["B-PER", "B-ORG", "B-LOC"],
        }
        prediction = {
            "id": "s1",
            "tokens": gold["tokens"],
            "pred_native_tags": ["B-PER", "B-PER", "O"],
        }
        result = score(by_id(gold), by_id(prediction), typed=True)

        self.assert_entity_counts(result, tp=1, fp=1, fn=2)
        self.assertEqual(result["micro"]["precision"], 0.5)
        self.assertAlmostEqual(result["micro"]["recall"], 1 / 3)
        self.assertAlmostEqual(result["micro"]["f1"], 0.4)
        self.assertAlmostEqual(result["macro"]["f1"], (2 / 3) / 3)


class ReportTests(unittest.TestCase):
    def test_gap_recovery_and_unclipped_values(self):
        source = make_score_report(0.2)
        full_target = make_score_report(0.8)
        halfway = recovery(source, make_score_report(0.5), full_target)
        worse_than_source = recovery(source, make_score_report(0.1), full_target)
        better_than_full_target = recovery(source, make_score_report(0.9), full_target)

        self.assertAlmostEqual(halfway["recovery"], 0.5)
        self.assertLess(worse_than_source["recovery"], 0)
        self.assertGreater(better_than_full_target["recovery"], 1)

    def test_nonpositive_gap_is_undefined(self):
        for full_target_f1 in (0.2, 0.1):
            result = recovery(
                make_score_report(0.2),
                make_score_report(0.5),
                make_score_report(full_target_f1),
            )
            self.assertIsNone(result["recovery"])

    def test_different_test_or_policy_cannot_be_combined(self):
        changed_fields = [
            ("gold_fingerprint", "other"),
            ("task", "typed"),
            ("bio_policy", "repair"),
        ]
        for field, value in changed_fields:
            adapted = make_score_report(0.5)
            adapted[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                recovery(make_score_report(0.2), adapted, make_score_report(0.8))

    def test_seed_mean_and_sample_std(self):
        reports = [
            make_score_report(0.2, seed=1),
            make_score_report(0.4, seed=2),
            make_score_report(0.6, seed=3),
        ]
        group = summarize(reports)["groups"][0]
        self.assertAlmostEqual(group["micro"]["f1"]["mean"], 0.4)
        self.assertAlmostEqual(group["micro"]["f1"]["sample_std"], 0.2)

        single_run = summarize([make_score_report(0.2)])["groups"][0]
        self.assertIsNone(single_run["micro"]["f1"]["sample_std"])

    def test_duplicate_seeds_fail(self):
        with self.assertRaisesRegex(ValueError, "Duplicate seed"):
            summarize([make_score_report(0.2), make_score_report(0.4)])


class OverlapTests(unittest.TestCase):
    def test_partial_overlap_and_touching_spans(self):
        gold = make_sentence(["B-ENTITY", "I-ENTITY", "O", "O"])
        pred = make_prediction(gold, ["O", "B-ENTITY", "I-ENTITY", "O"])
        self.assertEqual(score(by_id(gold), by_id(pred))["micro"]["f1"], 0)
        self.assertEqual(score(by_id(gold), by_id(pred), span_match="overlap")["micro"]["f1"], 1)
        pred["pred_tags"] = ["O", "O", "B-ENTITY", "O"]
        self.assertEqual(score(by_id(gold), by_id(pred), span_match="overlap")["micro"]["tp"], 0)

    def test_merged_and_split_predictions_cannot_double_count(self):
        gold = make_sentence(["B-ENTITY", "I-ENTITY", "B-ENTITY", "I-ENTITY"])
        pred = make_prediction(gold, ["B-ENTITY", "I-ENTITY", "I-ENTITY", "I-ENTITY"])
        result = score(by_id(gold), by_id(pred), span_match="overlap")["micro"]
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 0, 1))
        result = score(by_id(make_sentence(pred["pred_tags"])),
                       by_id(make_prediction(gold)), span_match="overlap")["micro"]
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 1, 0))

    def test_matching_can_reassign_an_earlier_pair(self):
        gold = {("ENTITY", 0, 3), ("ENTITY", 3, 5)}
        pred = {("ENTITY", 0, 4), ("ENTITY", 1, 2)}
        self.assertEqual(overlap_matches(gold, pred), 2)
        self.assertEqual(overlap_matches(gold, {("ORG", 0, 5)}), 0)

    def test_overlap_policy_cannot_be_mixed_with_legacy_exact_reports(self):
        exact = make_score_report(0.5)
        explicit_exact = make_score_report(0.5, seed=2)
        explicit_exact["span_match"] = "exact"
        self.assertEqual(summarize([exact, explicit_exact])["span_match"], "exact")
        overlap = make_score_report(0.7, seed=3)
        overlap["span_match"] = "overlap"
        with self.assertRaisesRegex(ValueError, "span_match"):
            summarize([exact, overlap])
        with self.assertRaisesRegex(ValueError, "span_match"):
            recovery(exact, overlap, make_score_report(0.9))

    def test_matching_policy_and_empty_predictions(self):
        gold = make_sentence(["O", "O"])
        pred = make_prediction(gold)
        self.assertEqual(score(by_id(gold), by_id(pred), span_match="overlap")["micro"]["f1"], 0)
        with self.assertRaisesRegex(ValueError, "span matching"):
            score(by_id(gold), by_id(pred), span_match="unknown")


class FileAndCliTests(unittest.TestCase):
    def setUp(self):
        temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(temporary_directory.name)
        self.addCleanup(temporary_directory.cleanup)

    def write_jsonl(self, name, sentences):
        path = self.root / name
        text = "".join(json.dumps(sentence) + "\n" for sentence in sentences)
        path.write_text(text, encoding="utf-8")
        return path

    def run_cli(self, *arguments):
        script = Path(__file__).with_name("evaluate_shamsheer.py")
        command = [sys.executable, str(script), *map(str, arguments)]
        return subprocess.run(command, capture_output=True, text=True)

    def run_small_team_check(self):
        with patch.dict(team.EXPECTED, {"demo": {"test": 1}}, clear=True):
            with redirect_stdout(StringIO()):
                return team.run(self.root)

    def write_team_sentence(self, sentence):
        directory = self.root / "data" / "processed" / "demo"
        directory.mkdir(parents=True)
        path = directory / "test.jsonl"
        path.write_text(json.dumps(sentence) + "\n", encoding="utf-8")

    def test_bad_jsonl_duplicate_ids_and_empty_file(self):
        sentence = make_sentence(["O"])
        invalid_files = [
            [],
            [sentence, sentence],
            [{"id": "s", "tokens": []}],
            [{"id": 4, "tokens": ["x"]}],
            [[1, 2]],
        ]
        for sentences in invalid_files:
            with self.subTest(sentences=sentences), self.assertRaises(ValueError):
                read_jsonl(self.write_jsonl("bad.jsonl", sentences))

        blank_file = self.root / "blank.jsonl"
        blank_file.write_text("\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "blank"):
            read_jsonl(blank_file)

    def test_dataset_audit_and_mapping_mismatch(self):
        gold = make_sentence(["B-ENTITY", "I-ENTITY", "O"])
        path = self.write_jsonl("gold.jsonl", [gold])
        self.assertEqual(validate_dataset(path)["entities"], 1)

        gold["native_tags"][1] = "O"
        with self.assertRaisesRegex(ValueError, "disagree"):
            validate_dataset(self.write_jsonl("bad.jsonl", [gold]))

    def test_cli_score_and_input_protection(self):
        gold = make_sentence(["B-ENTITY", "O"])
        gold_path = self.write_jsonl("gold.jsonl", [gold])
        prediction_path = self.write_jsonl("pred.jsonl", [make_prediction(gold)])
        output = self.root / "score.json"
        arguments = [
            "score", "--gold", gold_path, "--pred", prediction_path,
            "--method", "synthetic_selfcheck", "--seed", "1", "--output", output,
        ]

        process = self.run_cli(*arguments)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(json.loads(output.read_text())["micro"]["f1"], 1)

        arguments[-1] = gold_path
        process = self.run_cli(*arguments)
        self.assertEqual(process.returncode, 2)
        self.assertIn("overwrite", process.stderr)

    def test_all_cli_commands(self):
        gold_path = self.write_jsonl("gold.jsonl", [make_sentence(["B-ENTITY"])])
        source_path = self.root / "source.json"
        adapted_path = self.root / "adapted.json"
        full_target_path = self.root / "full_target.json"
        reports = [
            (source_path, 0.2, 1),
            (adapted_path, 0.5, 2),
            (full_target_path, 0.8, 3),
        ]
        for path, f1, seed in reports:
            path.write_text(json.dumps(make_score_report(f1, seed)), encoding="utf-8")

        commands = [
            ["validate", "--input", gold_path],
            ["recovery", "--source", source_path, "--adapted", adapted_path,
             "--full-target", full_target_path],
            ["summarize", "--input", source_path, adapted_path, full_target_path],
        ]
        for index, arguments in enumerate(commands):
            output = self.root / f"output_{index}.json"
            process = self.run_cli(*arguments, "--output", output)
            self.assertEqual(process.returncode, 0, process.stderr)
            self.assertTrue(output.exists())

    def test_cli_overlap(self):
        gold = make_sentence(["B-ENTITY", "I-ENTITY", "O"])
        gold_path = self.write_jsonl("gold.jsonl", [gold])
        pred_path = self.write_jsonl("pred.jsonl", [make_prediction(gold, ["O", "B-ENTITY", "O"])])
        output = self.root / "overlap.json"
        process = self.run_cli("score", "--gold", gold_path, "--pred", pred_path,
                               "--method", "test", "--span-match", "overlap", "--output", output)
        self.assertEqual(process.returncode, 0, process.stderr)
        report = json.loads(output.read_text())
        self.assertEqual(report["span_match"], "overlap")
        self.assertEqual(report["micro"]["f1"], 1)

    def test_invalid_score_reports_fail_clearly(self):
        invalid_number = make_score_report(0.5)
        invalid_number["micro"] = {"f1": float("nan")}
        for report in [[], {"kind": "ner_score"}, invalid_number]:
            path = self.root / "bad_report.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            with self.subTest(report=report), self.assertRaises(ValueError):
                load_score(path)

    def test_empty_summary_fails_clearly(self):
        with self.assertRaisesRegex(ValueError, "At least one"):
            summarize([])

    def test_team_check_runner_on_small_corpus(self):
        self.write_team_sentence(make_sentence(["B-ENTITY", "I-ENTITY", "O"]))
        result = self.run_small_team_check()

        self.assertTrue(result["passed"])
        self.assertEqual(result["total_sentences"], 1)
        self.assertEqual(result["files"][0]["selfcheck_shared_f1"], 1)

    def test_team_check_runner_records_missing_file(self):
        result = self.run_small_team_check()

        self.assertFalse(result["passed"])
        self.assertEqual(result["files"][0]["status"], "failed")

    def test_team_check_preserves_native_annotation_warning(self):
        sentence = make_sentence(["B-ENTITY", "I-ENTITY"])
        sentence["native_tags"] = ["B-PER", "I-ORG"]
        self.write_team_sentence(sentence)
        result = self.run_small_team_check()

        self.assertFalse(result["passed"])
        self.assertTrue(result["shared_checks_passed"])
        self.assertEqual(result["files"][0]["status"], "native_annotations_flagged")
        self.assertIsNone(result["files"][0]["selfcheck_typed_f1"])


if __name__ == "__main__":
    unittest.main()
