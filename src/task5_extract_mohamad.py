import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from error_analysis_task1 import (
    load, errors_for, surface_set,
    seen_unseen_recall, write_sample
)

OUT = ROOT / "results/mohamad/task5/matched_bc5cdr"
GOLD = OUT / "gold_bc5cdr_test.jsonl"

RUNS = {
    "roberta_source_only": (
        OUT / "predictions_roberta_source_only.jsonl",
        ROOT / "data/processed/conll2003/train.jsonl"
    ),
    "roberta_10_42": (
        OUT / "predictions_roberta_10_42.jsonl",
        ROOT / "results/usman/subsets/bc5cdr_train_10_42.jsonl"
    ),
    "gliner_zeroshot": (
        OUT / "predictions_gliner_zeroshot.jsonl",
        ROOT / "data/processed/conll2003/train.jsonl"
    ),
    "gliner_10_42": (
        OUT / "predictions_gliner_10_42.jsonl",
        ROOT / "results/usman/subsets/bc5cdr_train_10_42.jsonl"
    ),
    "qwen_zeroshot": (
        ROOT / "results/usman/qwen/bc5cdr_qwen_zeroshot_42/predictions_bc5cdr_test.jsonl",
        ROOT / "data/processed/conll2003/train.jsonl"
    ),
    "qwen_10_42": (
        ROOT / "results/usman/qwen/bc5cdr_qwen_demos10_42/predictions_bc5cdr_test.jsonl",
        ROOT / "results/usman/subsets/bc5cdr_train_10_42.jsonl"
    ),
}


def main():
    gold = load(GOLD)
    summary = {"counts": {}, "seen_unseen": {}}

    for name, (pred_path, train_path) in RUNS.items():
        errors, stats = errors_for(gold, pred_path)

        precision = stats["tp"] / stats["pred"] if stats["pred"] else 0
        recall = stats["tp"] / stats["gold"] if stats["gold"] else 0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        stats = dict(
            stats,
            precision=round(precision, 4),
            recall=round(recall, 4),
            f1=round(f1, 4)
        )

        key = f"bc5cdr/{name}"
        summary["counts"][key] = stats

        seen = surface_set(load(train_path))
        summary["seen_unseen"][key] = seen_unseen_recall(
            gold, pred_path, seen
        )

        write_sample(
            errors,
            OUT / f"errors_bc5cdr_{name}.csv"
        )

        print(
            f"{name:22} "
            f"F1={f1 * 100:.2f} "
            f"FN={stats['fn']} "
            f"FP={stats['fp']} "
            f"Boundary={stats['boundary']}"
        )

    with (OUT / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved results to {OUT}")


if __name__ == "__main__":
    main()
