import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "results/mohamad/task5"

SOURCES = [
    ("BC5CDR", "RoBERTa", BASE / "matched_bc5cdr", ["roberta_source_only", "roberta_10_42"]),
    ("BC5CDR", "GLiNER", BASE / "matched_bc5cdr", ["gliner_zeroshot", "gliner_10_42"]),
    ("BC5CDR", "Qwen", BASE / "matched_bc5cdr", ["qwen_zeroshot", "qwen_10_42"]),
    ("FIN", "RoBERTa", ROOT / "results/kaimal/task1", ["source_only", "fewshot10_42"]),
    ("FIN", "GLiNER", BASE, ["gliner_zeroshot", "gliner_10_42"]),
    ("FIN", "Qwen", BASE / "qwen_fin", ["qwen_zeroshot", "qwen_10_42"]),
]

CATEGORIES = ["vocab", "rule", "boundary", "other"]


def read_json(path):
    return json.loads(path.read_text())


def main():
    rows = []

    for domain, model, directory, settings in SOURCES:
        summary = read_json(directory / "summary.json")
        tally = read_json(directory / "label_tally.json")

        for setting in settings:
            key = f"{domain.lower()}/{setting}"

            counts = summary["counts"][key]
            percentages = tally[key]["weighted_pct"]

            total_errors = (
                counts["fn"] + counts["fp"] + counts["boundary"]
            )

            row = {
                "domain": domain,
                "model": model,
                "setting": setting,
                "test_sentences": 1000 if domain == "BC5CDR" else 305,
                "f1": round(counts["f1"] * 100, 2),
                "tp": counts["tp"],
                "fn": counts["fn"],
                "fp": counts["fp"],
                "boundary_errors": counts["boundary"],
                "total_errors": total_errors,
            }

            for category in CATEGORIES:
                pct = percentages.get(category, 0)
                row[f"{category}_pct"] = pct
                row[f"{category}_estimated_count"] = round(
                    total_errors * pct / 100
                )

            rows.append(row)

    if len(rows) != 12:
        raise ValueError(f"Expected 12 rows, found {len(rows)}")

    output = BASE / "final_comparison.csv"

    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("Saved:", output)
    print("Total experiments:", len(rows))

    for row in rows:
        print(
            f"{row['domain']:7} "
            f"{row['model']:8} "
            f"{row['setting']:22} "
            f"F1={row['f1']:.2f} "
            f"Rule={row['rule_pct']}%"
        )


if __name__ == "__main__":
    main()
