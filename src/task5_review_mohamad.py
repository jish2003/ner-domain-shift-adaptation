import argparse
import csv
import json
from pathlib import Path

LABELS = {"vocab", "rule", "boundary", "other"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_file")
    parser.add_argument("decisions_file")
    args = parser.parse_args()

    csv_path = Path(args.csv_file)
    decisions_path = Path(args.decisions_file)

    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames
        rows = list(reader)

    with decisions_path.open(encoding="utf-8") as f:
        decisions = json.load(f)

    if not isinstance(decisions, list):
        raise ValueError("Decisions must be a JSON list.")

    def key(row):
        return (
            row["id"],
            row["error_type"],
            row["gold_text"],
            row["pred_text"]
        )

    row_lookup = {}
    for row in rows:
        k = key(row)
        if k in row_lookup:
            raise ValueError(f"Duplicate CSV error key: {k}")
        row_lookup[k] = row

    seen = set()

    for decision in decisions:
        k = (
            decision["id"],
            decision["error_type"],
            decision["gold_text"],
            decision["pred_text"]
        )

        if k in seen:
            raise ValueError(f"Duplicate review decision: {k}")
        seen.add(k)

        if k not in row_lookup:
            raise ValueError(f"Error not found in CSV: {k}")

        row = row_lookup[k]
        label = decision["label"]
        note = decision.get("note", "")

        if label not in LABELS:
            raise ValueError(f"Invalid label: {label}")

        if row["label"].strip():
            raise ValueError(f"Already manually reviewed: {k}")

        row["label"] = label
        row["note"] = note

    temp_path = csv_path.with_suffix(".tmp")

    with temp_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    temp_path.replace(csv_path)

    reviewed = sum(bool(r["label"].strip()) for r in rows)

    print(f"Updated {len(decisions)} reviews.")
    print(f"Total human-reviewed rows: {reviewed}/{len(rows)}")


if __name__ == "__main__":
    main()
