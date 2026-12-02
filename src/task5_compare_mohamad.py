import csv
import json
from pathlib import Path

ROOT = Path("/project2/xiangren_1987/group24")
OUT = ROOT / "results/mohamad/task5"

SOURCES = [
    ("RoBERTa", ROOT / "results/kaimal/task1"),
    ("GLiNER", OUT),
]

CATEGORIES = ["vocab", "rule", "boundary", "other"]


def main():
    rows = []

    for model, directory in SOURCES:
        summary = json.loads((directory / "summary.json").read_text())
        tally = json.loads((directory / "label_tally.json").read_text())

        for key, result in tally.items():
            domain, setting = key.split("/", 1)
            counts = summary["counts"][key]
            percentages = result["weighted_pct"]

            total_errors = (
                counts["fn"]
                + counts["fp"]
                + counts["boundary"]
            )

            row = {
                "model": model,
                "domain": domain,
                "setting": setting,
                "f1": round(counts["f1"] * 100, 2),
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

    rows.sort(key=lambda r: (
        r["domain"],
        r["model"],
        r["setting"]
    ))

    output = OUT / "comparison.csv"

    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {output}")
    print(f"Total comparison rows: {len(rows)}")

    for row in rows:
        print(
            row["domain"],
            row["model"],
            row["setting"],
            f"F1={row['f1']:.2f}",
            f"vocab={row['vocab_pct']}%",
            f"rule={row['rule_pct']}%",
            f"boundary={row['boundary_pct']}%",
            f"other={row['other_pct']}%"
        )


if __name__ == "__main__":
    main()
