import json
import random
from collections import Counter
from pathlib import Path

DATA_PATH = Path("data/processed/fin/train.jsonl")
OUTPUT_DIR = Path("audit")

SAMPLE_SIZE = 100
SEED = 42


def extract_entities(tokens, tags):
    """Extract complete entity spans from BIO tags."""
    if len(tokens) != len(tags):
        raise ValueError("Token/tag length mismatch.")

    entities = []
    start = None
    current_label = None

    for i, tag in enumerate(tags + ["O"]):
        if tag == "O":
            if start is not None:
                entities.append({
                    "start": start,
                    "end": i,
                    "text": " ".join(tokens[start:i]),
                    "label": current_label
                })
                start = None
                current_label = None
            continue

        if "-" not in tag:
            raise ValueError(f"Invalid tag: {tag}")

        prefix, label = tag.split("-", 1)

        if prefix == "B":
            if start is not None:
                entities.append({
                    "start": start,
                    "end": i,
                    "text": " ".join(tokens[start:i]),
                    "label": current_label
                })
            start = i
            current_label = label

        elif prefix == "I":
            if start is None or label != current_label:
                raise ValueError(f"Invalid BIO sequence: {tag}")

        else:
            raise ValueError(f"Invalid tag: {tag}")

    return entities


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    with DATA_PATH.open(encoding="utf-8") as f:
        all_records = [json.loads(line) for line in f]

    rng = random.Random(SEED)
    selected = rng.sample(all_records, SAMPLE_SIZE)

    label_counts = Counter()
    role_count = 0
    total_entities = 0
    conversion_errors = 0
    audit_records = []

    for record in selected:
        tokens = record["tokens"]
        native_tags = record["native_tags"]
        span_tags = record["span_tags"]

        if not (
            len(tokens) == len(native_tags) == len(span_tags)
        ):
            raise ValueError(f"Length mismatch: {record['id']}")

        expected_span_tags = [
            "O" if tag == "O"
            else tag.split("-", 1)[0] + "-ENTITY"
            for tag in native_tags
        ]

        if expected_span_tags != span_tags:
            conversion_errors += 1

        entities = extract_entities(tokens, native_tags)

        for entity in entities:
            label_counts[entity["label"]] += 1
            total_entities += 1

            if (
                entity["label"] == "PER"
                and entity["text"].strip().lower()
                in {"borrower", "lender"}
            ):
                role_count += 1

        audit_records.append({
            "id": record["id"],
            "domain": record["domain"],
            "tokens": tokens,
            "native_tags": native_tags,
            "span_tags": span_tags,
            "entities": entities,
            "audit_status": "pending_review",
            "audit_notes": ""
        })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    candidates_path = (
        OUTPUT_DIR / "fin_audit_candidates_mohamad.jsonl"
    )

    with candidates_path.open("w", encoding="utf-8") as f:
        for record in audit_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary = {
        "sample_size": len(selected),
        "training_pool": len(all_records),
        "seed": SEED,
        "total_entity_spans": total_entities,
        "examples_with_entities": sum(
            bool(r["entities"]) for r in audit_records
        ),
        "borrower_lender_per_spans": role_count,
        "conversion_mismatch_records": conversion_errors,
        "entity_counts_by_label": dict(label_counts)
    }

    summary_path = OUTPUT_DIR / "fin_summary_mohamad.json"

    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== FIN INITIAL AUDIT SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print("\nCandidates:", candidates_path)
    print("Summary:", summary_path)
    print("\nNOTE: All 100 examples still require review.")


if __name__ == "__main__":
    main()
