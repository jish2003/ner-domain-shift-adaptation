import json
import random
import re
import zipfile
from collections import Counter
from pathlib import Path

# Dataset location
ZIP_PATH = Path("data/raw/finer139/finer139.zip")

# Output location
OUTPUT_DIR = Path("audit")

# Sampling configuration
SAMPLE_SIZE = 100
SEED = 42


def extract_entities(tokens, tags):
    """Extract complete entity spans from BIO tags."""

    if len(tokens) != len(tags):
        raise ValueError("Token and tag lengths do not match.")

    entities = []
    start = None
    current_label = None

    def finish(end):
        if start is not None:
            span_tokens = tokens[start:end]
            span_text = " ".join(span_tokens)

            entities.append({
                "start": start,
                "end": end,
                "text": span_text,
                "label": current_label,
                "numeric": bool(re.search(r"\d", span_text)),
            })

    for i, tag in enumerate(tags):

        if tag == "O":
            if start is not None:
                finish(i)
                start = None
                current_label = None
            continue

        if "-" not in tag:
            raise ValueError(f"Unexpected tag: {tag}")

        prefix, label = tag.split("-", 1)

        if prefix == "B":
            if start is not None:
                finish(i)

            start = i
            current_label = label

        elif prefix == "I":
            if start is None or label != current_label:
                raise ValueError(
                    f"Invalid BIO sequence at token {i}: {tag}"
                )

        else:
            raise ValueError(f"Unexpected tag: {tag}")

    if start is not None:
        finish(len(tokens))

    return entities


def sample_dataset():
    """Randomly select 100 examples from the full training split."""

    rng = random.Random(SEED)
    selected = []
    total_records = 0

    with zipfile.ZipFile(ZIP_PATH) as archive:
        with archive.open("train.jsonl") as file:

            for total_records, line in enumerate(file, start=1):

                if total_records <= SAMPLE_SIZE:
                    selected.append(json.loads(line))

                else:
                    j = rng.randrange(total_records)

                    if j < SAMPLE_SIZE:
                        selected[j] = json.loads(line)

    if total_records < SAMPLE_SIZE:
        raise ValueError("Not enough examples to sample.")

    return selected, total_records


def main():

    if not ZIP_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {ZIP_PATH}"
        )

    # Select 100 examples using reservoir sampling
    selected, total_records = sample_dataset()

    label_counts = Counter()
    numeric_count = 0
    total_entities = 0
    audit_records = []

    for example in selected:

        tokens = example["tokens"]
        tags = example["ner_tags"]

        entities = extract_entities(tokens, tags)

        for entity in entities:
            label_counts[entity["label"]] += 1
            total_entities += 1

            if entity["numeric"]:
                numeric_count += 1

        audit_records.append({
            "id": example["id"],
            "tokens": tokens,
            "ner_tags": tags,
            "entities": entities,
            "audit_status": "pending_review",
            "audit_notes": "",
        })

    # Create the audit folder if necessary
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save 100 examples for auditing
    output_path = (
        OUTPUT_DIR / "finer139_audit_candidates_mohamad.jsonl"
    )

    with output_path.open("w", encoding="utf-8") as file:
        for record in audit_records:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    # Calculate summary statistics
    summary = {
        "sample_size": len(selected),
        "sample_pool": total_records,
        "seed": SEED,
        "total_entity_spans": total_entities,
        "spans_containing_digits": numeric_count,
        "spans_without_digits": total_entities - numeric_count,
        "digit_span_percentage": (
            round(100 * numeric_count / total_entities, 2)
            if total_entities else 0
        ),
        "examples_with_entities": sum(
            bool(record["entities"])
            for record in audit_records
        ),
        "top_labels": label_counts.most_common(20),
    }

    # Save summary statistics
    summary_path = (
        OUTPUT_DIR / "finer139_summary_mohamad.json"
    )

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    # Print results
    print("\n=== FiNER-139 INITIAL AUDIT SUMMARY ===")
    print(json.dumps(summary, indent=2))

    print("\nAudit candidates saved to:", output_path)
    print("Summary saved to:", summary_path)

    print("\nNOTE: Examples still require human review.")


if __name__ == "__main__":
    main()
