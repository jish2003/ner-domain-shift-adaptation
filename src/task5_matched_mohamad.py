import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/mohamad/task5/matched_bc5cdr"

SAMPLE = ROOT / "results/usman/qwen/bc5cdr_test_sample1000.jsonl"

RUNS = {
    "roberta_source_only": ROOT / "results/moyn/news_sourceonly_full_42/predictions_bc5cdr_test.jsonl",
    "roberta_10_42": ROOT / "results/usman/bc5cdr_fewshot_10_42/predictions_bc5cdr_test_bio.jsonl",
    "gliner_zeroshot": ROOT / "results/moyn/gliner/zeroshot_bc5cdr/predictions_bc5cdr_test.jsonl",
    "gliner_10_42": ROOT / "results/moyn/gliner/bc5cdr_10_42/predictions_bc5cdr_test.jsonl",
}


def load(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    gold = load(SAMPLE)
    gold_ids = [r["id"] for r in gold]

    if len(gold_ids) != 1000 or len(set(gold_ids)) != 1000:
        raise ValueError("Invalid Qwen gold sample")

    selected = {}

    for name, path in RUNS.items():
        predictions = load(path)
        by_id = {r["id"]: r for r in predictions}

        if len(by_id) != len(predictions):
            raise ValueError(f"Duplicate prediction IDs: {name}")

        missing = set(gold_ids) - set(by_id)
        if missing:
            raise ValueError(f"{name}: {len(missing)} missing IDs")

        matched = [by_id[i] for i in gold_ids]

        for g, p in zip(gold, matched):
            if g["tokens"] != p["tokens"]:
                raise ValueError(f"Token mismatch: {name}, {g['id']}")

            if len(p["tokens"]) != len(p["pred_tags"]):
                raise ValueError(f"Tag length mismatch: {name}, {g['id']}")

            if any(t not in {"O", "B-ENTITY", "I-ENTITY"} for t in p["pred_tags"]):
                raise ValueError(f"Invalid BIO tag: {name}, {g['id']}")

        selected[name] = matched
        print(f"{name}: {len(matched)} matched predictions verified")

    OUT.mkdir(parents=True, exist_ok=True)

    gold_out = OUT / "gold_bc5cdr_test.jsonl"
    save(gold_out, gold)

    for name, rows in selected.items():
        save(OUT / f"predictions_{name}.jsonl", rows)

    print(f"\nSaved matched files to: {OUT}")
    print("Gold sentences:", len(gold))


if __name__ == "__main__":
    main()
