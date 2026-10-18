from datasets import load_dataset
import os, json
G = os.environ["GROUP_DIR"]
names = ["O", "B-PER", "B-LOC", "B-ORG", "B-MISC", "I-PER", "I-LOC", "I-ORG", "I-MISC"]
ds = load_dataset("tner/fin", revision="refs/convert/parquet")
ds.save_to_disk(G + "/data/raw/fin")
os.makedirs(G + "/data/processed/fin", exist_ok=True)
for split in ds:
    with open(G + "/data/processed/fin/" + split + ".jsonl", "w") as f:
        for i, ex in enumerate(ds[split]):
            nat = [names[t] for t in ex["tags"]]
            span = [t[0] + "-ENTITY" if t != "O" else "O" for t in nat]
            f.write(json.dumps({"id": f"fin_{split}_{i:05d}", "domain": "financial", "tokens": list(ex["tokens"]), "native_tags": nat, "span_tags": span}) + "\n")
    print("fin", split, len(ds[split]))
