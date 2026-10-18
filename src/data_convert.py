import os, json
from datasets import load_from_disk
G = os.environ["GROUP_DIR"]
BC5 = ["O", "B-Chemical", "B-Disease", "I-Disease", "I-Chemical"]
CFG = [("conll2003", "news", "ner_tags", None), ("bc5cdr", "biomedical", "tags", BC5)]
for name, domain, key, names in CFG:
    ds = load_from_disk(G + "/data/raw/" + name)
    if names is None: names = ds["train"].features[key].feature.names
    os.makedirs(G + "/data/processed/" + name, exist_ok=True)
    for split in ds:
        with open(G + "/data/processed/" + name + "/" + split + ".jsonl", "w") as f:
            for i, ex in enumerate(ds[split]):
                nat = [names[t] for t in ex[key]]
                span = [t[0] + "-ENTITY" if t != "O" else "O" for t in nat]
                f.write(json.dumps({"id": f"{name}_{split}_{i:05d}", "domain": domain, "tokens": list(ex["tokens"]), "native_tags": nat, "span_tags": span}) + "\n")
        print(name, split, len(ds[split]))
