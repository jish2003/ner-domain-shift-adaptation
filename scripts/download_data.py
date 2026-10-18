from datasets import load_dataset
import os
root = os.environ["GROUP_DIR"] + "/data/raw/"
for name, repo in [("conll2003", "eriktks/conll2003"), ("bc5cdr", "tner/bc5cdr")]:
    try:
        ds = load_dataset(repo, revision="refs/convert/parquet")
        ds.save_to_disk(root + name)
        print("OK", name, {k: len(v) for k, v in ds.items()})
    except Exception as e:
        print("FAIL", name, repr(e)[:300])
