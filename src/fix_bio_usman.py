"""Make prediction files valid BIO: an I-ENTITY that doesn't follow B/I becomes B-ENTITY.
Writes predictions_<domain>_test_bio.jsonl next to each raw file; raw files are untouched."""
import glob
import json

def fix(tags):
    out, n, prev = [], 0, "O"
    for t in tags:
        if t == "I-ENTITY" and prev == "O":
            t, n = "B-ENTITY", n + 1
        out.append(t)
        prev = t
    return out, n

for path in sorted(glob.glob("results/usman/*/predictions_*_test.jsonl")):
    dst = path.replace("_test.jsonl", "_test_bio.jsonl")
    fixed_tags = fixed_sents = total = 0
    with open(path) as f, open(dst, "w") as g:
        for line in f:
            r = json.loads(line)
            r["pred_tags"], n = fix(r["pred_tags"])
            fixed_tags += n
            fixed_sents += n > 0
            total += 1
            g.write(json.dumps(r) + "\n")
    print(f"{path}: {total} sentences, fixed {fixed_tags} tags in {fixed_sents} sentences")
