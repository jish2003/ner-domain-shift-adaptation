"""Selection strategies for few-shot NER (Task 2, H5). Author: Jishan.

Writes nested subsets (budget prefixes of one ranking per strategy/domain/seed) in the
same row format as results/usman/subsets/*.jsonl. Uses ONLY the train split.
--min-len N keeps only sentences with at least N tokens as candidates (output name gets _lenN).

    python src/selection_jishan.py --domain bc5cdr --strategy entity_rich
    python src/selection_jishan.py --domain bc5cdr --strategy diverse --min-len 10
    python src/selection_jishan.py --domain bc5cdr --strategy random_ref   # stats of existing random subsets
"""
import argparse
import csv
import itertools
import json
import random
from pathlib import Path

import numpy as np

DEFAULT_MODEL = "results/moyn/news_sourceonly_full_42/model"


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def n_entities(tags):
    n, prev = 0, "O"
    for t in tags:
        if t == "B-ENTITY" or (t == "I-ENTITY" and prev == "O"):
            n += 1
        prev = t
    return n


def rank_entity_rich(rows, seed):
    rng = random.Random(seed)
    tie = [rng.random() for _ in rows]
    counts = [n_entities(r["span_tags"]) for r in rows]
    return sorted(range(len(rows)), key=lambda i: (-counts[i], tie[i]))


def model_embeddings(rows, model_dir, batch_size, max_length):
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir, add_prefix_space=True)
    model = AutoModel.from_pretrained(model_dir).eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)
    out = []
    with torch.no_grad():
        for s in range(0, len(rows), batch_size):
            batch = [r["tokens"] for r in rows[s:s + batch_size]]
            enc = tok(batch, is_split_into_words=True, truncation=True, max_length=max_length,
                      padding=True, return_tensors="pt").to(dev)
            h = model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            out.append(((h * m).sum(1) / m.sum(1)).cpu().numpy())
    return np.concatenate(out)


def tfidf_embeddings(rows):
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    X = TfidfVectorizer().fit_transform([" ".join(r["tokens"]) for r in rows])
    k = max(2, min(100, X.shape[1] - 1, X.shape[0] - 1))
    return TruncatedSVD(k, random_state=0).fit_transform(X)


def token_entropy_scores(rows, model_dir, batch_size, max_length):
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir, add_prefix_space=True)
    model = AutoModelForTokenClassification.from_pretrained(model_dir).eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)
    scores = []
    with torch.no_grad():
        for s in range(0, len(rows), batch_size):
            batch = [r["tokens"] for r in rows[s:s + batch_size]]
            enc = tok(batch, is_split_into_words=True, truncation=True, max_length=max_length,
                      padding=True, return_tensors="pt")
            logits = model(**{k: v.to(dev) for k, v in enc.items()}).logits
            logp = torch.log_softmax(logits, -1)
            ent = (-(logp.exp() * logp).sum(-1)).cpu().numpy()
            for b in range(len(batch)):
                seen, vals = set(), []
                for pos, w in enumerate(enc.word_ids(b)):
                    if w is not None and w not in seen:  # first subword of each word
                        seen.add(w)
                        vals.append(ent[b, pos])
                scores.append(float(np.mean(vals)) if vals else 0.0)
    return np.array(scores)


def rank_uncertainty(scores, seed):
    rng = random.Random(seed)
    tie = [rng.random() for _ in scores]
    return sorted(range(len(scores)), key=lambda i: (-scores[i], tie[i]))


def rank_diverse(emb, seed, k):
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
    n = len(emb)
    first = random.Random(seed).randrange(n)
    chosen = [first]
    mind = 1.0 - emb @ emb[first]
    mind[first] = -1.0
    while len(chosen) < min(k, n):
        nxt = int(np.argmax(mind))  # ties -> lowest index (deterministic)
        chosen.append(nxt)
        mind = np.minimum(mind, 1.0 - emb @ emb[nxt])
        mind[chosen] = -1.0
    return chosen


def subset_stats(rows):
    toks = sum(len(r["tokens"]) for r in rows)
    ents = [n_entities(r["span_tags"]) for r in rows]
    o_tok = sum(t == "O" for r in rows for t in r["span_tags"])
    return {"n": len(rows), "entities": sum(ents), "mean_len": round(toks / len(rows), 1),
            "zero_entity_frac": round(sum(e == 0 for e in ents) / len(rows), 3),
            "o_token_share": round(o_tok / max(toks, 1), 3)}


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / max(len(a | b), 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--domain", required=True, choices=["bc5cdr", "fin"])
    p.add_argument("--strategy", required=True,
                   choices=["entity_rich", "diverse", "uncertainty", "random_ref"])
    p.add_argument("--budgets", type=int, nargs="+", default=[10, 25, 50, 100, 200])
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--embed", default="model", choices=["model", "tfidf"])
    p.add_argument("--min-len", type=int, default=0,
                   help="only sentences with >= this many tokens are candidates")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--data-root", default="data/processed")
    p.add_argument("--out-root", default="results/jishan")
    p.add_argument("--random-dir", default="results/usman/subsets")
    p.add_argument("--limit", type=int, default=0, help="smoke test: use first N train sentences")
    a = p.parse_args()

    name = a.strategy + (f"_len{a.min_len}" if a.min_len > 0 else "")
    root = Path(a.out_root)
    train = load(Path(a.data_root) / a.domain / "train.jsonl")
    if a.limit:
        train = train[:a.limit]
    by_id = {r["id"]: r for r in train}
    eligible = [i for i, r in enumerate(train) if len(r["tokens"]) >= a.min_len]
    if not eligible:
        raise SystemExit("no sentences satisfy --min-len")
    print(f"{name}: {len(eligible)}/{len(train)} candidate sentences")
    budgets = sorted(a.budgets)
    sub_dir = root / "subsets" / name
    ids_dir = root / "ids"
    cache = root / "cache"
    for d in (sub_dir, ids_dir, cache):
        d.mkdir(parents=True, exist_ok=True)

    chosen = {}  # seed -> {budget: [ids]}
    if a.strategy == "random_ref":
        for seed in a.seeds:
            chosen[seed] = {}
            for b in budgets:
                f = Path(a.random_dir) / f"{a.domain}_train_{b}_{seed}.jsonl"
                if f.exists():
                    chosen[seed][b] = [r["id"] for r in load(f)]
    else:
        emb = scores = None
        if a.strategy == "diverse":
            cf = cache / f"{a.domain}_embed_{a.embed}.npy"
            if cf.exists():
                emb = np.load(cf)
            else:
                emb = (model_embeddings(train, a.model, a.batch_size, a.max_length)
                       if a.embed == "model" else tfidf_embeddings(train))
                np.save(cf, emb)
        if a.strategy == "uncertainty":
            cf = cache / f"{a.domain}_entropy.npy"
            if cf.exists():
                scores = np.load(cf)
            else:
                scores = token_entropy_scores(train, a.model, a.batch_size, a.max_length)
                np.save(cf, scores)
        for seed in a.seeds:
            if a.strategy == "entity_rich":
                local = rank_entity_rich([train[i] for i in eligible], seed)
            elif a.strategy == "uncertainty":
                local = rank_uncertainty([scores[i] for i in eligible], seed)
            else:
                local = rank_diverse(emb[eligible], seed, max(budgets))
            order = [eligible[j] for j in local]
            ranked_ids = [train[i]["id"] for i in order]
            chosen[seed] = {}
            for b in budgets:
                if b > len(ranked_ids):
                    print(f"skip budget {b}: only {len(ranked_ids)} candidates")
                    continue
                ids = ranked_ids[:b]  # prefix of one ranking -> nested across budgets
                chosen[seed][b] = ids
                with open(sub_dir / f"{a.domain}_train_{b}_{seed}.jsonl", "w") as f:
                    for i in ids:
                        f.write(json.dumps(by_id[i]) + "\n")
            with open(ids_dir / f"{name}_{a.domain}_{seed}.json", "w") as f:
                json.dump(ranked_ids[:max(budgets)], f)

    rows_out = []
    for b in budgets:
        per_seed = {s: chosen[s][b] for s in chosen if b in chosen[s]}
        if not per_seed:
            continue
        pair = [jaccard(per_seed[x], per_seed[y]) for x, y in itertools.combinations(per_seed, 2)]
        for s, ids in per_seed.items():
            st = subset_stats([by_id[i] for i in ids])
            st.update({"domain": a.domain, "strategy": name, "budget": b, "seed": s,
                       "mean_pairwise_jaccard_across_seeds":
                       round(float(np.mean(pair)), 3) if pair else ""})
            rows_out.append(st)
    cols = ["domain", "strategy", "budget", "seed", "n", "entities", "mean_len",
            "zero_entity_frac", "o_token_share", "mean_pairwise_jaccard_across_seeds"]
    out_csv = root / f"selection_stats_{name}_{a.domain}.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows_out)
    for r in rows_out:
        print({k: r[k] for k in cols})
    print("wrote", out_csv)


if __name__ == "__main__":
    main()
