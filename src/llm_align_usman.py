"""LLM output -> BIO tags aligner (Task 3, Usman).

The LLM is shown the sentence as " ".join(tokens) and returns a JSON list of entity strings.
This module parses that output and maps each string back onto the original tokens.

Rules (document these in the report):
  * Matching ignores whitespace, so "IL - 2" and "IL-2" both match tokens [IL, -, 2].
  * A match must start and end on token boundaries.
  * Every non-overlapping occurrence of an entity string is tagged (gold annotates every mention).
  * Longer entity strings are placed first; occurrences overlapping already-tagged tokens are skipped.
  * Strings that never match are dropped and the sentence is flagged "unaligned".
  * Output that is not a JSON list of strings is flagged "invalid_json" (all tags O).

Usage:
  python src/llm_align_usman.py --roundtrip data/processed/bc5cdr/test.jsonl --n 1000
"""
import argparse
import json
import re


def parse_output(text):
    """Return list of entity strings, or None if the output is not a valid JSON list of strings."""
    if text is None:
        return None
    t = text.strip()
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S).strip()  # drop an empty/closed think block
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t).strip()        # drop markdown fences
    try:
        obj = json.loads(t)
    except Exception:
        i, j = t.find("["), t.rfind("]")
        if i < 0 or j <= i:
            return None
        try:
            obj = json.loads(t[i:j + 1])
        except Exception:
            return None
    if not isinstance(obj, list) or not all(isinstance(x, str) for x in obj):
        return None
    return [x for x in obj if x.strip()]


def align(tokens, entities):
    """Map entity strings onto tokens. Returns (tags, n_unaligned)."""
    n = len(tokens)
    # character offsets of each token in the whitespace-free concatenation
    starts, ends, pos = [], [], 0
    for tok in tokens:
        c = re.sub(r"\s+", "", tok)
        starts.append(pos); pos += len(c); ends.append(pos)
    flat = "".join(re.sub(r"\s+", "", t) for t in tokens)
    start_to_tok = {s: i for i, s in enumerate(starts)}
    end_to_tok = {e: i for i, e in enumerate(ends)}

    tags = ["O"] * n
    unaligned = 0
    for ent in sorted(set(entities), key=lambda e: -len(re.sub(r"\s+", "", e))):
        key = re.sub(r"\s+", "", ent)
        if not key:
            continue
        found, k = False, flat.find(key)
        while k != -1:
            e = k + len(key)
            if k in start_to_tok and e in end_to_tok:
                a, b = start_to_tok[k], end_to_tok[e]
                if all(t == "O" for t in tags[a:b + 1]):
                    tags[a] = "B-ENTITY"
                    for m in range(a + 1, b + 1):
                        tags[m] = "I-ENTITY"
                found = True
            k = flat.find(key, k + 1)
        if not found:
            unaligned += 1
    return tags, unaligned


def convert(tokens, raw_output):
    """Full pipeline for one sentence: returns (pred_tags, status)."""
    ents = parse_output(raw_output)
    if ents is None:
        return ["O"] * len(tokens), "invalid_json"
    tags, bad = align(tokens, ents)
    return tags, ("unaligned" if bad else "ok")


def gold_entities(tokens, tags):
    out, cur = [], []
    for tok, t in zip(tokens, tags):
        if t == "B-ENTITY":
            if cur: out.append(" ".join(cur))
            cur = [tok]
        elif t == "I-ENTITY" and cur:
            cur.append(tok)
        else:
            if cur: out.append(" ".join(cur))
            cur = []
    if cur: out.append(" ".join(cur))
    return out


def roundtrip(path, n):
    rows = [json.loads(l) for l in open(path) if l.strip()][:n]
    exact, bad = 0, []
    for r in rows:
        ents = gold_entities(r["tokens"], r["span_tags"])
        tags, _ = align(r["tokens"], ents)
        if tags == r["span_tags"]:
            exact += 1
        else:
            bad.append(r["id"])
    print(f"round-trip: {exact}/{len(rows)} sentences reproduce gold exactly ({exact/len(rows):.4f})")
    if bad:
        print("first mismatches:", bad[:10])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--roundtrip", required=True)
    p.add_argument("--n", type=int, default=1000)
    a = p.parse_args()
    roundtrip(a.roundtrip, a.n)
