"""Prompt builder for Task 3 (Qwen). Usman.

Four prompt kinds per domain:
  zeroshot   label names only
  guideline  label names + written guideline (docs/qwen_guideline_<domain>_usman.txt)
  demos10    label names + 10 demonstrations  (results/usman/subsets/<domain>_train_10_<seed>.jsonl)
  demos25    label names + 25 demonstrations  (same, 25)
The guideline is NOT included in the demo prompts, so guideline vs. demos is a like-for-like comparison.
Sentences are shown as " ".join(tokens); answers are JSON lists of strings copied from the sentence.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from llm_align_usman import gold_entities

# VERIFY against native_tags in data/processed/<domain>/train.jsonl before the real run
LABEL_NAMES = {
    "bc5cdr": "chemical, disease",
    "fin": "person, organization, location, miscellaneous",
}

SYSTEM = (
    "You are an expert annotator for named entity recognition. You are given one sentence. "
    "Extract every entity mention in it. Respond with ONLY a JSON list of strings, where each "
    "string is copied exactly as it appears in the sentence. If there are no entities, respond with []. "
    "Do not add explanations."
)

PROMPT_KINDS = ["zeroshot", "guideline", "demos10", "demos25"]


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def system_text(domain, kind, root="."):
    text = SYSTEM + f"\n\nEntity types to extract: {LABEL_NAMES[domain]}."
    if kind == "guideline":
        gpath = Path(root) / "docs" / f"qwen_guideline_{domain}_usman.txt"
        text += "\n\nAnnotation guideline:\n" + gpath.read_text().strip()
    return text


def user_text(tokens):
    return "Sentence: " + " ".join(tokens)


def build_messages(domain, kind, tokens, seed=42, root="."):
    assert kind in PROMPT_KINDS, kind
    msgs = [{"role": "system", "content": system_text(domain, kind, root)}]
    if kind.startswith("demos"):
        k = int(kind[5:])
        demos = load_jsonl(Path(root) / "results/usman/subsets" / f"{domain}_train_{k}_{seed}.jsonl")
        for d in demos:
            msgs.append({"role": "user", "content": user_text(d["tokens"])})
            msgs.append({"role": "assistant",
                         "content": json.dumps(gold_entities(d["tokens"], d["span_tags"]), ensure_ascii=False)})
    msgs.append({"role": "user", "content": user_text(tokens)})
    return msgs


def dump_all(domain, root=".", out="results/usman/qwen_prompts_released.json", seed=42):
    """Write one example of every prompt (for the released-prompts requirement)."""
    example = load_jsonl(Path(root) / "data/processed" / domain / "test.jsonl")[0]
    res = {k: build_messages(domain, k, example["tokens"], seed, root) for k in PROMPT_KINDS}
    Path(out).write_text(json.dumps({domain: res}, indent=2, ensure_ascii=False))
    print("wrote", out)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--domain", required=True)
    p.add_argument("--kind", default="guideline")
    a = p.parse_args()
    ex = load_jsonl(Path("data/processed") / a.domain / "test.jsonl")[0]
    for m in build_messages(a.domain, a.kind, ex["tokens"]):
        print(f"[{m['role']}] {m['content']}\n")
