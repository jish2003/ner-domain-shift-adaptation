import json
import time
import shutil
import argparse
from pathlib import Path

import torch
import transformers
import gliner
from gliner import GLiNER
from seqeval.metrics import f1_score, precision_score, recall_score


#CSCI 544 group 24, Task 4 (Nic): GLiNER zero-shot and fine-tuned NER
#everything is collapsed to O / B-ENTITY / I-ENTITY so it matches the other models' files
#
#zero-shot (threshold tuned on validation):
#    python src/gliner_moyn.py --mode zeroshot --tune-threshold \
#        --val data/processed/bc5cdr/validation.jsonl \
#        --test data/processed/bc5cdr/test.jsonl --out results/moyn/gliner/zeroshot_bc5cdr
#few-shot (same subset files as RoBERTa):
#    python src/gliner_moyn.py --mode fewshot --seed 42 \
#        --train results/usman/subsets/bc5cdr_train_10_42.jsonl \
#        --test data/processed/bc5cdr/test.jsonl --out results/moyn/gliner/bc5cdr_10_42
#full-target: same as few-shot with --mode full --train data/processed/bc5cdr/train.jsonl
#smoke test: add --limit 50 to use only the first 50 sentences of every file


#settings that stay the same for every run
MODEL_NAME = "urchade/gliner_medium-v2.1"
MODEL_REVISION = "40ec419335d09393f298636f471328b722c6da9e"  #pinned checkpoint
ZERO_SHOT_LABELS = ["chemical", "disease", "person", "organization", "location"]
FINETUNE_LABEL = "entity"  #fine-tuned runs see one label, since our tags have no types
THRESHOLDS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]  #tried on validation in zero-shot
DEFAULT_THRESHOLD = 0.5
VAL_LIMIT = 1000  #validation sentences used to tune the threshold
LR_ENCODER = 1e-5  #pretrained encoder
LR_OTHER = 5e-5  #span and label layers
BATCH_SIZE = 16
MAX_STEPS = 200  #few-shot runs
EPOCHS = 5  #full-target runs


#reads one sentence per line: {"id", "tokens", "span_tags", ...}
def load_jsonl(path, limit=None):
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return rows[:limit] if limit else rows


#turns B/I/O tags into (first_word, last_word) spans, last word included
#an I-ENTITY after O starts a new span, same as the evaluator's repair policy
def bio_to_spans(tags):
    spans = []
    start = None

    for i, tag in enumerate(tags):
        if tag == "B-ENTITY" or (tag == "I-ENTITY" and start is None):
            if start is not None:
                spans.append((start, i - 1))
            start = i
        elif tag != "I-ENTITY":
            #tag is O, so close any open span
            if start is not None:
                spans.append((start, i - 1))
                start = None

    if start is not None:
        spans.append((start, len(tags) - 1))
    return spans


#turns character spans back into one B/I/O tag per original word
#a word is part of a span if they overlap at all, so a span that cuts a word
#(gliner splits "Inc." into "Inc" and ".") still takes the whole word
def spans_to_tags(offsets, spans):
    tags = ["O"] * len(offsets)

    for start, end in sorted(spans):
        hit = [i for i, (a, b) in enumerate(offsets) if a < end and b > start and tags[i] == "O"]
        if not hit:
            continue
        tags[hit[0]] = "B-ENTITY"
        for i in hit[1:]:
            tags[i] = "I-ENTITY"
    return tags


#runs gliner once per sentence at a low threshold and keeps every span with its score
#higher thresholds are applied later by filtering, so tuning costs a single pass
def predict_spans(model, rows, labels, low_threshold):
    all_spans = []
    all_offsets = []
    start_time = time.time()

    for n, row in enumerate(rows, 1):
        #gliner takes one string and returns character positions, so remember where each word sits
        offsets = []
        position = 0
        for token in row["tokens"]:
            offsets.append((position, position + len(token)))
            position += len(token) + 1
        text = " ".join(row["tokens"])

        entities = model.predict_entities(text, labels, flat_ner=True, threshold=low_threshold)
        all_spans.append([(e["start"], e["end"], e["score"]) for e in entities])
        all_offsets.append(offsets)

        if n % 500 == 0:
            print(f"  predicted {n}/{len(rows)} sentences")

    return all_spans, all_offsets, time.time() - start_time


#tags for every sentence, keeping only the spans that score at least the threshold
def tags_at(all_spans, all_offsets, threshold):
    return [
        spans_to_tags(offsets, [(s, e) for s, e, score in spans if score >= threshold])
        for spans, offsets in zip(all_spans, all_offsets)
    ]


#MAIN FUNCTION
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["zeroshot", "fewshot", "full"], required=True)
    parser.add_argument("--train", help="subset file (fewshot) or full train file (full)")
    parser.add_argument("--val", help="validation file, only used to tune the threshold")
    parser.add_argument("--test", nargs="*", default=[])
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tune-threshold", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="smoke test: first N sentences of each file")
    args = parser.parse_args()
    if args.mode != "zeroshot" and not args.train:
        parser.error("--mode fewshot and full need --train")
    if args.tune_threshold and not args.val:
        parser.error("--tune-threshold needs --val")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    transformers.set_seed(args.seed)

    #load the pretrained gliner model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = GLiNER.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    model.to(device)

    #FINE-TUNING (skipped for zero-shot)
    labels = ZERO_SHOT_LABELS
    train_seconds = 0.0

    if args.mode != "zeroshot":
        labels = [FINETUNE_LABEL]
        train_rows = load_jsonl(args.train, args.limit)
        print(f"fine-tuning on {len(train_rows)} sentences")

        #gliner wants the words plus [first_word, last_word, label] for each entity
        train_data = [
            {"tokenized_text": row["tokens"],
             "ner": [[s, e, FINETUNE_LABEL] for s, e in bio_to_spans(row["span_tags"])]}
            for row in train_rows
        ]

        #gliner's own training helper builds the batches and trainer for us
        #learning_rate is for the encoder, others_lr is for the span and label layers
        start_time = time.time()
        model.train_model(
            train_dataset=train_data,
            eval_dataset=None,
            output_dir=str(out_dir / "checkpoints"),
            learning_rate=LR_ENCODER,
            others_lr=LR_OTHER,
            weight_decay=0.01,
            others_weight_decay=0.01,
            lr_scheduler_type="linear",
            warmup_ratio=0.1,
            per_device_train_batch_size=BATCH_SIZE,
            max_steps=MAX_STEPS if args.mode == "fewshot" else -1,
            num_train_epochs=EPOCHS,
            save_strategy="no",
            logging_steps=50,
            report_to="none",
            seed=args.seed,
        )
        train_seconds = time.time() - start_time

        #train_model leaves a checkpoints folder behind, delete it since we don't keep models
        shutil.rmtree(out_dir / "checkpoints", ignore_errors=True)

    model.eval()

    #THRESHOLD: fixed at 0.5, or the best one on validation
    threshold = DEFAULT_THRESHOLD
    threshold_table = {}

    if args.tune_threshold:
        val_rows = load_jsonl(args.val, args.limit or VAL_LIMIT)
        print(f"tuning the threshold on {len(val_rows)} validation sentences")
        val_spans, val_offsets, _ = predict_spans(model, val_rows, labels, min(THRESHOLDS))
        val_gold = [row["span_tags"] for row in val_rows]

        for t in THRESHOLDS:
            threshold_table[t] = f1_score(val_gold, tags_at(val_spans, val_offsets, t))
            print(f"  threshold {t}: validation F1 = {threshold_table[t]:.4f}")
        threshold = max(threshold_table, key=threshold_table.get)

    print(f"using threshold {threshold}")

    #PREDICT every test file
    metrics = {
        "mode": args.mode,
        "seed": args.seed,
        "model": MODEL_NAME,
        "revision": MODEL_REVISION,
        "labels": labels,
        "threshold": threshold,
        "threshold_validation_f1": {str(t): f for t, f in threshold_table.items()},
        "versions": {
            "gliner": getattr(gliner, "__version__", "unknown"),
            "transformers": transformers.__version__,
            "torch": torch.__version__,
        },
        "train_seconds": train_seconds,
        "test": {},
    }

    for path in args.test:
        rows = load_jsonl(path, args.limit)
        name = f"{Path(path).parent.name}_{Path(path).stem}"  #e.g. "bc5cdr_test"

        #predict once at the lower of the two thresholds so we can score both
        spans, offsets, seconds = predict_spans(model, rows, labels, min(threshold, DEFAULT_THRESHOLD))
        pred = tags_at(spans, offsets, threshold)
        gold = [row["span_tags"] for row in rows]

        #one row per test sentence, same format as the other models
        with open(out_dir / f"predictions_{name}.jsonl", "w") as f:
            for row, tags in zip(rows, pred):
                f.write(json.dumps({"id": row["id"], "tokens": row["tokens"], "pred_tags": tags}) + "\n")

        metrics["test"][name] = {
            "precision": precision_score(gold, pred),
            "recall": recall_score(gold, pred),
            "f1": f1_score(gold, pred),
            "f1_at_default_threshold": f1_score(gold, tags_at(spans, offsets, DEFAULT_THRESHOLD)),
            "sentences": len(rows),
            "inference_seconds": seconds,
            "latency_per_sentence": seconds / max(len(rows), 1),
        }
        print(f"{name:<20} F1 = {metrics['test'][name]['f1']:.4f}")

    #cost numbers for the team's cost table
    total_seconds = train_seconds + sum(t["inference_seconds"] for t in metrics["test"].values())
    metrics["gpu_hours"] = total_seconds / 3600 if device == "cuda" else 0.0

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"saved predictions and metrics to {out_dir}")


if __name__ == "__main__":
    main()