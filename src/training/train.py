import json
import math
import shutil
import argparse
from pathlib import Path

import torch
from datasets import Dataset
from seqeval.metrics import f1_score, precision_score, recall_score
from transformers import (
    AutoConfig,
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)


#CSCI 544 group 24, Person 4 (Nic): fine-tune an encoder (RoBERTa or DeBERTa-v3) for NER
#
#source-only (train on news, test on all three domains):
#    python -m src.training.train \
#        --train data/processed/conll2003/train.jsonl \
#        --val   data/processed/conll2003/validation.jsonl \
#        --test  data/processed/conll2003/test.jsonl \
#                data/processed/bc5cdr/test.jsonl \
#                data/processed/fin/test.jsonl \
#        --out   results/moyn/news_sourceonly_full_42
#DeBERTa-v3: add --model microsoft/deberta-v3-base (and use a different --out folder)
#few-shot (Person 5): start from a saved model and train a fixed number of steps:
#    ... --init results/moyn/news_sourceonly_full_42/model --max-steps 200
#smoke test: add --limit 200 --epochs 1


LABELS = ["O", "B-ENTITY", "I-ENTITY"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
IGNORE = -100  #the loss function skips any position labeled -100


#reads one sentence per line: {"id", "tokens", "span_tags", ...}
def load_jsonl(path, limit=None):
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return rows[:limit] if limit else rows


#splits words into subwords and lines the labels up with them
#the model works on subwords but our labels are per word, so only the first
#subword of each word keeps the word's tag and the rest get -100
#    "Aspirin" -> ["As", "pirin"] -> [B-ENTITY, -100]
def encode(rows, tokenizer):
    enc = tokenizer(
        [r["tokens"] for r in rows],
        is_split_into_words=True,
        truncation=True,
        max_length=256,
    )

    all_labels = []
    all_word_ids = []
    for i, row in enumerate(rows):
        #word index for each subword, None for the special start and end tokens
        word_ids = enc.word_ids(batch_index=i)
        labels = []
        prev = None
        for w in word_ids:
            if w is None or w == prev:
                labels.append(IGNORE)
            else:
                labels.append(LABEL2ID[row["span_tags"][w]])
            prev = w
        all_labels.append(labels)
        all_word_ids.append(word_ids)

    dataset = Dataset.from_dict({
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "labels": all_labels,
    })
    return dataset, all_word_ids


#exact-span precision, recall and F1 (seqeval)
def span_scores(gold, pred):
    return {
        "precision": precision_score(gold, pred),
        "recall": recall_score(gold, pred),
        "f1": f1_score(gold, pred),
    }


#validation F1 after each epoch, scored on first subwords only
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(-1)
    gold = []
    pred = []
    for p_row, l_row in zip(preds, labels):
        keep = l_row != IGNORE
        gold.append([LABELS[l] for l in l_row[keep]])
        pred.append([LABELS[p] for p in p_row[keep]])
    return span_scores(gold, pred)


#tags every sentence in a test file and writes one tag per original word
def predict(trainer, tokenizer, path, out_dir, limit=None):
    rows = load_jsonl(path, limit)
    dataset, all_word_ids = encode(rows, tokenizer)
    preds = trainer.predict(dataset).predictions.argmax(-1)

    name = f"{Path(path).parent.name}_{Path(path).stem}"  #e.g. "bc5cdr_test"
    gold = []
    pred = []
    with open(out_dir / f"predictions_{name}.jsonl", "w") as f:
        for row, word_ids, p_row in zip(rows, all_word_ids, preds):
            #words cut off by truncation stay "O"
            tags = ["O"] * len(row["tokens"])
            prev = None
            for pos, w in enumerate(word_ids):
                #first subword of each word
                if w is not None and w != prev:
                    tags[w] = LABELS[p_row[pos]]
                prev = w
            f.write(json.dumps({"id": row["id"], "tokens": row["tokens"], "pred_tags": tags}) + "\n")
            gold.append(row["span_tags"])
            pred.append(tags)

    scores = span_scores(gold, pred)
    print(f"{name:<20} P={scores['precision']:.4f}  R={scores['recall']:.4f}  F1={scores['f1']:.4f}")
    return name, scores


#MAIN FUNCTION
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--val", required=True)
    parser.add_argument("--test", nargs="*", default=[])
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default="roberta-base")
    parser.add_argument("--init", default=None, help="start from a saved model instead of --model")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--max-steps", type=int, default=-1, help="few-shot: fixed steps, no early stopping")
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None, help="smoke test: first N sentences of each file")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    #MODEL AND TOKENIZER
    #check which model family we're loading, this also works for a saved model folder (--init)
    source = args.init or args.model
    model_type = AutoConfig.from_pretrained(source).model_type
    is_roberta = model_type == "roberta"
    is_deberta = model_type.startswith("deberta")  #deberta-v3 reports itself as "deberta-v2"
    print(f"loading {source} ({model_type})")

    #roberta needs add_prefix_space=True for pre-split words, deberta doesn't use it
    if is_roberta:
        tokenizer = AutoTokenizer.from_pretrained(source, add_prefix_space=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(source)

    model = AutoModelForTokenClassification.from_pretrained(
        source,
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id=LABEL2ID,
        dtype=torch.float32,  #load in full precision, some checkpoints (deberta-v3) are saved in fp16
    )

    #DATA
    train_ds, _ = encode(load_jsonl(args.train, args.limit), tokenizer)
    val_ds, _ = encode(load_jsonl(args.val, args.limit), tokenizer)
    print(f"train: {len(train_ds)} sentences, val: {len(val_ds)} sentences")

    #TRAINING SETUP
    #normal runs check validation F1 each epoch, keep the best epoch, and stop early
    #few-shot runs (--max-steps) skip all of that
    few_shot = args.max_steps > 0
    if few_shot:
        total_steps = args.max_steps
    else:
        steps_per_epoch = math.ceil(len(train_ds) / args.batch_size)
        total_steps = math.ceil(steps_per_epoch * args.epochs)
    #ramp the learning rate up over the first 10% of training
    warmup_steps = int(0.1 * total_steps)

    #mixed precision on NVIDIA GPUs for roberta only, deberta-v3 can hit NaN losses in fp16
    use_fp16 = torch.cuda.is_available() and not is_deberta

    training_args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=64,
        weight_decay=0.01,
        warmup_steps=warmup_steps,
        eval_strategy="no" if few_shot else "epoch",
        save_strategy="no" if few_shot else "epoch",
        load_best_model_at_end=not few_shot,
        metric_for_best_model="f1",
        save_total_limit=1,
        fp16=use_fp16,
        logging_steps=50,
        report_to="none",
        seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorForTokenClassification(tokenizer),  #pads each batch
        compute_metrics=compute_metrics,
        callbacks=[] if few_shot else [EarlyStoppingCallback(early_stopping_patience=2)],
    )

    #TRAIN, then save the best model (Person 5 loads this with --init)
    trainer.train()
    trainer.save_model(str(out_dir / "model"))
    tokenizer.save_pretrained(str(out_dir / "model"))
    shutil.rmtree(out_dir / "checkpoints", ignore_errors=True)

    #SCORE validation and every test file, then save everything
    metrics = {"model": source, "model_type": model_type, "fp16": use_fp16,
               "validation": trainer.evaluate(), "test": {}}
    print(f"validation F1: {metrics['validation']['eval_f1']:.4f}")
    for path in args.test:
        name, scores = predict(trainer, tokenizer, path, out_dir, args.limit)
        metrics["test"][name] = scores
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"saved model, predictions, and metrics to {out_dir}")


if __name__ == "__main__":
    main()
