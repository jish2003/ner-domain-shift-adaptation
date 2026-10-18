# NER evaluator

Use `src/evaluate_shamsheer.py` to compare model predictions with the processed
gold data. It calculates exact-span precision, recall, and F1 using Python's
standard library.

## Prediction format

See `docs/prediction_example_shamsheer.jsonl` for a one-sentence example.
Its tags illustrate the format; use your model's predictions for a real run.

Export one JSON object per sentence with:

- `id`: the original ID from the processed dataset.
- `tokens`: the original tokens, preserving case and punctuation.
- `pred_tags`: one `O`, `B-ENTITY`, or `I-ENTITY` tag per original token.

Include the full split, including sentences whose predictions are all `O`.
Convert model subwords back to original tokens before export. Sentence order
can differ; the evaluator matches IDs and checks tokens and tag lengths.
Use valid BIO tags: an `I-ENTITY` must follow `B-ENTITY` or `I-ENTITY`.

## Score a run

From `/project2/xiangren_1987/group24`:

```bash
source setup.sh
python src/evaluate_shamsheer.py score \
  --gold data/processed/bc5cdr/test.jsonl \
  --pred results/moyn/news_sourceonly_full_42/predictions_bc5cdr_test.jsonl \
  --method source_only --budget 0 --seed 42 \
  --bio-policy repair \
  --output results/shamsheer/bc5cdr_source_only_0_42.metrics.json
```

Replace the prediction path, method, budget, and seed with the run's details.
`--budget` is the number of labeled target training sentences; use 0 for a
source-only model. The report uses scores from 0 to 1. Both entity boundaries
must match to count as correct.

The saved team runs use `--bio-policy repair`: an invalid predicted I-tag starts
a new entity. Reports record the repair count; input files stay unchanged.
Omit this flag to reject invalid predicted BIO tags instead.

## Team results

Start with [the combined results](../results/shamsheer/evaluation_2026-10-18/SUMMARY.md).
The same directory on CARC contains all 35 scores, seed summaries, gap recovery,
and input hashes. Datasets, prediction files, and checkpoints remain on CARC.

To evaluate the saved team runs again, choose a new output directory:

```bash
source setup.sh
python -B results/shamsheer/evaluation_2026-10-18/provenance/run_evaluation_shamsheer.py \
  --output results/shamsheer/evaluation_new
```

Run the evaluator tests with:

```bash
python -m unittest discover -s src -p test_evaluate_shamsheer.py
```

The default evaluates shared `span_tags`. Review the known financial native-tag
issues before using typed financial evaluation. For gap recovery, seed summaries,
and other options, run `python src/evaluate_shamsheer.py --help`.
