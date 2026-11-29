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

## Task 6: exact versus overlap matching

Exact boundaries remain the default. Add `--span-match overlap` to the same
scoring command for relaxed evaluation. This gives full credit to spans sharing
at least one original token, with a maximum one-to-one matching within each
sentence and entity type. A merged span can match only one gold entity; adjacent
spans that share no tokens do not match. This is overlap matching, not token F1
or fractional credit. `--bio-policy repair` remains a separate choice.

Reports record `span_match`. Older reports without this field mean `exact`.
Seed summaries and gap recovery reject a mixture of matching modes.

From the group24 root, evaluate all saved team runs with:

```bash
python -B src/task6_shamsheer.py
```

While the missing RoBERTa baseline seeds are pending, use
`--allow-missing-baselines`. The helper records the missing runs explicitly.
It writes only `scores.csv`, `costs.csv` and `provenance.json` under
`results/shamsheer/task6/`. Scores use a 0-to-1 scale.

BC5CDR comparisons with Qwen use its existing 1,000-sentence sample. Full-test
BC5CDR results have their own rows. FIN uses all 305 test sentences. The helper
checks original IDs and tokens and reproduces the saved exact-score reports.
It uses the original Qwen predictions, excluding the separate `_ci` variants.
Invalid JSON and unaligned outputs remain in the evaluation denominator.

Costs distinguish measured runs from allocated Slurm jobs. Do not add these two
scopes together. GPU type, batch size, timing coverage and test size affect
comparisons; missing measurements are blank, not zero.

The existing baseline scripts accept `SEED`, `OUT_ROOT`, `EPOCHS` and optional
`LIMIT`. Production defaults are unchanged. For example, the source debug check is:

```bash
sbatch --partition=debug --gres=gpu:1 --time=00:15:00 \
  --export=ALL,SEED=43,LIMIT=200,EPOCHS=1,OUT_ROOT=results/shamsheer/task6_debug \
  scripts/moyn_source_only.sbatch
```

Use the same overrides with `moyn_target_full.sbatch` for the target debug check.
After the checks pass, submit each existing script for seeds 43 and 44 using
`--export=ALL,SEED=43` or `--export=ALL,SEED=44`, without the debug overrides.
