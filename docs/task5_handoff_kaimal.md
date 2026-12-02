# Task 5 handoff: reuse the Task 1 error analysis on new models

Task 5 runs the same vocab/rule/boundary error breakdown on Qwen (Task 3) and GLiNER
(Task 4), so the comparison with RoBERTa is like-for-like. Read first:
`docs/task1_writeup_kaimal.md` (results and method) and
`docs/labeling_guide_task1_kaimal.md`, especially the **Decisions** section at the end.

## What you need from Tasks 3 and 4

One prediction file per (model, domain, setting), in the team format: one JSON row per
test sentence with `{"id", "tokens", "pred_tags"}` and tags `O`/`B-ENTITY`/`I-ENTITY`.
The file must cover the **full test set**. If Task 3 scores Qwen on a sample, we need a
matching gold subset; ask before running.

## Steps

```bash
cd /project2/xiangren_1987/group24 && source setup.sh

# 1. Errors, counts, seen/unseen recall, 100-row stratified samples per run.
#    --run DOMAIN NAME PRED_JSONL [SEEN_TRAIN_JSONL]
#    SEEN_TRAIN = sentences the model was trained on or shown as demonstrations.
#    Leave it out for zero-shot (CoNLL train is used as the reference).
python src/error_analysis_task1.py --out results/<you>/task5 \
  --run bc5cdr qwen_zeroshot  results/<qwen-dir>/predictions_bc5cdr_zeroshot.jsonl \
  --run bc5cdr qwen_10shot_42 results/<qwen-dir>/predictions_bc5cdr_10shot_42.jsonl results/usman/subsets/bc5cdr_train_10_42.jsonl \
  --run fin    gliner_10_42   results/<gliner-dir>/predictions_fin_10_42.jsonl  results/usman/subsets/fin_train_10_42.jsonl

# 2. Cause labels plus shares reweighted to the true error counts.
python src/autolabel_task1.py --summary results/<you>/task5/summary.json results/<you>/task5/errors_*.csv
#    -> errors_*_labeled.csv (label_auto + evidence) and label_tally.json
```

Use run names without spaces, and keep the `errors_<domain>_<name>.csv` file names as
written: the tally relies on them.

## Checks before trusting the numbers

1. **F1 sanity check.** The P/R/F1 printed in step 1 must match
   `src/evaluate_shamsheer.py score ... --bio-policy repair` for the same file.
2. **Read 20+ labeled rows per new model.** LLM errors may not look like RoBERTa's:
   invented or normalized text, missing entities from invalid JSON. If a pattern
   doesn't fit the four labels, write it down rather than forcing it; it may be a
   finding.
3. **Human labels win.** Fill the `label` column in `errors_*_labeled.csv` for any
   rows you check by hand and rerun step 2. The tally uses `label` over `label_auto`
   whenever it is filled.

## Deliverable

A table in the same layout as the "Error causes" table in the Task 1 write-up, with one
row per (model, domain, setting) and RoBERTa's rows copied from
`results/kaimal/task1/label_tally.json`. Add two or three typical examples per model.

**H6 prediction:** newer models have far fewer `vocab` errors but similar `rule` and
`boundary` errors. Check it in both directions; a model that fixes rule errors
zero-shot would also be a result.

## Known limits

- `autolabel_task1.py` rules were tuned on RoBERTa errors (in-sample agreement 88%,
  κ = 0.82). They have not been validated on LLM outputs, so check 2 above matters.
- BC5CDR missed entities are always labeled `vocab`. See the Caveats in the write-up.
