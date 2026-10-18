# Evaluation results

Fresh evaluation on CARC, October 18, 2026.

All 35 prediction sets passed ID, token, length, and gold BIO checks. Fresh precision, recall, and F1 match the saved training metrics within 1e-12. The few-shot averages, sample standard deviations, and gap recovery match Usman's summary after rounding. Saved training subsets have the expected sizes and nesting.

## Comparison

Scores below use percentages. ± is the sample standard deviation across training/subset seeds, not a confidence interval. Source-only and full-target references each have one seed (42).

| Domain | Method | Target training sentences | Seeds | Precision | Recall | F1 | Gap recovery |
|---|---|---:|---:|---:|---:|---:|---:|
| conll2003 | source_only | 0 | 1 | 95.20 | 96.60 | 95.90 | n/a |
| bc5cdr | source_only | 0 | 1 | 48.88 | 11.14 | 18.15 | n/a |
| bc5cdr | fewshot | 10 | 3 | 64.52 ± 5.12 | 67.42 ± 5.62 | 65.67 ± 1.23 | 67.81 ± 1.75 |
| bc5cdr | fewshot | 25 | 3 | 64.87 ± 4.54 | 73.48 ± 6.23 | 68.64 ± 0.77 | 72.05 ± 1.09 |
| bc5cdr | fewshot | 50 | 3 | 70.74 ± 2.93 | 72.43 ± 3.68 | 71.48 ± 0.25 | 76.10 ± 0.36 |
| bc5cdr | fewshot | 100 | 3 | 73.21 ± 2.87 | 79.63 ± 2.74 | 76.22 ± 1.03 | 82.87 ± 1.48 |
| bc5cdr | fewshot | 200 | 3 | 74.64 ± 2.87 | 80.83 ± 1.25 | 77.57 ± 0.99 | 84.80 ± 1.41 |
| bc5cdr | full_target | 5228 | 1 | 86.67 | 89.84 | 88.23 | n/a |
| fin | source_only | 0 | 1 | 18.79 | 19.68 | 19.22 | n/a |
| fin | fewshot | 10 | 3 | 62.70 ± 4.90 | 68.04 ± 12.02 | 64.61 ± 4.58 | 74.23 ± 7.50 |
| fin | fewshot | 25 | 3 | 67.21 ± 4.01 | 69.31 ± 11.69 | 67.64 ± 4.18 | 79.17 ± 6.84 |
| fin | fewshot | 50 | 3 | 69.81 ± 3.20 | 79.26 ± 1.57 | 74.18 ± 1.29 | 89.88 ± 2.11 |
| fin | fewshot | 100 | 3 | 72.35 ± 3.16 | 79.58 ± 1.28 | 75.75 ± 1.28 | 92.45 ± 2.09 |
| fin | fewshot | 200 | 3 | 74.19 ± 2.75 | 79.89 ± 2.23 | 76.93 ± 2.40 | 94.38 ± 3.92 |
| fin | full_target | 1018 | 1 | 78.31 | 82.54 | 80.37 | n/a |

## Scoring policy and limits

We score shared ENTITY spans with exact boundaries. We apply the evaluator's BIO repair policy to every original prediction file: an invalid predicted I-ENTITY starts a new entity. Each score report records the repair count. We leave gold labels and the original predictions unchanged.

Gap recovery = (adapted target F1 − source-only target F1) / (full-target F1 − source-only target F1). Each target uses its own test set. The references use seed 42; recovery variation covers the three few-shot seeds conditional on those fixed references.

The few-shot runs start from Nic's source-only seed-42 checkpoint and use 200 optimization steps. The training code disables validation-based checkpoint selection for these runs. Training uses a maximum of 256 subword tokens and fills omitted prediction positions with O. These scores retain that behavior; this evaluation does not rerun inference or repair truncation.

Financial native labels contain seven strict-IOB2 transition issues in five sentences. Shared tags hide those type changes. These results use the original shared gold; they do not validate the intended native types or boundaries. Cross-domain differences include annotation-schema differences as well as language shift.

## Files

- comparison.json: the combined table at full numeric precision.
- scores/: 35 individual evaluator reports.
- summaries/: one seed-summary report per domain.
- recovery/: 30 per-run gap-recovery reports.
- provenance/: input hashes and the batch script.

To reproduce from group24, choose a new output directory:

```bash
source setup.sh
python -B results/shamsheer/evaluation_2026-10-18/provenance/run_evaluation_shamsheer.py --output results/shamsheer/evaluation_new
```
