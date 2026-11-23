# Task 4 evaluation: GLiNER and DeBERTa-v3

Scored with src/evaluate_shamsheer.py (exact spans, --bio-policy repair). Scores are percentages;
± is the sample standard deviation across seeds. GLiNER zero-shot and full-target use one seed (42).
GLiNER gap recovery = (few-shot F1 − GLiNER zero-shot F1) / (GLiNER full-target F1 − GLiNER zero-shot F1).

| Domain | Method | Target training sentences | Seeds | Precision | Recall | F1 | Gap recovery |
|---|---|---:|---:|---:|---:|---:|---:|
| conll2003 | deberta_source_only | 0 | 3 | 95.81 ± 0.19 | 97.07 ± 0.04 | 96.44 ± 0.11 | n/a |
| bc5cdr | deberta_source_only | 0 | 3 | 46.24 ± 1.64 | 10.62 ± 2.76 | 17.19 ± 3.74 | n/a |
| bc5cdr | gliner_zeroshot | 0 | 1 | 55.57 | 64.02 | 59.50 | n/a |
| bc5cdr | gliner_fewshot | 10 | 3 | 64.90 ± 3.29 | 73.15 ± 5.03 | 68.74 ± 3.61 | 30.98 ± 12.10 |
| bc5cdr | gliner_fewshot | 25 | 3 | 70.85 ± 1.82 | 77.90 ± 3.27 | 74.16 ± 1.04 | 49.15 ± 3.50 |
| bc5cdr | gliner_fewshot | 50 | 3 | 73.09 ± 3.63 | 80.60 ± 1.55 | 76.60 ± 1.35 | 57.36 ± 4.52 |
| bc5cdr | gliner_fewshot | 100 | 3 | 74.03 ± 2.09 | 83.13 ± 1.86 | 78.29 ± 0.95 | 63.01 ± 3.19 |
| bc5cdr | gliner_fewshot | 200 | 3 | 77.72 ± 2.63 | 83.93 ± 1.25 | 80.68 ± 0.96 | 71.01 ± 3.21 |
| bc5cdr | gliner_full_target | 5228 | 1 | 88.17 | 90.51 | 89.32 | n/a |
| bc5cdr | deberta_full_target | 5228 | 3 | 88.31 ± 0.97 | 90.66 ± 0.60 | 89.46 ± 0.23 | n/a |
| fin | deberta_source_only | 0 | 3 | 21.44 ± 0.47 | 23.17 ± 0.84 | 22.26 ± 0.32 | n/a |
| fin | gliner_zeroshot | 0 | 1 | 36.16 | 56.83 | 44.20 | n/a |
| fin | gliner_fewshot | 10 | 3 | 51.04 ± 9.36 | 59.89 ± 14.48 | 53.42 ± 2.31 | 27.32 ± 6.85 |
| fin | gliner_fewshot | 25 | 3 | 57.44 ± 5.25 | 63.92 ± 10.89 | 59.85 ± 3.52 | 46.36 ± 10.44 |
| fin | gliner_fewshot | 50 | 3 | 57.95 ± 0.98 | 74.50 ± 2.11 | 65.18 ± 1.14 | 62.15 ± 3.38 |
| fin | gliner_fewshot | 100 | 3 | 62.97 ± 5.38 | 70.37 ± 3.02 | 66.43 ± 4.14 | 65.85 ± 12.25 |
| fin | gliner_fewshot | 200 | 3 | 60.99 ± 2.17 | 76.93 ± 2.55 | 68.04 ± 2.35 | 70.62 ± 6.95 |
| fin | gliner_full_target | 1018 | 1 | 73.86 | 82.54 | 77.96 | n/a |
| fin | deberta_full_target | 1018 | 3 | 76.96 ± 2.42 | 84.55 ± 0.37 | 80.56 ± 1.28 | n/a |
