# Task 5: Cross-Model Error Analysis (H6)

## Objective

We compare the errors made by RoBERTa, GLiNER, and Qwen on biomedical (BC5CDR) and financial (FIN) named entity recognition.

H6 investigates whether newer models reduce vocabulary-related errors while annotation-rule and boundary errors remain difficult.

We reuse Task 1's error extraction, labeling guide, and weighted error analysis to maintain a consistent methodology.

## Evaluation Setup

All models are evaluated using shared entity spans (O/B-ENTITY/I-ENTITY) and the team's strict exact-span evaluator with BIO repair.

For BC5CDR, the comparison uses the same fixed random sample of 1,000 test sentences used by Qwen. RoBERTa and GLiNER predictions were filtered by sentence ID from their original 5,865-sentence predictions. Their original full-test results are preserved separately.

For FIN, all models use the complete 305-sentence test set.

We compare two conditions per model:
- RoBERTa: source-only and 10-shot fine-tuning.
- GLiNER: zero-shot and 10-shot fine-tuning.
- Qwen: zero-shot and 10 in-context demonstrations.

The adapted conditions use the shared seed-42 target-domain subset. The adaptation mechanisms differ, so results compare complete model systems rather than isolating model architecture.

## Error Analysis Method

We reuse `src/error_analysis_task1.py` to extract:
- False negatives (FN): gold entities without overlapping predictions.
- False positives (FP): predicted entities without overlapping gold entities.
- Boundary errors: overlapping spans without an exact match.
- Seen/unseen entity recall.

We reuse `src/autolabel_task1.py` and Task 1's labeling guide to classify sampled errors as vocabulary, annotation rule, boundary, or other.

Each experiment produces a stratified sample of 100 errors, where available. Error-category percentages are weighted using the underlying FN, FP, and boundary counts.

Human verification covered 50 GLiNER errors from the original full-test analysis and 40 Qwen errors across both domains and settings. One GLiNER automatic classification was changed; the remaining reviewed labels were retained.

The matched BC5CDR GLiNER error categories were generated separately and remain automatically classified. Human-review coverage therefore differs between the full-test and matched-subset analyses.

## Exact-Span F1 Results

| Model | BC5CDR Initial | BC5CDR Adapted | FIN Initial | FIN Adapted |
|---|---:|---:|---:|---:|
| RoBERTa | 18.02 | 64.48 | 19.22 | 65.40 |
| GLiNER | 59.52 | 71.84 | 44.20 | 54.11 |
| Qwen | 61.89 | 68.15 | 31.81 | 45.83 |

Initial refers to source-only RoBERTa and zero-shot GLiNER/Qwen. Adapted refers to 10-shot fine-tuning or 10 in-context demonstrations.

GLiNER achieves the highest adapted F1 on BC5CDR (71.84), while RoBERTa achieves the highest adapted F1 on FIN (65.40).

All selected F1 scores were checked using the team's evaluation pipeline or matched against previously validated Task 1/Task 4 results.

## Estimated Error Categories: BC5CDR

All models are evaluated on the same 1,000 sentences.

| Model | Setting | Vocab | Rule | Boundary | Other |
|---|---|---:|---:|---:|---:|
| RoBERTa | Source-only | 88.8% | 9.4% | 1.5% | 0.3% |
| GLiNER | Zero-shot | 27.5% | 57.2% | 15.3% | 0.0% |
| Qwen | Zero-shot | 26.0% | 54.5% | 19.5% | 0.0% |
| RoBERTa | 10-shot | 34.1% | 49.4% | 16.4% | 0.0% |
| GLiNER | 10-shot | 25.0% | 52.4% | 17.4% | 5.1% |
| Qwen | 10-demo | 26.5% | 58.3% | 15.2% | 0.0% |

GLiNER and Qwen show substantially smaller vocabulary-error shares than source-only RoBERTa. Annotation-rule errors remain a major component of the adapted models' errors.

## Estimated Error Categories: FIN

All models are evaluated on 305 sentences.

| Model | Setting | Vocab | Rule | Boundary | Other |
|---|---|---:|---:|---:|---:|
| RoBERTa | Source-only | 0.0% | 89.2% | 6.6% | 4.2% |
| GLiNER | Zero-shot | 1.4% | 81.8% | 14.4% | 2.4% |
| Qwen | Zero-shot | 0.7% | 91.3% | 6.0% | 2.0% |
| RoBERTa | 10-shot | 2.5% | 67.0% | 14.5% | 15.9% |
| GLiNER | 10-shot | 10.2% | 80.6% | 2.0% | 7.2% |
| Qwen | 10-demo | 1.5% | 86.1% | 4.2% | 8.2% |

FIN errors are predominantly classified as annotation-rule errors. This is consistent with its unusual treatment of contractual roles and entity boundaries.

Percentages are weighted estimates from sampled errors, not exact labels for every error. Changes in category percentages do not necessarily imply corresponding changes in absolute error counts.

## Representative Errors

### Biomedical Domain

- Qwen predicts "oxygen saturation" where the gold span is "oxygen": boundary mismatch.
- Qwen predicts "hypersensitivity reaction" where the gold span is "hypersensitivity": boundary mismatch.
- Qwen misses "neuropathy": vocabulary-related miss under Task 1's taxonomy.
- Qwen predicts "DRG", referring to dorsal root ganglia, which falls outside BC5CDR's chemical/disease scope: annotation-rule mismatch.

These examples illustrate that models may recognize meaningful biomedical expressions while disagreeing with the dataset's exact annotation boundaries or entity scope.

### Financial Domain

- Qwen misses "Borrower", a contractual role annotated as an entity in FIN: annotation-rule mismatch.
- Qwen predicts "Servicer" where FIN provides no corresponding gold entity: annotation-rule mismatch.
- Qwen predicts "Union Bank of California NA" where FIN separates organization and location spans: annotation-rule mismatch.
- Qwen predicts "James P . Walker" where the gold span is "James P": boundary mismatch, with a potentially incomplete gold annotation.

These examples highlight the importance of annotation conventions when interpreting cross-domain NER performance.

## Qwen Output Validity

Qwen also produces generation or alignment failures that encoder-based taggers do not encounter in the same form.

| Domain | Setting | Invalid JSON | Unaligned | Total Invalid Rate |
|---|---|---:|---:|---:|
| BC5CDR | Zero-shot | 0 | 18 | 1.80% |
| BC5CDR | 10-demo | 0 | 19 | 1.90% |
| FIN | Zero-shot | 5 | 9 | 4.59% |
| FIN | 10-demo | 12 | 10 | 7.21% |

These failures are recorded separately from the error-category analysis.

## Interpretation of H6

The results provide partial support for H6.

Newer models have a substantially lower estimated vocabulary-error share than source-only RoBERTa on BC5CDR. However, annotation-rule and boundary errors remain important.

FIN is especially challenging: rule-related errors dominate the estimated error distribution across all three models, and Qwen does not consistently outperform the smaller encoder-based systems.

The findings suggest that stronger pretrained models alone do not guarantee agreement with domain-specific annotation conventions.

However, the results do not isolate model architecture from pretraining, adaptation method, or annotation effects. Error-category shares must also be interpreted alongside F1 and absolute error counts.

## Limitations

1. Error categories are estimated using stratified samples and heuristic labels.
2. Human review covered selected errors rather than all errors.
3. Matched BC5CDR GLiNER categories were not separately human-reviewed.
4. BC5CDR's three-model comparison uses 1,000 rather than all 5,865 test sentences.
5. The main comparison uses seed 42 rather than reporting variability across all seeds.
6. FIN contains repeated contractual roles and potentially inconsistent or incomplete gold spans.
7. Seen/unseen statistics use different reference vocabularies depending on the adaptation setting; they do not establish actual pretraining exposure.
8. Qwen uses in-context demonstrations, while RoBERTa and GLiNER use fine-tuning.
9. Potential overlap between evaluation material and LLM pretraining data cannot be ruled out.
10. Automatic error labels describe observed patterns and should not be interpreted as proven causal explanations.

## Reproducibility and Outputs

Main scripts:
- `src/task5_matched_mohamad.py`
- `src/task5_extract_mohamad.py`
- `src/task5_compare_mohamad.py`
- `src/task5_final_mohamad.py`

Main outputs:
- `results/mohamad/task5/final_comparison.csv`
- `results/mohamad/task5/matched_bc5cdr/`
- `results/mohamad/task5/qwen_fin/`
- `results/mohamad/task5/label_tally.json`
- `results/mohamad/task5/comparison.csv`

The original Task 1, GLiNER, and Qwen prediction files remain unchanged.

## Conclusion

The matched cross-model analysis shows that stronger pretrained systems improve recognition of biomedical entities but do not eliminate annotation-rule and boundary mismatches.

GLiNER performs best among the selected adapted systems on BC5CDR, whereas RoBERTa performs best on FIN. Qwen provides competitive biomedical performance but continues to struggle with financial annotation conventions and structured-output reliability.

Overall, H6 receives partial support: vocabulary-related errors are less prominent for newer models, but annotation conventions remain a substantial obstacle to reliable cross-domain NER.
