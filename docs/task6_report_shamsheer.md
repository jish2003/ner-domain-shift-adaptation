# What Should the First Labels Teach? Domain Shift and Annotation Conventions in NER

Group 24, CSCI 544 | Working report, 2026-11-29

## 1. Problem and contribution

We study which labeled examples help a news-trained NER model adapt to biomedical and financial text, and whether stronger pretrained models remove the same kinds of errors. The input is a tokenized sentence. The output is one O/B-ENTITY/I-ENTITY label per original token. We evaluate shared entity boundaries; we do not compare the domains' incompatible native entity types.

Our contribution is an empirical comparison of selection strategies, model systems, annotation conventions, and evaluation choices on the same data. We retain the sentence-budget curves as a baseline and use error analysis to interpret the gains.

RoBERTa [1] supplies the original news-trained baseline. We add DeBERTa-v3 [2], the specialist NER model GLiNER [3], and the instruction model Qwen3-8B [4]. GLiNER already studies generalist NER and comparisons with LLMs. Our narrower question concerns example selection and dataset-specific conventions across these two target domains.

## 2. Data and experimental setup

| Domain | Dataset | Train | Validation | Test |
|---|---|---:|---:|---:|
| News | CoNLL-2003 [5] | 14,041 | 3,250 | 3,453 |
| Biomedical | BC5CDR [6, 8] | 5,228 | 5,330 | 5,865 |
| Financial | FIN loan agreements [7, 8] | 1,018 | 150 | 305 |

BC5CDR and FIN use the TNER-formatted data [8]. Counts in this table come from the fingerprinted shared files. The FIN dataset card's summary table lists different split counts; reproductions should use the saved files and hashes rather than that summary table.

We preserve the team's processed splits and gold labels. Our original FiNER-139 audit found 37 annotated entities in 100 inspected examples, all containing numeric values. We replaced it with FIN because that sample did not fit the intended shared entity-span task; the audit does not establish that all of FiNER-139 has that property.

For RoBERTa, we train on news, test without target adaptation, and then fine-tune with 10, 25, 50, 100, or 200 target sentences. We compare random, entity-rich, diverse, and uncertainty-based selection. Jishan also ran length-filtered diverse and uncertainty variants after inspecting the original failures; we label these as exploratory. Equal sentence counts do not imply equal token or entity counts.

Entity-rich selection ranks the candidate pool using gold entity counts. We treat it as an oracle analysis of annotation density: its ten-sentence training budget excludes the labels used to rank the pool. Diverse and uncertainty selection use model representations and predicted entropy, respectively. Their separate selection pass also has a compute cost outside the saved training-driver timings.

The encoder trainer uses a maximum of 256 subwords and supervises the first subword of each word. It writes one label per original word and assigns O to words beyond the truncation limit. Full baselines select the best validation epoch. Few-shot runs use the team's fixed-step setup and shared subsets. The source and full-target RoBERTa baselines use seeds 42, 43, and 44; existing few-shot runs start from the seed-42 news checkpoint, so their three seeds do not measure variability across three independent source checkpoints.

GLiNER uses `urchade/gliner_medium-v2.1`, revision `40ec419335d09393f298636f471328b722c6da9e`. Its zero-shot threshold uses labeled validation data, which adds supervision beyond a label-free zero-shot setup. Qwen uses `Qwen/Qwen3-8B`, revision `b968826d9c46dd6066d109eabc6255188de91218`, with greedy Transformers generation and thinking disabled. Qwen conditions include zero-shot, written guidelines, and 10 or 25 demonstrations. GLiNER/RoBERTa fine-tuning and Qwen in-context learning are different adaptation procedures; comparisons describe the complete systems.

Zero-shot GLiNER receives the same five label names in both domains: chemical, disease, person, organization and location. Its fine-tuned runs use the generic label entity. Qwen receives domain-specific label lists. These scope differences also limit an architecture-only interpretation of the zero-shot rankings.

### Evaluation

We use micro precision, recall, and F1. Strict scoring requires both entity boundaries to match. Relaxed scoring requires at least one shared original token and finds a maximum one-to-one matching; a merged prediction cannot receive credit for several gold entities. Both modes use the same BIO repair policy for predictions. We leave gold labels unchanged.

The three-model BC5CDR comparison uses Qwen's fixed 1,000-sentence test sample. We filter other models' predictions by the same IDs and verify identical tokens and gold labels. Full-test results remain separate. FIN comparisons use all 305 test sentences. We report F1 on a 0-100 scale here; the CSVs store 0-1 values. Seed summaries use the sample standard deviation.

## 3. Results

### Baselines on the full test sets

| Model | Condition | Seeds | News strict F1 | BC5CDR strict F1 | FIN strict F1 |
|---|---|---:|---:|---:|---:|
| RoBERTa | Source only | 3 | 96.07 +/- 0.23 | 18.79 +/- 1.33 | 17.95 +/- 1.15 |
| RoBERTa | Full target | 3 | n/a | 88.15 +/- 0.08 | 78.52 +/- 1.62 |
| DeBERTa-v3 | Source only | 3 | 96.44 +/- 0.11 | 17.19 +/- 3.74 | 22.26 +/- 0.32 |
| DeBERTa-v3 | Full target | 3 | n/a | 89.46 +/- 0.23 | 80.56 +/- 1.28 |

### Selection at fixed sentence budgets

All entries below use full test sets and three seeds. The CSV contains all five original budgets; this table selects 10, 50 and 200.

| Domain | Selection | 10 sentences | 50 sentences | 200 sentences |
|---|---|---:|---:|---:|
| bc5cdr | random | 65.67 +/- 1.23 | 71.48 +/- 0.25 | 77.57 +/- 0.99 |
| bc5cdr | entity rich (oracle) | 63.79 +/- 1.70 | 73.80 +/- 0.51 | 77.88 +/- 0.50 |
| bc5cdr | diverse | 53.84 +/- 9.56 | 65.11 +/- 1.39 | 75.17 +/- 0.35 |
| bc5cdr | uncertainty | 43.76 +/- 4.43 | 62.22 +/- 2.05 | 79.12 +/- 0.08 |
| bc5cdr | diverse len10 (exploratory) | 63.85 +/- 1.47 | 71.88 +/- 1.52 | 78.44 +/- 0.25 |
| bc5cdr | uncertainty len10 (exploratory) | 28.35 +/- 6.69 | 68.25 +/- 0.63 | 79.00 +/- 0.43 |
| fin | random | 64.61 +/- 4.58 | 74.18 +/- 1.29 | 76.93 +/- 2.40 |
| fin | entity rich (oracle) | 68.86 +/- 0.38 | 67.47 +/- 1.48 | 72.39 +/- 2.27 |
| fin | diverse | 53.02 +/- 9.48 | 68.82 +/- 3.23 | 76.82 +/- 2.08 |
| fin | uncertainty | 40.21 +/- 1.99 | 66.20 +/- 3.42 | 77.27 +/- 1.06 |
| fin | diverse len10 (exploratory) | 64.20 +/- 6.41 | 74.96 +/- 1.75 | 78.07 +/- 1.10 |
| fin | uncertainty len10 (exploratory) | 67.63 +/- 4.51 | 76.02 +/- 2.77 | 76.46 +/- 2.68 |

No strategy wins across domains and budgets. Entity-rich selection improves BC5CDR at 25 and 50 sentences (71.00 and 73.80 versus random 68.64 and 71.48), but trails random on FIN at 50-200. Unfiltered diverse and uncertainty selection often choose short or entity-poor sentences at small budgets. Length filtering helps some conditions, but does not make uncertainty selection reliable: its BC5CDR 10-sentence mean falls to 28.35. These observations support inspecting example content and annotation density alongside sentence counts.

### Strict versus relaxed F1 on matched test data

BC5CDR uses the shared 1,000 sentences; FIN uses all 305. Each cell gives strict / relaxed mean F1. The machine-readable tables include precision, recall, counts, individual seeds and standard deviations for both modes.

| Model | Condition | Seeds | BC5CDR strict / relaxed | FIN strict / relaxed |
|---|---|---:|---:|---:|
| RoBERTa | source only | 3 | 18.92 / 21.17 | 17.95 / 32.05 |
| DeBERTa-v3 | source only | 3 | 17.97 / 20.19 | 22.26 / 35.70 |
| GLiNER | zeroshot | 1 | 59.52 / 72.29 | 44.20 / 59.75 |
| Qwen3-8B | zeroshot | 1 | 61.89 / 75.01 | 31.81 / 41.19 |
| RoBERTa | 10-shot random | 3 | 65.78 / 74.06 | 64.61 / 74.80 |
| GLiNER | 10-shot fine-tuning | 3 | 68.01 / 76.84 | 53.42 / 59.69 |
| Qwen3-8B | demos10 | 3 | 66.04 / 75.85 | 46.08 / 51.98 |
| Qwen3-8B | guideline | 1 | 59.58 / 75.90 | 45.68 / 52.98 |
| Qwen3-8B | demos25 | 3 | 66.53 / 76.26 | 51.40 / 57.23 |
| RoBERTa | full target | 3 | 88.12 / 92.84 | 78.52 / 87.98 |
| DeBERTa-v3 | full target | 3 | 89.66 / 93.84 | 80.56 / 87.92 |
| GLiNER | full target | 1 | 88.91 / 92.77 | 77.96 / 86.06 |

GLiNER has the highest mean strict F1 among the three 10-example systems on matched BC5CDR (68.01), while RoBERTa leads on FIN (64.61). These are descriptive comparisons; we do not claim significance from the mean rankings.

Relaxed scoring raises Qwen zero-shot F1 by 13.12 points on BC5CDR and 9.38 on FIN. It also raises GLiNER zero-shot F1 by 12.77 and 15.56 points. Boundary tolerance therefore affects several model families. We retain strict F1 as the primary metric and use overlap F1 to describe boundary sensitivity.

Qwen guidelines raise FIN strict F1 from 31.81 to 45.68, close to the 10-demo mean of 46.08. On BC5CDR, they lower strict F1 from 61.89 to 59.58, although relaxed F1 rises from 75.01 to 75.90. Written rules help in some settings, but these results do not establish that guidelines can replace labeled examples across domains.

## 4. Error analysis and interpretation

Shibhya's Task 1 and Tawfeeq's Task 5 compare missed, extra, and boundary-mismatched spans, then assign vocabulary, rule, boundary, or other labels to stratified samples. They weight sample proportions by the underlying error counts. These labels describe error patterns; they do not causally separate vocabulary knowledge from annotation knowledge.

On the shared BC5CDR sample, the estimated vocabulary share is 88.8% for source-only RoBERTa, 27.5% for zero-shot GLiNER, and 26.0% for zero-shot Qwen. After ten examples, rule and boundary mismatches remain common. In FIN, rule labels account for roughly 67-91% of sampled, reweighted errors across the selected systems. Examples include missing the role "Borrower", predicting unannotated "Servicer", and disagreeing over the boundaries of "Union Bank of California NA".

Task 1's blind validation initially agreed on 46% of 50 cases (kappa 0.29). After refining definitions using those same cases, agreement rose to 88% (kappa 0.82). The latter is an in-sample agreement measure. Task 5 reviewed 50 full-test GLiNER errors and 40 Qwen errors; its matched-sample GLiNER categories did not receive a separate human check. We do not present these estimates as exhaustive human annotations.

## 5. Compute cost and output validity

### Recorded run measurements

Qwen runs use an A40; the GLiNER production scripts request a V100. These are different GPUs, test sizes and batching regimes. Three-seed rows show arithmetic means, not pooled measurements.

| System | Domain | Seeds | Test sentences/run | Reported GPU-hours/run | Seconds/sentence | Invalid outputs |
|---|---|---:|---:|---:|---:|---:|
| GLiNER zeroshot | bc5cdr | 1 | 5,865 | 0.0298 | 0.0183 | n/a |
| GLiNER zeroshot | fin | 1 | 305 | 0.0016 | 0.0188 | n/a |
| GLiNER 10-shot | bc5cdr | 3 | 5,865 | 0.0453 | 0.0202 | n/a |
| GLiNER 10-shot | fin | 3 | 305 | 0.0174 | 0.0211 | n/a |
| Qwen3-8B zeroshot | bc5cdr | 1 | 1,000 | 0.0346 | 0.1016 | 1.80% |
| Qwen3-8B zeroshot | fin | 1 | 305 | 0.0235 | 0.2482 | 4.59% |
| Qwen3-8B guideline | bc5cdr | 1 | 1,000 | 0.0437 | 0.1488 | 2.20% |
| Qwen3-8B guideline | fin | 1 | 305 | 0.0280 | 0.2923 | 2.95% |
| Qwen3-8B demos10 | bc5cdr | 3 | 1,000 | 0.0705 | 0.2448 | 1.97% |
| Qwen3-8B demos10 | fin | 3 | 305 | 0.0386 | 0.4179 | 5.25% |
| Qwen3-8B demos25 | bc5cdr | 3 | 1,000 | 0.1421 | 0.5031 | 2.17% |
| Qwen3-8B demos25 | fin | 3 | 305 | 0.0754 | 0.8386 | 4.70% |

Qwen GPU-hours include model loading and generation; its latency covers batched generation. Batch sizes are 16 for zero-shot/guidelines, 8 for ten demos, and 4 for 25 demos. GLiNER GPU-hours include training plus test inference and omit loading/validation tuning. Its latency covers test inference. We cannot treat these timing definitions as the same end-to-end benchmark.

### Task 2 driver timings

| Selection | Completed conditions | Recorded subprocess seconds |
|---|---:|---:|
| entity_rich | 30 | 2455.4 |
| diverse | 30 | 1672.7 |
| uncertainty | 30 | 1616.5 |
| diverse_len10 | 18 | 1143.0 |
| uncertainty_len10 | 18 | 1048.6 |

These driver times include subprocess startup, training and evaluation, using the last saved timing per condition. They exclude separate subset-selection preprocessing and do not measure isolated inference latency.

Slurm accounting recovered 65 GPU allocations from the available logs. Qwen's three recorded jobs total 1.1731 allocated GPU-hours, including the timed-out job; the selection jobs total 2.2669. These are available-log totals, including retries and smoke checks, rather than a complete project budget. The CSV labels jobs with unclear names as unclassified. Do not add allocated job hours to measured run hours.

Older encoder runs do not record inference time separately. We leave those cells blank in the CSV and report allocation times where available; we do not substitute training time for inference latency. Annotation time for creating guidelines was not recorded.

We retain invalid Qwen outputs in evaluation. Invalid JSON yields all-O predictions; alignment failures retain any successfully aligned spans and record the failure. Excluding these sentences would change the denominator and overstate system performance. Encoder/GLiNER JSON-generation failure rates are not applicable.

## 6. Reproducibility and FIN audit

The Task 6 helper produces only three aggregate files under `results/shamsheer/task6/`: `scores.csv`, `costs.csv`, and `provenance.json`. The provenance records split SHA-256 hashes, semantic gold/prediction fingerprints, sample IDs, subset IDs, run metadata, source hashes, environment versions, prompt templates, guidelines, and Slurm accounting. Source hashes describe the inspected code; old runs without saved environments do not become fully reproducible retroactively.

### Seven native BIO transitions across five FIN sentences

Token indices below are zero-based. These type changes already occur in the raw data. The shared ENTITY mapping hides them and may obscure intended boundaries. We record the cases without editing gold or asserting a unique correction.

| Split | Sentence | Token | Previous tag | Current tag |
|---|---|---|---|---|
| Train | 00060 | 19: Airland | B-PER | I-ORG |
| Train | 00246 | 12: bank | B-LOC | I-ORG |
| Train | 00246 | 13: of | I-ORG | I-LOC |
| Train | 00840 | 36: International | I-LOC | I-ORG |
| Test | 00040 | 31: Bank | I-LOC | I-ORG |
| Test | 00080 | 6: Lender | B-LOC | I-PER |
| Test | 00080 | 7: 138 | I-PER | I-LOC |

Review these boundaries with the dataset documentation before reporting native typed scores. Our shared-span scores retain the published labels.

### Commands and verification

From `/project2/xiangren_1987/group24`, the debug submissions were:

```bash
sbatch --partition=debug --gres=gpu:1 --time=00:15:00 --export=ALL,SEED=43,LIMIT=200,EPOCHS=1,OUT_ROOT=results/shamsheer/task6_debug scripts/moyn_source_only.sbatch
sbatch --partition=debug --gres=gpu:1 --time=00:15:00 --export=ALL,SEED=43,LIMIT=200,EPOCHS=1,OUT_ROOT=results/shamsheer/task6_debug scripts/moyn_target_full.sbatch
```

Jobs 15096234 and 15096238 completed; the three debug training runs wrote all five expected 200-sentence prediction files. Their zero F1 after one epoch is not a result used in the report. Production submissions were:

```bash
sbatch --export=ALL,SEED=43 scripts/moyn_source_only.sbatch
sbatch --export=ALL,SEED=43 scripts/moyn_target_full.sbatch
sbatch --export=ALL,SEED=44 scripts/moyn_source_only.sbatch
sbatch --export=ALL,SEED=44 scripts/moyn_target_full.sbatch
```

These map to jobs 15096423-15096426 in that order. Each requests one V100, four CPU cores, 32 GB RAM, and a two-hour limit. We checked that their output folders did not exist before submission. The trainer and existing seed-42 outputs remain unchanged. Both scripts now accept debug overrides and limit their final permission update to the new run's folder.

The RoBERTa baseline settings are learning rate 5e-5, training batch size 16, evaluation batch size 64, weight decay 0.01, 10% warmup, and FP16 on NVIDIA GPUs. Source training allows three epochs; target training allows five, with validation F1 selecting the checkpoint and early-stopping patience two. Saved subset runs use 200 steps. The source hashes and run metadata accompany the results.

```bash
source /project2/xiangren_1987/group24/setup.sh
bash -n scripts/moyn_source_only.sbatch scripts/moyn_target_full.sbatch
python -B -m unittest discover -s src -p test_evaluate_shamsheer.py
python -B src/task6_shamsheer.py
```

The final collection contains 343 score rows and 289 cost records, with no missing RoBERTa baseline folders. We verified that all nine processed data files and the 226 prediction files from before this rerun retain their original SHA-256 hashes. The evaluator passed 37 tests on CARC. The score collector checks dataset identity and reproduces all 84 saved exact-span reports. An initial CPU wrapper failed because it used a relative setup path; the corrected wrapper uses the absolute path above. The first scoring pass also exposed a Slurm filename parser issue, which we corrected before producing the final cost table. Neither issue changed predictions or gold labels.

The final evaluation ran as CPU job 15096468, with a success dependency on all four production jobs:

```bash
sbatch --job-name=task6_evaluation --account=xiangren_1987 --partition=debug --cpus-per-task=1 --mem=8G --time=00:15:00 --dependency=afterok:15096423:15096424:15096425:15096426 --output=logs/task6_evaluation_%j.out --wrap='cd /project2/xiangren_1987/group24 && source /project2/xiangren_1987/group24/setup.sh && python -B src/task6_shamsheer.py'
```

Implementation changes stay within Task 6:

| File | Change |
|---|---|
| `src/evaluate_shamsheer.py` | Add optional overlap matching; retain exact defaults and old-report compatibility. |
| `src/test_evaluate_shamsheer.py` | Extend the existing tests for overlap, one-to-one matching, and report compatibility. |
| `src/task6_shamsheer.py` | New helper for scoring saved predictions, collecting costs and recording provenance. |
| `scripts/moyn_source_only.sbatch`, `scripts/moyn_target_full.sbatch` | Add debug overrides and scope the final permission update to the run's own output. |
| `docs/README_evaluation_shamsheer.md` | Document matching modes, helper usage and debug commands. |
| `docs/task6_report_shamsheer.md` | Integrate the team results and Task 6 findings in this working report. |
| `.gitignore` | Allow only the three Task 6 aggregate files under the new results folder. |

CARC's original batch scripts were not group-writable. We replaced those two files with the prepared versions and verified that their SHA-256 hashes match the local copies. We did not pull or reset the shared CARC checkout, which contains teammates' uncommitted work. At inspection, the CARC Git revision was `be18b32` and GitHub was `00ea37f`; the provenance preserves the working-file hashes rather than treating either commit alone as the complete experiment state. Tasks 3 and 5 also have source files on CARC that their owners have not yet added to GitHub.

## 7. Feedback received -> how we addressed it

| Feedback | Response in the completed study |
|---|---|
| The original problem and RoBERTa-only framing felt dated. | We focus on which examples and annotation conventions matter, retain RoBERTa as a reference, and add DeBERTa-v3, GLiNER, and Qwen3-8B. |
| The Option 2 email exchange with Hirona raised the scope of example selection and vocabulary/rule analysis. | We compare selection strategies and integrate Tasks 1 and 5. We describe the analysis as observational and avoid claiming a causal decomposition. The team should preserve the email if quoting its exact wording. |
| Midterm comments asked us to name the LLM and prioritize the study. | We identify Qwen3-8B, its revision and actual inference setup. We prioritize the existing controlled comparisons and evaluation audit over adding more models. |
| Sentence counts alone provide a limited contribution. | We report selection behavior, error patterns, strict/relaxed sensitivity, generation validity, and available compute measurements alongside budget curves. |

## 8. Limitations

- Collapsing types loses entity-type information and can hide the seven FIN transitions. These results evaluate span recognition, not native typed NER.
- Most repeated experiments use only three seeds. GLiNER zero-shot/full-target, Qwen zero-shot/guidelines, and the selected cross-model error comparison use seed 42. We do not claim significance from small mean differences.
- Seed 42's original RoBERTa baselines predate the reruns and lack a saved environment record. Software differences could contribute to the variation across runs; the provenance records the current evaluation environment.
- FIN has 305 test sentences and 315 shared gold entities. Task 1 found that 47-68% of test entity occurrences appear in just ten sampled target training sentences. Repeated party names and roles limit generalization claims.
- We cannot rule out benchmark exposure during model pretraining. "Unseen" in the error analysis means absent from the selected labeled reference data, not absent from pretraining.
- RoBERTa dates to 2019 and serves as the historical reference. Adding newer models does not isolate pretraining data, size, architecture, or adaptation method.
- Selection conditions differ in entity/token counts. The length-filtered variants followed inspection of earlier results and need an independent confirmation set.
- The error taxonomy and limited human review constrain the vocabulary/rule interpretation. Changes in category shares can also reflect changes in the total number of errors.
- BC5CDR LLM comparisons use a 1,000-sentence sample. GPU types, batching and timing boundaries differ, and some older runs lack per-stage timings. We do not infer an architecture-only speed ranking. We also lack a saved audit of the labeled material used to write guidelines, so we do not describe them as having zero annotation cost.

## 9. Report integration

The sections above integrate the available outputs for Task 1 (error decomposition), Task 2 (selection), Task 3 (Qwen), Task 4 (GLiNER/DeBERTa), Task 5 (cross-model errors), and Task 6 (evaluation, costs and reproducibility). Before submission, the team should confirm authorship, the course template/page limit, and the wording of the TA email. These editorial checks require no additional experiments.

Completion audit: all 236 expected prediction conditions are present across 343 score rows. Recalculation reproduced all 121 seed summaries and all 84 earlier exact-score reports. The 224 measured run records and 65 allocated job records contain no duplicate run folders or job IDs. A separate exhaustive matching solver agreed with the overlap scorer on 2,000 generated cases. Live CARC checks verified the six saved seed-43/44 training configurations, successful job exits, and the hashes of the saved evaluation inputs. This audit required no new training or prediction runs. Older encoder inference timings remain unavailable, as documented above.

## References

1. Liu et al. 2019. [RoBERTa: A Robustly Optimized BERT Pretraining Approach](https://arxiv.org/abs/1907.11692).
2. He et al. 2023. [DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing](https://arxiv.org/abs/2111.09543).
3. Zaratiana et al. 2024. [GLiNER: Generalist Model for Named Entity Recognition using Bidirectional Transformer](https://aclanthology.org/2024.naacl-long.300/).
4. Yang et al. 2025. [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388).
5. Tjong Kim Sang and De Meulder. 2003. [Introduction to the CoNLL-2003 Shared Task: Language-Independent Named Entity Recognition](https://aclanthology.org/W03-0419/).
6. Wei et al. 2016. [Assessing the state of the art in biomedical relation extraction: overview of the BioCreative V chemical-disease relation (CDR) task](https://doi.org/10.1093/database/baw032).
7. Salinas Alvarado, Verspoor, and Baldwin. 2015. [Domain Adaption of Named Entity Recognition to Support Credit Risk Assessment](https://aclanthology.org/U15-1010/).
8. TNER. Dataset cards and converted data: [BC5CDR](https://huggingface.co/datasets/tner/bc5cdr) and [FIN](https://huggingface.co/datasets/tner/fin).
