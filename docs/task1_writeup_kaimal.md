# Task 1: Error decomposition (H4): vocabulary vs. annotation rules

*Shibhya Kaimal · Group 24 · 2026-11-19 · RoBERTa source-only and 10-shot runs*

**H4:** most of the cross-domain drop comes from annotation rules (what counts as an
entity, where it ends), not from unfamiliar vocabulary.

**Answer:** it depends on the domain. **FIN errors are about annotation rules from
the start. BC5CDR errors begin as domain-term errors, and 10 labeled sentences turn
them mostly into rule errors.** In both domains, the errors left after adaptation are
mostly rule-type, and those are what newer models (Tasks 3–5) need to fix.

## Method

1. **Extract errors.** For each test sentence, we compare predicted and gold spans with
   the team evaluator's span logic (`spans()` from `src/evaluate_shamsheer.py`, BIO
   repair). Error types:
   - `fn`: a gold span with no overlapping prediction
   - `fp`: a predicted span with no overlapping gold span
   - `boundary`: a gold span overlapped by a prediction with the wrong edges

   The extracted counts reproduce the reported scores exactly: source-only F1 is
   18.15 (BC5CDR) and 19.22 (FIN), and mean 10-shot BC5CDR F1 is 65.67.
2. **Seen vs. unseen recall.** We split gold test entities by whether their lowercased
   text appears among the entities in the model's training data. For source-only that
   is CoNLL train; for 10-shot it is that seed's 10 target sentences.
3. **Label causes.** We draw a stratified sample of 100 errors per (domain, model),
   with 34 fn, 33 fp and 33 boundary. Each error is labeled `vocab`, `rule`,
   `boundary` or `other` using data-backed rules (`src/autolabel_task1.py`; the rules
   are listed in its header and defined in `docs/labeling_guide_task1_kaimal.md`).
   Sample shares are reweighted by the true error-type counts.
4. **Validate the labels.** One annotator labeled 50 random sample rows blind to the
   automatic labels.

## Results

**Error counts (10-shot = seed 42)**

| | gold | FN | FP | boundary | P | R | F1 |
|---|---|---|---|---|---|---|---|
| BC5CDR source-only | 9,809 | 8,567 | 996 | 149 | 48.9 | 11.1 | 18.2 |
| BC5CDR 10-shot | 9,809 | 2,069 | 3,102 | 1,022 | 61.0 | 68.5 | 64.5 |
| FIN source-only | 315 | 199 | 220 | 54 | 18.8 | 19.7 | 19.2 |
| FIN 10-shot | 315 | 37 | 142 | 37 | 57.1 | 76.5 | 65.4 |

Adaptation **turns misses into over-tagging.** BC5CDR FNs fall about 4×, while FPs
rise about 3× and boundary errors about 7×.

**Seen vs. unseen recall (10-shot = mean of seeds 42–44)**

| | entities seen in training | recall seen | recall unseen |
|---|---|---|---|
| BC5CDR source-only | 76 / 9,809 (0.8%) | 52.6 | 10.8 |
| BC5CDR 10-shot | 48–218 / 9,809 (≤2.2%) | 93.6 | **67.0** |
| FIN source-only | 29 / 315 (9%) | 51.7 | 16.4 |
| FIN 10-shot | 149–213 / 315 (47–68%) | 85.4 | 45.0 |

On BC5CDR, recall on entities **not** in the 10 sentences rises from 10.8 to 67.0.
Ten sentences cannot teach roughly 9,600 new chemical and disease names. They mostly
teach the *rule* ("tag drug and disease terms"), applied to words RoBERTa's
pretraining already knows.

**Error causes (sample labels reweighted to all errors)**

| | vocab | rule | boundary | other |
|---|---|---|---|---|
| BC5CDR source-only | **88%** | 10% | 1% | 1% |
| BC5CDR 10-shot | 33% | **50%** | 15% | 2% |
| FIN source-only | 0% | **89%** | 7% | 4% |
| FIN 10-shot | 3% | **67%** | 15% | 16% |

**Label validation.** The first blind pass agreed with the automatic labels on 46% of
rows (Cohen's κ = 0.29). The disagreements were systematic and came from three
definitional questions, which we resolved and wrote into the guide:
- ordinary words the dataset tags (Borrower, Lender) count as `rule`
- out-of-scope entities the model tags (Spain, Servicer, LV) count as `rule`
- spans the model merged where the dataset splits them count as `rule`

After the resolution, agreement on the same 50 rows is 88% (κ = 0.82). This is
optimistic, because the rules were refined on these rows. A held-out check is pending.

## Typical errors

- **BC5CDR vocab** (source-only misses): *propofol, levodopa, nifedipine, cardiotoxicity,
  alpha-fluoro-beta-alanine*.
- **BC5CDR rule** (10-shot over-tagging): *Spain, LV* (left ventricle), *hepatocyte,
  NSAIDs*. These are plausible entities, but BC5CDR only tags chemicals and diseases.
- **FIN rule:** missed *Borrower, Lender, Bank* (FIN tags contract roles). Over-tagged
  *Delaware, Servicer, Securities Act of 1933, International Chamber of Commerce*.
  Merged *Union Bank of California*, where FIN tags *Union Bank* and *California*.
- **Boundary:** *[acute] myocardial infarction* (modifier dropped); *Prenatal cocaine*
  (modifier added); *nephrogenic diabetes | insipidus* (one span split).

## Caveats

- **The definitions shape the BC5CDR shift.** Missed BC5CDR entities are labeled
  `vocab` (every gold entity is a domain term), and over-tagging is mostly `rule`.
  Because adaptation turns misses into over-tagging, part of the vocab→rule shift
  follows from these definitions. The seen/unseen recall result is the independent
  evidence for it.
- **"Vocab" means unfamiliar to the news fine-tuning data**, not unknown to RoBERTa.
  Pretraining has likely seen many of these terms.
- **FIN is small and repetitive.** It has only 315 test entities, and 47–68% of them
  appear in just 10 training sentences (the same party names and roles recur), so FIN
  10-shot gains are partly memorization.
- **Some FIN gold labels look inconsistent.** *Borrower* is tagged PER, and names are
  cut short (*Douglas S*, *Richard G*). The 16% `other` for FIN 10-shot is mostly
  noise and suspect gold labels.
- The cause labels come from one human annotator and an automatic labeler. The
  agreement figure is in-sample until the held-out check is done.

## Slide version

- News-trained RoBERTa falls from 95.9 to about 18–19 F1 on biomedical and financial text.
- **Biomedical:** 88% of errors are unfamiliar domain terms. After 10 labeled sentences,
  recall on terms *never shown* jumps from 11% to 67%, and half of the remaining errors
  are rule errors (tagging out-of-scope things like Spain or the left ventricle).
- **Financial:** 89% of errors are annotation rules from the start (FIN tags "Borrower";
  it doesn't tag "Delaware").
- **Takeaway:** the remaining errors are about conventions, not words. That is the gap
  a bigger, more broadly pretrained model shouldn't close on its own (H6, Tasks 3–5).

## Files

- Code: `src/error_analysis_task1.py`, `src/autolabel_task1.py`
- Guide: `docs/labeling_guide_task1_kaimal.md`
- Outputs (`results/kaimal/task1/`):
  - `summary.json`: counts, seen/unseen recall
  - `errors_*.csv`: samples
  - `errors_*_labeled.csv`: labels with evidence
  - `label_tally.json`: weighted shares
  - `agreement_blind_50_kaimal.csv`: human labels (`human_label` = first pass,
    `human_label_v2` = after the definitions were agreed)
  - `agreement_key_50.csv`: the automatic labels for those 50 rows
- Reproduce:
  ```bash
  source setup.sh
  python src/error_analysis_task1.py
  python src/autolabel_task1.py --summary results/kaimal/task1/summary.json results/kaimal/task1/errors_{bc5cdr,fin}_{source_only,fewshot10_42}.csv
  ```
