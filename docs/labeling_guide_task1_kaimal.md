# Task 1 error labeling guide (H4: vocabulary vs. annotation rules)

Files: `results/kaimal/task1/errors_{bc5cdr,fin}_{source_only,fewshot10_42}.csv`
(100 rows each: ~34 `fn`, 33 `fp`, 33 `boundary`). In `context`, gold spans are
in `[ ]` and predicted spans in `{ }`. Fill `label` with exactly one of the four
labels below, and use `note` for a short reason (a few words).

The question for every row: **would knowing the words fix this, or knowing the dataset's rules?**

## Labels

**`vocab`** — the model does not recognize the word/term as a name, but a person who
knows the target dataset's rules would mark it. Typical: unfamiliar drug, disease,
gene-like abbreviation, rare company name.
- fn `Plasma [propofol] levels were measured …` — propofol is a drug; model doesn't know it.
- fn `… [nisoldipine] … for use in [angina]` — specialized drug name.

**`rule`** — the model's decision is defensible in general English/news, but the target
dataset's guidelines decide otherwise: what *counts* as an entity, or which types are in scope.
- fp `… in patients with {HIV} …` — HIV is a real name, but BC5CDR here annotates the disease phrase, not the virus.
- fp `{Preventive Services Task Force}` — a valid organization in news; BC5CDR only annotates chemicals and diseases.
- fp `a {Delaware} limited liability company` — a location in news; FIN does not tag it in this boilerplate.
- fn `THE [BANK] AND THE [BORROWER]` — FIN tags contract roles as entities; news-style NER would not.

**`boundary`** — the model found the right entity but its start/end is wrong, and the
correct extent depends on a convention (modifiers, coordination, titles, abbreviations).
- `{[Hodgkin} lymphoma]` — prediction stops early.
- `[acute {myocardial infarction]}` — is "acute" part of the disease name? Dataset says yes.
- `{[ischemic} and {haemorrhagic} stroke]` — coordination: dataset uses one span.
- `{[Douglas S] . Lambell}` — FIN gold itself looks truncated; label `boundary` and write "gold suspect" in `note`.

**`other`** — none of the above: gold annotation looks wrong, tokenization artifact,
truncated sentence, nonsense prediction, or you cannot decide.
- fp `{Headings}` — section header word, prediction is noise.

## Decision rules

1. Read the sentence. Ask: is the predicted/missed text a real name *in plain English*?
2. `boundary` rows: use `boundary` unless the overlap is accidental (then pick by the other rules).
3. `fn`: if the term is a specialized word the model probably never saw → `vocab`;
   if it's a common word the dataset chooses to tag (Borrower, Lender, Bank) → `rule`.
4. `fp`: if the predicted span is a real name the dataset just doesn't annotate → `rule`;
   if it's not a name at all (`castrated`, `cerebellar`) → `vocab` (model misread the
   word as a domain term) — or `other` if it is clearly noise.
5. Gold looks wrong → `other` + "gold suspect". Don't argue with gold elsewhere.
6. Unsure between two labels → pick one, write both in `note` (e.g. "vocab? rule?").

## Process

- Two people label the same 20 rows first, compare, and agree on edge cases before splitting the rest.
- Report counts per label per file, plus agreement on the shared 20 rows (% match).
- To estimate overall proportions, reweight by the true error-type counts in `summary.json`
  (the samples are stratified, not proportional).

## Decisions from the 50-row blind check (2026-11-19)

These override anything above that conflicts.

1. **Ordinary words the dataset tags → `rule`.** A missed `Borrower`, `Lender`, `Bank`, `bank`
   in FIN is `rule`, not `vocab`: no dictionary says they are entities, only FIN's guidelines do.
2. **Model tags something outside the dataset's scope → `rule`.** `Servicer`, `Spain`, `LV`,
   `Delaware`, the extra `PIM`: a plausible entity under news conventions that the target
   dataset doesn't cover. Use `other` only for noise (single letters, all-caps section
   headers, `Headings`) or when the gold label looks wrong.
3. **Dataset splits what the model merged → `rule`.** Gold `[Union Bank] of [California]`,
   model `{Union Bank of California}`: where a span ends is a dataset convention. Keep
   `boundary` for plain edge mistakes (dropping `acute`, adding `Prenatal`, splitting one
   gold span into two pieces).
4. **BC5CDR missed entities are `vocab`** (every gold entity is a chemical or disease term),
   unless the gold label looks wrong (`other`).
