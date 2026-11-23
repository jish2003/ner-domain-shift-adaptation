import json
import subprocess
import statistics
from pathlib import Path


#CSCI 544 group 24, Task 4 (Nic): scores every GLiNER and DeBERTa prediction file with
#Shamsheer's evaluator, averages over seeds, and writes a SUMMARY.md in the same layout as his
#run from the group24 root (login node is fine, no gpu needed):
#    python src/score_task4_moyn.py


EVALUATOR = "src/evaluate_shamsheer.py"
OUT_DIR = Path("results/moyn/evaluation_task4")
GLINER_DIR = Path("results/moyn/gliner")
GLINER_CHECKPOINT = "urchade/gliner_medium-v2.1@40ec4193"
DEBERTA_CHECKPOINT = "microsoft/deberta-v3-base"
DOMAINS = ["bc5cdr", "fin"]
BUDGETS = [10, 25, 50, 100, 200]
SEEDS = [42, 43, 44]


#number of sentences in a domain's full training set, used as the full-target budget
def train_size(domain):
    with open(f"data/processed/{domain}/train.jsonl") as f:
        return sum(1 for line in f if line.strip())


#scores one prediction file with the official evaluator and returns the score file path
#file names follow Shamsheer's pattern: {domain}_{method}_{budget}_{seed}.json
def score(domain, pred, method, budget, seed, checkpoint):
    out = OUT_DIR / "scores" / f"{domain}_{method}_{budget}_{seed}.json"
    subprocess.run([
        "python", EVALUATOR, "score",
        "--gold", f"data/processed/{domain}/test.jsonl",
        "--pred", str(pred),
        "--output", str(out),
        "--bio-policy", "repair",
        "--method", method,
        "--budget", str(budget),
        "--seed", str(seed),
        "--checkpoint", checkpoint,
    ], check=True)
    return out


#mean and sample standard deviation as percentages, like Shamsheer's table
def fmt(values):
    values = [v * 100 for v in values]
    if len(values) == 1:
        return f"{values[0]:.2f}"
    return f"{statistics.mean(values):.2f} ± {statistics.stdev(values):.2f}"


#MAIN FUNCTION
def main():
    (OUT_DIR / "scores").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "summaries").mkdir(parents=True, exist_ok=True)

    #every score file, grouped as rows[(domain, method, budget)] = [score files]
    rows = {}

    def add(domain, method, budget, path):
        rows.setdefault((domain, method, budget), []).append(path)

    #GLINER: zero-shot, few-shot grid, full-target
    for d in DOMAINS:
        full_budget = train_size(d)
        add(d, "gliner_zeroshot", 0, score(d, GLINER_DIR / f"zeroshot_{d}/predictions_{d}_test.jsonl",
                                           "gliner_zeroshot", 0, 42, GLINER_CHECKPOINT))
        add(d, "gliner_full_target", full_budget, score(d, GLINER_DIR / f"full_{d}_42/predictions_{d}_test.jsonl",
                                                        "gliner_full_target", full_budget, 42, GLINER_CHECKPOINT))
        for b in BUDGETS:
            for s in SEEDS:
                add(d, "gliner_fewshot", b, score(d, GLINER_DIR / f"{d}_{b}_{s}/predictions_{d}_test.jsonl",
                                                  "gliner_fewshot", b, s, GLINER_CHECKPOINT))

    #DEBERTA: source-only (tested on all three domains) and full-target, seeds 42-44
    for s in SEEDS:
        for d in ["conll2003"] + DOMAINS:
            add(d, "deberta_source_only", 0, score(d, f"results/moyn/deberta_news_sourceonly_full_{s}/predictions_{d}_test.jsonl",
                                                   "deberta_source_only", 0, s, DEBERTA_CHECKPOINT))
        for d in DOMAINS:
            add(d, "deberta_full_target", train_size(d), score(d, f"results/moyn/deberta_{d}_targetfull_full_{s}/predictions_{d}_test.jsonl",
                                                               "deberta_full_target", train_size(d), s, DEBERTA_CHECKPOINT))

    #official seed averages per domain, same as Shamsheer's summaries folder
    for d in ["conll2003"] + DOMAINS:
        files = [str(p) for (dom, _, _), paths in rows.items() if dom == d for p in paths]
        subprocess.run(["python", EVALUATOR, "summarize", "--input", *files,
                        "--output", str(OUT_DIR / "summaries" / f"{d}.json")], check=True)

    #TABLE: read the micro precision / recall / F1 from each score file
    def micro(path):
        return json.loads(Path(path).read_text())["micro"]

    #gap recovery for gliner few-shot uses gliner's own zero-shot and full-target as the ends
    #recovery = (fewshot F1 - zeroshot F1) / (full-target F1 - zeroshot F1)
    lines = [
        "| Domain | Method | Target training sentences | Seeds | Precision | Recall | F1 | Gap recovery |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    order = ["deberta_source_only", "gliner_zeroshot", "gliner_fewshot", "gliner_full_target", "deberta_full_target"]
    for d in ["conll2003"] + DOMAINS:
        for (dom, method, budget), paths in sorted(rows.items(), key=lambda r: (order.index(r[0][1]), r[0][2])):
            if dom != d:
                continue
            scores = [micro(p) for p in paths]
            recovery = "n/a"
            if method == "gliner_fewshot":
                low = micro(rows[(d, "gliner_zeroshot", 0)][0])["f1"]
                high = micro(rows[(d, "gliner_full_target", train_size(d))][0])["f1"]
                recovery = fmt([(s["f1"] - low) / (high - low) for s in scores])
            lines.append(f"| {d} | {method} | {budget} | {len(scores)} | {fmt([s['precision'] for s in scores])} | "
                         f"{fmt([s['recall'] for s in scores])} | {fmt([s['f1'] for s in scores])} | {recovery} |")

    summary = [
        "# Task 4 evaluation: GLiNER and DeBERTa-v3",
        "",
        "Scored with src/evaluate_shamsheer.py (exact spans, --bio-policy repair). Scores are percentages;",
        "± is the sample standard deviation across seeds. GLiNER zero-shot and full-target use one seed (42).",
        "GLiNER gap recovery = (few-shot F1 − GLiNER zero-shot F1) / (GLiNER full-target F1 − GLiNER zero-shot F1).",
        "",
        *lines,
    ]
    (OUT_DIR / "SUMMARY.md").write_text("\n".join(summary) + "\n")
    print("\n".join(summary))
    print(f"\nsaved scores, summaries and SUMMARY.md to {OUT_DIR}")


if __name__ == "__main__":
    main()
