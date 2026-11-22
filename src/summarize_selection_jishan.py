"""Collect Task 2 results: F1 / precision / recall / gap recovery per strategy vs random. Author: Jishan.

    python src/summarize_selection_jishan.py
Reads results/jishan/runs/<strategy>/<domain>_<strategy>_<budget>_<seed>/metrics.json (every strategy folder
found, including *_len10 variants) and the random baseline results/usman/<domain>_fewshot_<budget>_<seed>/metrics.json.
Writes results/jishan/selection_summary.csv.
"""
import argparse
import csv
import json
import statistics as st
from pathlib import Path

# source-only and full-target exact-span F1 (%) from the midterm report, seed 42
REF = {"bc5cdr": (18.15, 88.23), "fin": (19.22, 80.37)}
BASE = ["random", "entity_rich", "diverse", "uncertainty"]


def read(path, domain):
    if not Path(path).exists():
        return None
    t = json.load(open(path))["test"][f"{domain}_test"]
    return {k: 100 * t[k] for k in ("f1", "precision", "recall")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results/jishan")
    p.add_argument("--random-root", default="results/usman")
    p.add_argument("--budgets", type=int, nargs="+", default=[10, 25, 50, 100, 200])
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    a = p.parse_args()
    runs = Path(a.root) / "runs"
    extra = sorted(d.name for d in runs.iterdir() if d.is_dir() and d.name not in BASE) if runs.exists() else []
    strats = BASE + extra
    rows = []
    for domain, (src, full) in REF.items():
        for strat in strats:
            for b in a.budgets:
                vals = []
                for s in a.seeds:
                    path = (Path(a.random_root) / f"{domain}_fewshot_{b}_{s}" / "metrics.json" if strat == "random"
                            else runs / strat / f"{domain}_{strat}_{b}_{s}" / "metrics.json")
                    r = read(path, domain)
                    if r:
                        vals.append(r)
                if not vals:
                    continue
                f1 = [v["f1"] for v in vals]
                mean = st.mean(f1)
                rows.append({"domain": domain, "strategy": strat, "budget": b, "n_seeds": len(vals),
                             "f1_mean": round(mean, 2),
                             "f1_std": round(st.stdev(f1), 2) if len(f1) > 1 else "",
                             "precision_mean": round(st.mean(v["precision"] for v in vals), 2),
                             "recall_mean": round(st.mean(v["recall"] for v in vals), 2),
                             "gap_recovery_pct": round(100 * (mean - src) / (full - src), 1)})
    out = Path(a.root) / "selection_summary.csv"
    cols = ["domain", "strategy", "budget", "n_seeds", "f1_mean", "f1_std", "precision_mean",
            "recall_mean", "gap_recovery_pct"]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(" | ".join(str(r[c]) for c in cols))
    print("wrote", out)


if __name__ == "__main__":
    main()
