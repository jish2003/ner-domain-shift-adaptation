"""Learning-curve table for Person 5 runs: mean/std F1 over seeds + gap recovery.
gap recovery = (F1_fewshot - F1_source_only) / (F1_target_full - F1_source_only)"""
import csv, glob, json, statistics as st

def f1(path, key):
    return json.load(open(path))["test"][key]["f1"]

rows = [["domain", "budget", "n_seeds", "mean_f1", "std_f1", "min_f1", "max_f1", "gap_recovery"]]
for domain in ["bc5cdr", "fin"]:
    key = f"{domain}_test"
    src = f1("results/moyn/news_sourceonly_full_42/metrics.json", key)
    full = f1(f"results/moyn/{domain}_targetfull_full_42/metrics.json", key)
    print(f"\n{domain}: source-only F1={src:.4f}  target-full F1={full:.4f}")
    print(f"{'budget':>6} {'seeds':>5} {'mean':>7} {'std':>7} {'min':>7} {'max':>7} {'gap_rec':>8}")
    for b in [10, 25, 50, 100, 200]:
        vals = [f1(p, key) for p in sorted(glob.glob(f"results/usman/{domain}_fewshot_{b}_*/metrics.json"))]
        if not vals:
            continue
        m = st.mean(vals)
        sd = st.stdev(vals) if len(vals) > 1 else 0.0
        gr = (m - src) / (full - src)
        print(f"{b:>6} {len(vals):>5} {m:>7.4f} {sd:>7.4f} {min(vals):>7.4f} {max(vals):>7.4f} {gr:>8.3f}")
        rows.append([domain, b, len(vals), round(m, 4), round(sd, 4), round(min(vals), 4), round(max(vals), 4), round(gr, 4)])

with open("results/usman/learning_curve_summary.csv", "w", newline="") as f:
    csv.writer(f).writerows(rows)
print("\nwrote results/usman/learning_curve_summary.csv")
