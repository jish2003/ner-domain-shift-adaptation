"""Train/eval driver for selected subsets (Task 2). Author: Jishan.

Same arguments as src/fewshot_usman.py (lr 5e-5, batch 16, 200 steps, init from source model);
only the --train subset file differs. Run from the group24 root.
--strategy is the subset folder name under results/jishan/subsets (e.g. entity_rich, diverse_len10).

    python src/run_selection_jishan.py --domain bc5cdr --strategy entity_rich --budgets 10 --seeds 42
"""
import argparse
import csv
import shutil
import subprocess
import sys
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--domain", required=True, choices=["bc5cdr", "fin"])
    p.add_argument("--strategy", required=True)
    p.add_argument("--budgets", type=int, nargs="+", default=[10, 25, 50, 100, 200])
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--init", default="results/moyn/news_sourceonly_full_42/model")
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--out-root", default="results/jishan")
    p.add_argument("--keep-model", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    data = Path("data/processed") / a.domain
    root = Path(a.out_root)
    timing = root / "timing.csv"
    for seed in a.seeds:
        for budget in sorted(a.budgets):
            run = f"{a.domain}_{a.strategy}_{budget}_{seed}"
            out = root / "runs" / a.strategy / run
            subset = root / "subsets" / a.strategy / f"{a.domain}_train_{budget}_{seed}.jsonl"
            if (out / "metrics.json").exists():
                print(f"skip {run} (already done)")
                continue
            if not subset.exists():
                sys.exit(f"missing subset {subset}; run src/selection_jishan.py first")
            cmd = [sys.executable, "-m", "src.training.train",
                   "--train", str(subset), "--val", str(data / "validation.jsonl"),
                   "--test", str(data / "test.jsonl"), "--out", str(out),
                   "--init", a.init, "--max-steps", str(a.max_steps), "--lr", str(a.lr),
                   "--batch-size", str(a.batch_size), "--seed", str(seed)]
            print(f"\n=== {run} ===", flush=True)
            if a.dry_run:
                print(" ".join(cmd))
                continue
            t0 = time.time()
            subprocess.run(cmd, check=True)
            secs = round(time.time() - t0, 1)
            new = not timing.exists()
            with open(timing, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["run", "seconds"])
                w.writerow([run, secs])
            print(f"{run} took {secs}s", flush=True)
            if not a.keep_model:
                shutil.rmtree(out / "model", ignore_errors=True)


if __name__ == "__main__":
    main()
