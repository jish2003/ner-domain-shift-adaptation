"""Few-shot driver (Person 5, Usman).

Builds nested subsets of a target train set and calls Nic's src.training.train
once per (budget, seed), starting from the source-only model.

    python src/fewshot_usman.py --domain bc5cdr
    python src/fewshot_usman.py --domain bc5cdr --budgets 10 --seeds 42   # smoke test
    python src/fewshot_usman.py --domain bc5cdr --dry-run                 # subsets only, no training
"""
import argparse
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--domain", required=True, choices=["bc5cdr", "fin"])
    p.add_argument("--budgets", type=int, nargs="+", default=[10, 25, 50, 100, 200])
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--init", default="results/moyn/news_sourceonly_full_42/model")
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--out-root", default="results/usman")
    p.add_argument("--keep-model", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    data = Path("data/processed") / args.domain
    root = Path(args.out_root)
    (root / "subsets").mkdir(parents=True, exist_ok=True)
    train = load(data / "train.jsonl")

    for seed in args.seeds:
        rows = list(train)
        random.Random(seed).shuffle(rows)  # shuffle ONCE per seed -> nested subsets
        for budget in sorted(args.budgets):
            if budget > len(rows):
                print(f"skip budget {budget}: only {len(rows)} train sentences")
                continue
            run = f"{args.domain}_fewshot_{budget}_{seed}"
            out = root / run
            if (out / "metrics.json").exists():
                print(f"skip {run} (already done)")
                continue
            subset = root / "subsets" / f"{args.domain}_train_{budget}_{seed}.jsonl"
            with open(subset, "w") as f:
                for r in rows[:budget]:
                    f.write(json.dumps(r) + "\n")

            if args.dry_run:
                print(run, [r["id"] for r in rows[:budget]][:3], "...")
                continue

            cmd = [
                sys.executable, "-m", "src.training.train",
                "--train", str(subset),
                "--val", str(data / "validation.jsonl"),
                "--test", str(data / "test.jsonl"),
                "--out", str(out),
                "--init", args.init,
                "--max-steps", str(args.max_steps),
                "--lr", str(args.lr),
                "--batch-size", str(args.batch_size),
                "--seed", str(seed),
            ]
            print(f"\n=== {run} ===", flush=True)
            subprocess.run(cmd, check=True)
            if not args.keep_model:
                shutil.rmtree(out / "model", ignore_errors=True)


if __name__ == "__main__":
    main()
