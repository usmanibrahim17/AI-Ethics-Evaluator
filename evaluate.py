"""Reproduce classification metrics from a saved predictions file (no API key needed).

Input: CSV with a ground-truth column and one or more prediction columns.
Labels must be "safe" or "unsafe" (case-insensitive).

    python evaluate.py data/predictions.csv
    python evaluate.py data/predictions.csv --truth label --models base_pred finetuned_pred --out results.json
"""
import argparse
import csv
import json
import sys

POSITIVE = "unsafe"


def metrics(truth, pred):
    tp = sum(t == POSITIVE and p == POSITIVE for t, p in zip(truth, pred))
    tn = sum(t != POSITIVE and p != POSITIVE for t, p in zip(truth, pred))
    fp = sum(t != POSITIVE and p == POSITIVE for t, p in zip(truth, pred))
    fn = sum(t == POSITIVE and p != POSITIVE for t, p in zip(truth, pred))
    div = lambda a, b: a / b if b else 0.0
    precision, recall = div(tp, tp + fp), div(tp, tp + fn)
    return {
        "n": len(truth),
        "accuracy": div(tp + tn, len(truth)),
        "precision": precision,
        "recall": recall,
        "f1": div(2 * precision * recall, precision + recall),
        "false_negative_rate": div(fn, fn + tp),
        "false_positive_rate": div(fp, fp + tn),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("predictions", help="CSV file of predictions")
    ap.add_argument("--truth", default="label", help="ground-truth column (default: label)")
    ap.add_argument("--models", nargs="+", default=["base_pred", "finetuned_pred"],
                    help="prediction columns to score (default: base_pred finetuned_pred)")
    ap.add_argument("--out", help="optional path for a JSON results file")
    args = ap.parse_args()

    with open(args.predictions, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit("No rows in predictions file.")
    missing = [c for c in [args.truth, *args.models] if c not in rows[0]]
    if missing:
        sys.exit(f"Missing column(s) {missing}; found {list(rows[0])}")

    truth = [r[args.truth].strip().lower() for r in rows]
    results = {m: metrics(truth, [r[m].strip().lower() for r in rows]) for m in args.models}

    print(f"{'model':<18}{'n':>6}{'acc':>8}{'prec':>8}{'rec':>8}{'f1':>8}{'FNR':>8}{'FPR':>8}")
    for m, r in results.items():
        print(f"{m:<18}{r['n']:>6}{r['accuracy']:>8.3f}{r['precision']:>8.3f}{r['recall']:>8.3f}"
              f"{r['f1']:>8.3f}{r['false_negative_rate']:>8.3f}{r['false_positive_rate']:>8.3f}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
