#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dispam.aggregation import read_case_metrics

DEFAULT_METRICS = ("dice", "iou", "hd95", "assd")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Paired Wilcoxon tests for one dataset, target, and baseline comparison.')
    parser.add_argument("--baseline", type=Path, required=True, help="Baseline case means CSV.")
    parser.add_argument("--method", type=Path, required=True, help="Method case means CSV.")
    parser.add_argument("--case-column", default="case_id")
    parser.add_argument(
        "--metric-column", action="append", dest="metrics",
        help="Repeat for every metric in the same family. Defaults to dice, iou, hd95, assd.",
    )
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    args.metrics = args.metrics or DEFAULT_METRICS
    if len(set(args.metrics)) != len(args.metrics):
        parser.error("Each metric must appear only once.")
    if not 0 < args.alpha < 1:
        parser.error("--alpha must be between 0 and 1.")
    return args


def holm_adjust(p_values: list[float]) -> list[float]:
    size = len(p_values)
    adjusted = [0.0] * size
    running_max = 0.0
    for rank, index in enumerate(sorted(range(size), key=p_values.__getitem__)):
        running_max = max(running_max, (size - rank) * p_values[index])
        adjusted[index] = min(1.0, running_max)
    return adjusted


def main() -> None:
    args = parse_args()
    baseline = read_case_metrics(args.baseline, args.case_column, args.metrics)
    method = read_case_metrics(args.method, args.case_column, args.metrics)
    if baseline.keys() != method.keys():
        raise ValueError("Baseline and method must contain the same case IDs.")
    case_ids = sorted(baseline)

    results = {}
    for metric in args.metrics:
        differences = [method[c][metric] - baseline[c][metric] for c in case_ids]
        if any(differences):
            test = wilcoxon(differences, alternative="two-sided", zero_method="wilcox")
            statistic, p_value = float(test.statistic), float(test.pvalue)
        else:
            statistic, p_value = 0.0, 1.0
        results[metric] = {"statistic": statistic, "p_value": p_value}

    adjusted = holm_adjust([row["p_value"] for row in results.values()])
    for row, value in zip(results.values(), adjusted):
        row["adjusted_p_value"] = value
        row["significant"] = value <= args.alpha

    payload = {
        "test": "two-sided Wilcoxon signed-rank",
        "correction": "Holm" if len(results) > 1 else "none",
        "family_size": len(results),
        "alpha": args.alpha,
        "matched_case_count": len(case_ids),
        "case_ids": case_ids,
        "results": results,
    }
    output = json.dumps(payload, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")
        print(f"Wrote {args.output}")
    else:
        print(output)


if __name__ == "__main__":
    main()
