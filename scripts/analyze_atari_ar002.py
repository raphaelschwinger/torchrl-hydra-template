"""Analyze the James Bond paired non-inferiority experiment in docs/atari_ar002_parity.md."""

import argparse
import csv
import math
import sys
from statistics import mean, stdev

from scipy.stats import t


ALGORITHMS = ("bbf", "dreamer")
VARIANTS = ("combined_fp32", "combined_bf16")
SEEDS = range(1, 16)
ALPHA = 0.05
MARGIN = 0.10


def analyze(baseline, variant):
    differences = [fast - base for base, fast in zip(baseline, variant, strict=True)]
    contrasts = [
        difference + MARGIN * base
        for difference, base in zip(differences, baseline, strict=True)
    ]
    n = len(differences)
    df = n - 1
    estimate = mean(differences)
    half_width = t.ppf(1 - ALPHA / 2, df) * stdev(differences) / math.sqrt(n)
    contrast_mean = mean(contrasts)
    contrast_se = stdev(contrasts) / math.sqrt(n)
    lower = contrast_mean - t.ppf(1 - ALPHA, df) * contrast_se
    p_value = t.sf(contrast_mean / contrast_se, df) if contrast_se else float(lower <= 0)
    return {
        "baseline_mean": mean(baseline),
        "fast_mean": mean(variant),
        "difference": estimate,
        "difference_ci_low": estimate - half_width,
        "difference_ci_high": estimate + half_width,
        "negative_margin": -MARGIN * mean(baseline),
        "margin_contrast_lower_bound": lower,
        "p": float(p_value),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=argparse.FileType())
    args = parser.parse_args()
    expected = {
        (f"{algorithm}_{condition}", seed)
        for algorithm in ALGORITHMS
        for condition in ("baseline", *VARIANTS)
        for seed in SEEDS
    }
    scores = {}
    for row in csv.DictReader(args.scores):
        key = row["condition"], int(row["seed"])
        score = float(row["score"])
        if key not in expected or key in scores or not math.isfinite(score):
            parser.error(f"unexpected, duplicate or invalid score for {key}")
        scores[key] = score
    if missing := expected - scores.keys():
        parser.error(f"missing scores for {sorted(missing)}")

    results = []
    for algorithm in ALGORITHMS:
        baseline = [scores[f"{algorithm}_baseline", seed] for seed in SEEDS]
        if mean(baseline) <= 0:
            parser.error(f"{algorithm} baseline mean must be positive for a relative margin")
        for variant in VARIANTS:
            condition = f"{algorithm}_{variant}"
            fast = [scores[condition, seed] for seed in SEEDS]
            results.append({"condition": condition, **analyze(baseline, fast)})

    adjusted = 0.0
    for rank, result in enumerate(sorted(results, key=lambda row: row["p"])):
        adjusted = max(adjusted, min(1.0, (len(results) - rank) * result["p"]))
        result["holm_p"] = adjusted
        result["parity"] = adjusted < ALPHA

    writer = csv.DictWriter(sys.stdout, fieldnames=list(results[0]))
    writer.writeheader()
    writer.writerows(results)


if __name__ == "__main__":
    main()
