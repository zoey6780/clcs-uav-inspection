"""Paired analysis with the geographic layout as the independent unit."""
import argparse
import csv
import math
from pathlib import Path
import warnings

import numpy as np
from scipy import stats


CORE = ("closure_min", "flight_min")


def paired_layouts(rows, selectors, metric, key_fields):
    indexes = []
    for selector in selectors:
        index = {}
        for row in rows:
            if not selector(row):
                continue
            key = tuple(row[name] for name in key_fields)
            if key in index:
                raise ValueError(f"Duplicate paired sample {key}")
            index[key] = row
        indexes.append(index)
    left, right = indexes
    if left.keys() != right.keys():
        raise ValueError("Unmatched map, scenario or random seed across paired treatments")
    layouts = {}
    for key in sorted(left):
        a, b = left[key].get(metric), right[key].get(metric)
        if a not in ("", None) and b not in ("", None):
            layouts.setdefault(left[key]["layout"], []).append((float(a), float(b)))
    return {layout: np.mean(values, axis=0).tolist() for layout, values in layouts.items()}


def paired_summary(layouts, *, seed=20261214, bootstrap_reps=10000):
    n = len(layouts)
    if not n:
        return dict(n_maps=0)
    values = np.asarray(list(layouts.values()), dtype=float)
    left, right = values.T
    diff = left - right
    center = float(diff.mean())
    ref = float(right.mean())
    result = dict(n_maps=n, mean_left=float(left.mean()), mean_right=ref, mean_diff=center,
                  relative_improvement_pct=-100 * center / ref if ref else None)
    if n < 2:
        return result
    sd = float(diff.std(ddof=1))
    half = float(stats.t.ppf(.975, n - 1)) * sd / math.sqrt(n)
    rng = np.random.default_rng(seed)
    boot = np.mean(diff[rng.integers(0, n, (bootstrap_reps, n))], axis=1)
    lo, hi = np.quantile(boot, [.025, .975])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ttest = (1.0 if center == 0 else None) if sd == 0 else float(stats.ttest_1samp(diff, 0).pvalue)
        wilcoxon = 1.0 if np.all(diff == 0) else float(stats.wilcoxon(diff, zero_method="wilcox").pvalue)
    return dict(result, sd_left=float(left.std(ddof=1)), sd_right=float(right.std(ddof=1)),
                sd_paired_diff=sd, ci_low=center - half, ci_high=center + half,
                bootstrap_ci_low=float(lo), bootstrap_ci_high=float(hi),
                paired_t_p=ttest, wilcoxon_p=wilcoxon,
                cohen_dz=center / sd if sd else None)


def holm(rows, original, output):
    eligible = sorted((row for row in rows if row.get(original) is not None), key=lambda row: row[original])
    previous = 0.0
    for i, row in enumerate(eligible):
        adjusted = min(1.0, (len(eligible) - i) * row[original])
        previous = max(previous, adjusted)
        row[output] = previous


def forecast_tests(rows):
    results, differences = [], []
    scenarios = ["pooled", *sorted({row["scenario"] for row in rows})]
    configs = sorted({(float(row["forecast_weight"]), int(row["forecast_horizon"])) for row in rows})
    for scenario in scenarios:
        block = rows if scenario == "pooled" else [row for row in rows if row["scenario"] == scenario]
        for weight, horizon in configs:
            if (weight, horizon) == (1, 60):
                continue
            for metric in CORE:
                def variant(row):
                    return float(row["forecast_weight"]) == weight and int(row["forecast_horizon"]) == horizon

                def original(row):
                    return float(row["forecast_weight"]) == 1 and int(row["forecast_horizon"]) == 60

                paired = paired_layouts(block, (original, variant), metric, ("layout", "scenario", "seed"))
                ident = dict(scenario=scenario, metric=metric, original_weight=1, original_horizon=60,
                             comparator_weight=weight, comparator_horizon=horizon,
                             family="primary" if scenario == "pooled" and (weight, horizon) == (0, 60)
                             else "exploratory")
                results.append(dict(**ident, **paired_summary(paired)))
                differences.extend(dict(**ident, layout=layout, original=pair[0], comparator=pair[1],
                                       difference=pair[0] - pair[1]) for layout, pair in paired.items())
    for family in ("primary", "exploratory"):
        subset = [row for row in results if row["family"] == family]
        holm(subset, "paired_t_p", "paired_t_p_holm")
        holm(subset, "wilcoxon_p", "wilcoxon_p_holm")
    return results, differences


def calibration_tests(rows):
    errors = {}
    for row in rows:
        key = row["scenario"], row["layout"]
        observed = float(row["completed_in_window"])
        pair = [(float(row[field]) - observed) ** 2
                for field in ("probability", "historical_probability")]
        errors.setdefault(key, []).append(pair)
    outputs = []
    for scenario in ["pooled", *sorted({key[0] for key in errors})]:
        values = {}
        for (group, layout), pairs in errors.items():
            if scenario == "pooled" or scenario == group:
                values.setdefault(layout, []).extend(pairs)
        layouts = {layout: np.mean(pairs, axis=0).tolist() for layout, pairs in values.items()}
        outputs.append(dict(scenario=scenario, metric="brier_score",
                            comparison="CLCS minus historical average", **paired_summary(layouts)))
    for p in ("paired_t_p", "wilcoxon_p"):
        holm(outputs, p, p + "_holm")
    return outputs


def write(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forecast_results", type=Path)
    args = parser.parse_args()
    with (args.forecast_results / "runs.csv").open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    results, differences = forecast_tests(rows)
    write(args.forecast_results / "paired_statistics.csv", results)
    write(args.forecast_results / "paired_layout_differences.csv", differences)
    with (args.forecast_results / "predictions.csv").open(encoding="utf-8-sig", newline="") as source:
        scores = calibration_tests(csv.DictReader(source))
    write(args.forecast_results / "calibration_paired_statistics.csv", scores)


if __name__ == "__main__":
    main()
