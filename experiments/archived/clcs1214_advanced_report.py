"""Summarize CLCS advanced benchmarks and create English paper figures."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from clcs1214_statistics import holm, paired_summary


ARMS = {
    "A": "Original baseline",
    "B": "Integer programming + CFA",
    "C": "High-risk-first + CFA",
    "D": "Nearest neighbor + CFA",
    "E": "ALNS + CFA",
    "F": "CLCS planning + cross-station greedy",
    "G": "CLCS planning + RHO-30",
    "H": "CLCS planning + RHO-60",
    "I": "CLCS planning + RHO-90",
    "J": "ALNS + RHO",
    "K": "CLCS without forecasting",
    "L": "Full CLCS",
    "RHO": "CLCS planning + selected RHO window",
}
ENDPOINTS = {
    "closure_min": "Mean closed-loop completion time (min)",
    "flight_min": "Fleet total sortie operating time (min)",
}
TIME_FIELDS = {
    "planning_seconds": ("pre_shift_planning_seconds", "pre_shift_planning_time"),
    "simulation_seconds": ("instrumented_simulation_seconds", "online_seconds"),
    "mean_decision_seconds": ("mean_online_decision_seconds",),
    "median_decision_seconds": ("median_online_decision_seconds",),
    "p95_decision_seconds": ("p95_online_decision_seconds",),
    "max_decision_seconds": ("max_online_decision_seconds",),
    "peak_rss_mib": ("peak_memory_mib",),
    "pre_shift_peak_rss_mib": ("pre_shift_peak_memory_mib",),
    "candidate_count": ("candidate_actions", "number_of_candidate_actions"),
    "objective_evaluations": ("number_of_objective_evaluations",),
    "candidate_combinations": ("unique_combinations", "planning_candidates", "plan_combinations"),
    "total_seconds": ("total_computational_seconds", "total_computational_time"),
}
SUCCESS = {"complete", "completed", "ok", "success", "succeeded", "pass", "passed"}
COLORS = plt.get_cmap("tab20").colors

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "figure.dpi": 130,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelcolor": "#24364b", "text.color": "#24364b",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def number(value):
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def first_value(row, *keys):
    return next((value for key in keys if (value := number(row.get(key))) is not None), None)


def average(values):
    return statistics.fmean(values) if values else None


def canonical(rows):
    result, seen = [], set()
    for raw in rows:
        arm = (raw.get("arm") or raw.get("algorithm") or "").strip()
        if not arm:
            raise ValueError("Each raw result needs an algorithm arm")
        short = re.match(r"^([A-L])(?:$|\s*[:_-]|\s+)", arm)
        arm = short.group(1) if short else arm
        size = first_value(raw, "size", "stations", "station_count") or 5
        status = (raw.get("status") or "status_not_recorded").strip().lower()
        valid = status in SUCCESS or (
            status == "status_not_recorded" and all(number(raw.get(metric)) is not None for metric in ENDPOINTS)
        )
        if not raw.get("layout") and not raw.get("map_seed"):
            raise ValueError("Each raw result requires a map identifier")
        row = dict(size=int(size), arm=arm, scenario=raw.get("scenario") or "not_recorded",
                   layout=raw.get("layout") or raw.get("map_seed"),
                   seed=raw.get("seed") or raw.get("replicate") or "not_recorded",
                   partition=raw.get("partition") or "not_recorded", status=status, valid=valid)
        for metric in ENDPOINTS:
            row[metric] = number(raw.get(metric))
        for field, aliases in TIME_FIELDS.items():
            row[field] = first_value(raw, field, *aliases)
        memory = [row[field] for field in ("peak_rss_mib", "pre_shift_peak_rss_mib") if row[field] is not None]
        row["overall_peak_rss_mib"] = max(memory) if memory else None
        key = tuple(row[field] for field in ("partition", "size", "layout", "scenario", "seed", "arm"))
        if key in seen:
            raise ValueError(f"Duplicate algorithm and sample key {key}")
        seen.add(key)
        result.append(row)
    return result


def summarize(rows):
    groups = defaultdict(list)
    status_counts = defaultdict(Counter)
    for row in rows:
        for scenario in dict.fromkeys((row["scenario"], "pooled")):
            group = row["partition"], row["size"], scenario, row["arm"]
            groups[group].append(row)
            status_counts[group][row["status"]] += 1
    summaries, statuses = [], []
    for (partition, size, scenario, arm), records in sorted(groups.items()):
        key = dict(partition=partition, size=size, scenario=scenario, arm=arm, algorithm=ARMS.get(arm, arm))
        completed = sum(row["valid"] for row in records)
        timeout = sum("timeout" in row["status"] or "horizon_exceeded" in row["status"] for row in records)
        summary = dict(key, scheduled=len(records), completed=completed, unsuccessful=len(records) - completed,
                       timeout=timeout, success_rate=completed / len(records), timeout_rate=timeout / len(records))
        for metric in (*ENDPOINTS, *TIME_FIELDS, "overall_peak_rss_mib"):
            measurements = [row[metric] for row in records
                            if row[metric] is not None and (row["valid"] or metric not in ENDPOINTS)]
            summary[metric + "_n"] = len(measurements)
            summary[metric + "_mean"] = average(measurements)
            summary[metric + "_median"] = statistics.median(measurements) if measurements else None
            summary[metric + "_sd"] = statistics.stdev(measurements) if len(measurements) > 1 else None
        summaries.append(summary)
        statuses.extend(dict(key, status=status, count=count) for status, count in sorted(
            status_counts[partition, size, scenario, arm].items()))
    return summaries, statuses


def map_pairs(left, right, metric):
    keys = sorted(left.keys() | right.keys())
    by_layout_scenario = defaultdict(list)
    failures = Counter()
    for key in keys:
        candidate = left.get(key)
        comparator = right.get(key)
        if candidate is None or comparator is None:
            failures["missing_arm"] += 1
            continue
        if not candidate["valid"] or not comparator["valid"]:
            failures["unsuccessful"] += 1
            continue
        a, b = candidate[metric], comparator[metric]
        if a is None or b is None:
            failures["metric_unavailable"] += 1
            continue
        by_layout_scenario[key[:2]].append((a, b))
    by_layout = defaultdict(list)
    for (layout, _), sample_pairs in by_layout_scenario.items():
        by_layout[layout].append(tuple(map(statistics.fmean, zip(*sample_pairs))))
    layouts = {layout: tuple(map(statistics.fmean, zip(*values)))
               for layout, values in sorted(by_layout.items())}
    return layouts, {
        "expected_pairs": len(keys),
        "usable_pairs": sum(len(group) for group in by_layout_scenario.values()),
        "missing_arm_pairs": failures["missing_arm"],
        "unsuccessful_pairs": failures["unsuccessful"],
        "metric_unavailable_pairs": failures["metric_unavailable"],
    }


def analyze_pairs(rows, stage):
    strata = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        key = row["layout"], row["scenario"], row["seed"]
        for scenario in dict.fromkeys(("pooled", row["scenario"])):
            strata[row["partition"], row["size"], scenario][row["arm"]][key] = row
    tests, differences = [], []
    for (partition, size, scenario), arms in sorted(strata.items()):
        if "L" not in arms:
            continue
        comparators = set(arms) - {"L"}
        if stage == 7 and scenario == "pooled":
            comparators.update(("A", "J"))
        for comparator in sorted(comparators):
            primary = stage == 7 and scenario == "pooled" and comparator in {"A", "J"}
            for metric in ENDPOINTS:
                identity = dict(partition=partition, size=size, scenario=scenario, reference="L", comparator=comparator,
                                metric=metric, family="primary" if primary else "exploratory")
                paired, availability = map_pairs(arms["L"], arms.get(comparator, {}), metric)
                tests.append(dict(identity, **availability, **paired_summary(paired)))
                differences.extend(dict(identity, layout=layout, full_clcs=a, comparator_value=b, difference=a-b)
                                   for layout, (a, b) in paired.items())
    for family in ("primary", "exploratory"):
        records = [row for row in tests if row["family"] == family]
        holm(records, "paired_t_p", "paired_t_p_holm")
        holm(records, "wilcoxon_p", "wilcoxon_p_holm")
    return tests, differences


def write_plot(fig, output, name):
    for extension in ("pdf", "png"):
        target = output / f"{name}.{extension}"
        temporary = output / f".{name}.{extension}"
        fig.savefig(temporary, dpi=600 if extension == "png" else None,
                    facecolor="white", bbox_inches="tight", format=extension)
        temporary.replace(target)
    plt.close(fig)


def panel(axis, axis_name="y"):
    axis.set_axisbelow(True)
    axis.grid(axis=axis_name, alpha=.48, color="#cbd2db", linewidth=.6)


def color(arm):
    return COLORS[list(ARMS).index(arm)] if arm in ARMS else COLORS[10]


def plot_advanced(summaries, output):
    pooled = [row for row in summaries if row["scenario"] == "pooled"]
    if not pooled:
        return
    size = min(row["size"] for row in pooled)
    records = [row for row in pooled if row["size"] == size]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.7), layout="constrained")
    for axis, (metric, label) in zip(axes, ENDPOINTS.items()):
        arm_labels, means, colors = [], [], []
        for row in records:
            arm_labels.append(f"{row['arm']}  ({row[metric + '_n']}/{row['scheduled']})")
            means.append(row[metric + "_mean"] or 0)
            colors.append(color(row["arm"]))
        axis.barh(arm_labels, means, color=colors)
        for y, (record, mean) in enumerate(zip(records, means)):
            if record[metric + "_mean"] is None:
                axis.text(.02, y, "Unavailable", color="#677480", va="center",
                          transform=axis.get_yaxis_transform())
            else:
                axis.text(mean, y, f" {mean:.1f}", va="center", fontsize=7)
        axis.set_xlim(0, max(means + [1]) * 1.17)
        axis.invert_yaxis()
        axis.set_xlabel(label)
        panel(axis, "x")
    fig.suptitle(f"Advanced algorithm comparison across {size} stations\nUsable runs out of scheduled runs in parentheses")
    write_plot(fig, output, "Fig01_Advanced_Algorithm_Performance_Comparison")


def curve_groups(path):
    groups = defaultdict(dict)
    for row in read(path):
        iteration = first_value(row, "iteration", "iter")
        objective = first_value(row, "best_objective", "best_score")
        elapsed = first_value(row, "seconds", "elapsed_seconds", "time_seconds")
        if iteration is None or objective is None:
            continue
        key = tuple(str(row.get(field, "")) for field in ("size", "layout", "scenario", "arm", "seed", "search_seed"))
        prior = groups[key].get(int(iteration))
        if prior is not None and prior != (objective, elapsed):
            raise ValueError(f"Ambiguous ALNS iteration for {key}. Include search_seed or arm in convergence.csv")
        groups[key][int(iteration)] = objective, elapsed
    return [sorted(records.items()) for records in groups.values() if records]


def plot_convergence(path, output):
    curves = curve_groups(path)
    if not curves:
        return
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained")
    normalized = [
        [(iteration, elapsed, 100 * (objective / start - 1)) for iteration, (objective, elapsed) in curve]
        for curve in curves if (start := curve[0][1][0]) > 0
    ]
    for axis, column, label in zip(axes, (0, 1), ("Search iteration", "Elapsed search time (s)")):
        samples = []
        for curve in normalized:
            pairs = [(entry[column], entry[2]) for entry in curve if entry[column] is not None]
            if not pairs:
                continue
            x, y = zip(*pairs)
            axis.step(x, y, where="post", color="#6787ab", alpha=.24, linewidth=.7)
            samples.append((np.asarray(x), np.asarray(y)))
        if samples:
            # Summarize only the common support to avoid reporting a time trend driven by dropped curves.
            lower = max(x.min() for x, y in samples)
            upper = min(x.max() for x, y in samples)
            if lower <= upper:
                grid = np.linspace(lower, upper, 120)
                matrix = np.asarray([y[np.searchsorted(x, grid, side="right") - 1] for x, y in samples])
                axis.step(grid, np.median(matrix, axis=0), where="post", color="#14476a", label="Median")
                axis.legend(loc="best", frameon=False)
        axis.set_xlabel(label)
        axis.set_ylabel("Best objective change from initial plan (%)")
        panel(axis)
    fig.suptitle("ALNS convergence")
    write_plot(fig, output, "Fig02_ALNS_Convergence_Curves")


def timing_panel(axis, records, fields, ylabel):
    arms = [row["arm"] for row in records]
    x = np.arange(len(arms))
    width = .75 / len(fields)
    plot_count = 0
    for i, (field, label, scale) in enumerate(fields):
        values = [row[field + "_mean"] for row in records]
        if not any(value is not None for value in values):
            continue
        positions = x + (i - (len(fields) - 1) / 2) * width
        axis.bar(positions, [value * scale if value is not None else np.nan for value in values],
                 width=width, label=label)
        plot_count += 1
    if not plot_count:
        axis.text(.5, .5, "Unavailable", va="center", ha="center", transform=axis.transAxes)
    elif len(fields) > 1:
        axis.legend(loc="best", frameon=False, fontsize=7)
    axis.set_xticks(x, arms)
    axis.set_ylabel(ylabel)
    panel(axis)


def plot_efficiency(summaries, output):
    pooled = [row for row in summaries if row["scenario"] == "pooled"]
    if not pooled:
        return
    size = min(row["size"] for row in pooled)
    records = [row for row in pooled if row["size"] == size]
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.1), layout="constrained")
    timing_panel(axes[0, 0], records, [
        ("planning_seconds", "Planning", 1), ("simulation_seconds", "Simulation", 1),
        ("total_seconds", "Total", 1),
    ], "Wall time (s)")
    timing_panel(axes[0, 1], records, [
        ("mean_decision_seconds", "Mean", 1000), ("median_decision_seconds", "Median", 1000),
        ("p95_decision_seconds", "95th percentile", 1000), ("max_decision_seconds", "Maximum", 1000),
    ], "Online decision time (ms)")
    timing_panel(axes[1, 0], records, [("overall_peak_rss_mib", "Peak RSS", 1)], "Peak resident memory (MiB)")
    timing_panel(axes[1, 1], records, [
        ("candidate_count", "Candidate actions", 1), ("objective_evaluations", "Objective evaluations", 1),
    ], "Number per run")
    fig.suptitle(f"Computational efficiency across {size} stations")
    write_plot(fig, output, "Fig09_Computational_Efficiency_Comparison")


def plot_scalability(summaries, output):
    pooled = [row for row in summaries if row["scenario"] == "pooled"]
    sizes = sorted({row["size"] for row in pooled})
    if not sizes:
        return
    arms = sorted({row["arm"] for row in pooled})
    groups = {(row["arm"], row["size"]): row for row in pooled}
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.3), layout="constrained")
    specs = [
        ("planning_seconds_mean", "Pre-shift planning time (s)", 1),
        ("mean_decision_seconds_mean", "Mean online decision time (ms)", 1000),
        ("overall_peak_rss_mib_mean", "Peak memory (MiB)", 1),
        ("candidate_combinations_mean", "Candidate plan combinations", 1),
        ("closure_min_mean", "Mean closed-loop completion (min)", 1),
        ("timeout_rate", "Timeouts (% of scheduled runs)", 100),
    ]
    for axis, (field, label, scale) in zip(axes.flat, specs):
        usable = False
        for arm in arms:
            ys = [(groups.get((arm, size)) or {}).get(field) for size in sizes]
            if not any(value is not None for value in ys):
                continue
            axis.plot(sizes, [value * scale if value is not None else np.nan for value in ys],
                      marker="o", markersize=3, linewidth=1.1, color=color(arm), label=arm)
            usable = True
        if not usable:
            axis.text(.5, .5, "Unavailable", va="center", ha="center", transform=axis.transAxes)
        axis.set_xlabel("Number of stations")
        axis.set_ylabel(label)
        axis.set_xticks(sizes)
        panel(axis)
    handles, labels = {}, []
    for axis in axes.flat:
        lines, names = axis.get_legend_handles_labels()
        for name, line in zip(names, lines):
            if name not in handles:
                handles[name] = line
                labels.append(name)
    if labels:
        axes[0, 0].legend([handles[label] for label in labels], labels, loc="best",
                          frameon=False, ncols=min(3, len(labels)), fontsize=7)
    fig.suptitle("Computational scalability")
    write_plot(fig, output, "Fig10_Computational_Scalability_Analysis")


def plot_forest(tests, output):
    rows = [row for row in tests if row["scenario"] == "pooled" and row.get("mean_diff") is not None]
    if not rows:
        return
    labels = list(dict.fromkeys((row["size"], row["comparator"]) for row in rows))
    labels.sort(key=lambda key: (key[0], key[1] not in {"A", "J"}, key[1]))
    fig, axes = plt.subplots(1, 2, figsize=(8.7, max(3.5, .27 * len(labels) + 1.7)),
                             sharey=True, layout="constrained")
    for axis, (metric, label) in zip(axes, ENDPOINTS.items()):
        by_key = {(row["size"], row["comparator"]): row for row in rows if row["metric"] == metric}
        axis.axvline(0, color="#596a7c", linestyle="--", linewidth=.8)
        for i, key in enumerate(labels):
            row = by_key.get(key)
            if row is None:
                continue
            center, low, high = row["mean_diff"], row.get("ci_low"), row.get("ci_high")
            shade = "#1e5d83" if row["family"] == "primary" else "#8094aa"
            error = [[center - low], [high - center]] if low is not None and high is not None else None
            axis.errorbar(center, i, xerr=error, color=shade, marker="o", markersize=4, capsize=3)
        axis.set_xlabel(label + "\nFull CLCS minus comparator")
        panel(axis, "x")
    axes[0].set_yticks(range(len(labels)), [f"{arm}" if len({s for s, a in labels}) == 1
                                          else f"{arm}, {size} stations" for size, arm in labels])
    axes[0].invert_yaxis()
    fig.suptitle("Map-paired performance differences with 95% confidence intervals")
    write_plot(fig, output, "Fig11_Paired_Performance_Differences_with_95_CI")


def numeric(value):
    return f"{value:.3g}" if value is not None else "—"


def analyze_markdown(path, stage, summaries, statuses, tests, in_dir):
    pooled = [row for row in summaries if row["scenario"] == "pooled"]
    lines = [
        "# Advanced CLCS experiment analysis",
        "",
        f"Stage {stage}. The tables report observed runs in the supplied dataset.",
        "",
        "| Partition | Stations | Arm | Scheduled | Completed | Timeouts | Closed-loop min | Sortie min |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in pooled:
        lines.append(
            f"| {row['partition']} | {row['size']} | {row['arm']} · {row['algorithm']} | {row['scheduled']} | {row['completed']} "
            f"| {row['timeout']} | {numeric(row['closure_min_mean'])} | {numeric(row['flight_min_mean'])} |"
        )
    lines.extend([
        "", "Core outcome means use the completed runs with a recorded value. All statuses remain in "
        "`run_status_counts.csv`. Timing summaries use every recorded measurement, including measurements "
        "available from unsuccessful runs.", "",
    ])
    failures = [row for row in statuses if row["scenario"] == "pooled"
                and row["status"] not in SUCCESS | {"status_not_recorded"}]
    if failures:
        lines.extend(["## Recorded non-success statuses", ""])
        for row in failures:
            lines.append(f"- {row['partition']}, {row['size']} stations, {row['arm']} had {row['count']} runs with status `{row['status']}`.")
        lines.append("")
    if stage == 7:
        lines.extend([
            "## Primary hypotheses", "",
            "Full CLCS is compared with the original baseline (A) and the pre-specified combined "
            "advanced control ALNS + RHO (J). The two core metrics form four primary contrasts at "
            "each validated scale. Holm adjustment is applied across the primary family, separately "
            "for the paired t-test and Wilcoxon tests.", "",
            "| Stations | Comparator | Metric | Maps | Pairs usable / scheduled | CLCS minus comparator | 95% CI "
            "| Holm p (t) | Holm p (Wilcoxon) |",
            "|---:|---|---|---:|---:|---:|---|---:|---:|",
        ])
        for row in tests:
            if row["family"] != "primary":
                continue
            ci = f"[{numeric(row.get('ci_low'))}, {numeric(row.get('ci_high'))}]"
            lines.append(
                f"| {row['size']} | {row['comparator']} | {ENDPOINTS[row['metric']]} | {row['n_maps']} "
                f"| {row['usable_pairs']}/{row['expected_pairs']} | {numeric(row.get('mean_diff'))} "
                f"| {ci} | {numeric(row.get('paired_t_p_holm'))} | {numeric(row.get('wilcoxon_p_holm'))} |"
            )
        lines.extend([
            "", "Negative paired differences favor CLCS. Each map contributes one average across available "
            "scenario-specific matched pairs. The intervals in this table are paired t intervals. "
            "Bootstrap intervals, effect sizes, unadjusted tests and exploratory comparisons are in "
            "`paired_significance.csv`. A blank cell denotes an unavailable estimate.", "",
        ])
    if stage in (4, 5):
        convergence = in_dir / "convergence.csv"
        if convergence.is_file():
            curves = curve_groups(convergence)
            if curves:
                gains = [100 * (curve[0][1][0] - curve[-1][1][0]) / curve[0][1][0]
                         for curve in curves if curve[0][1][0] > 0]
                lines.extend([
                    "## ALNS convergence", "",
                    f"{len(curves)} search curves were recorded. The median reduction from the starting plan "
                    f"was {numeric(statistics.median(gains) if gains else None)}% on the planning objective.", "",
                ])
    if stage == 4 and (calibration := in_dir / "rho_calibration.json").is_file():
        record = json.loads(calibration.read_text(encoding="utf-8-sig"))
        lines.extend(["## Rolling horizon calibration", "",
                      f"The tuning cohort selected a {record['selected']}-minute window for the combined arm J.",
                      "", "| Window (min) | Mean planning objective |", "|---:|---:|"])
        lines.extend(f"| {window} | {numeric(objective)} |"
                     for window, objective in sorted(record["objective_by_window"].items(), key=lambda item: int(item[0])))
        lines.append("")
    if stage == 5:
        contrasts = [row for row in tests if row["scenario"] == "pooled"]
        if contrasts:
            lines.extend(["## Development cohort contrasts", "",
                          "| Comparator | Outcome | Usable pairs | CLCS minus comparator | 95% CI |",
                          "|---|---|---:|---:|---|"])
            for row in contrasts:
                interval = f"[{numeric(row.get('ci_low'))}, {numeric(row.get('ci_high'))}]"
                lines.append(f"| {row['comparator']} | {ENDPOINTS[row['metric']]} | {row['usable_pairs']} "
                             f"| {numeric(row.get('mean_diff'))} | {interval} |")
            lines.append("")
    if stage == 6:
        lines.extend([
            "## Timing and resource interpretation", "",
            "Compare matched hardware, thread and budget settings before interpreting scaling differences. "
            "The timing panels summarize recorded per-run metrics. They do not reconstruct pooled decision "
            "percentiles from per-run summaries. Scaling across different feasible samples should be "
            "interpreted together with the recorded timeout and feasibility counts.", "",
            "| Stations | Arm | Mean planning s | Mean decision ms | Run-level p95 ms (mean) "
            "| Peak memory MiB (mean) | Candidate combinations (mean) |",
            "|---:|---|---:|---:|---:|---:|---:|",
        ])
        for row in pooled:
            mean, p95 = row["mean_decision_seconds_mean"], row["p95_decision_seconds_mean"]
            lines.append(f"| {row['size']} | {row['arm']} | {numeric(row['planning_seconds_mean'])} "
                         f"| {numeric(mean * 1000 if mean is not None else None)} "
                         f"| {numeric(p95 * 1000 if p95 is not None else None)} "
                         f"| {numeric(row['overall_peak_rss_mib_mean'])} "
                         f"| {numeric(row['candidate_combinations_mean'])} |")
    temporary = path.with_suffix(".tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, type=int, choices=(4, 5, 6, 7))
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    input_dir = args.input.resolve()
    output = (args.output or input_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    runs = input_dir / "runs.csv"
    rows = canonical(read(runs))
    if not rows:
        raise ValueError(f"No actual results in {runs}")
    summaries, statuses = summarize(rows)
    tests, differences = analyze_pairs(rows, args.stage)
    write(output / "detailed_summary.csv", summaries)
    write(output / "run_status_counts.csv", statuses)
    write(output / "paired_significance.csv", tests)
    write(output / "paired_map_differences.csv", differences)
    analyze_markdown(output / "analysis.md", args.stage, summaries, statuses, tests, input_dir)
    convergence = input_dir / "convergence.csv"
    if args.stage in (4, 5) and convergence.is_file():
        plot_convergence(convergence, output)
    if args.stage == 5:
        plot_advanced(summaries, output)
    if args.stage == 6:
        plot_efficiency(summaries, output)
        plot_scalability(summaries, output)
    if args.stage == 7:
        plot_forest(tests, output)
    inputs = [path for path in (runs, convergence, input_dir / "rho_calibration.json") if path.is_file()]
    provenance = {"stage": args.stage, "rows": len(rows),
                  "sha256": {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in inputs}}
    temporary = output / ".analysis_inputs.json"
    temporary.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    temporary.replace(output / "analysis_inputs.json")


if __name__ == "__main__":
    main()
