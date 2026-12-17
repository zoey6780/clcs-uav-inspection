"""Prepare typed summary tables for the Excel exporter."""
import argparse
import csv
import json
from pathlib import Path


SCENARIOS = {
    "base": "Regular", "heavy": "Higher load", "concentrated": "Concentrated risk",
    "heavy_concentrated": "Higher load and concentrated risk", "pooled": "All scenarios",
}
INTEGER = "#,##0"
DECIMAL = "#,##0.00"
SMALL_DECIMAL = "0.0000"
PERCENT = "0.0%"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def numeric(value, fmt):
    if value in (None, ""):
        return None
    return int(float(value)) if fmt == INTEGER else float(value)


def sheet(name, title, data, columns):
    rows = []
    for record in data:
        vals = []
        for key, _, _, fmt in columns:
            value = record.get(key)
            if fmt:
                value = numeric(value, fmt)
            elif key == "scenario":
                value = SCENARIOS.get(value, value)
            vals.append(value)
        rows.append(vals)
    return dict(name=name, title=title, headers=[col[1] for col in columns],
                widths=[col[2] for col in columns], rows=rows,
                formats={i: col[3] for i, col in enumerate(columns) if col[3]})


def phase1(folder):
    rows = []
    names = {"main": "Five-station main", "baseline": "Conventional baseline",
             "fresh": "Original new-map validation", "scale": "Six-, eight-, and ten-station scaling"}
    for stem, name in names.items():
        file = folder / "validation" / f"{stem}.json"
        if file.exists():
            record = json.loads(file.read_text(encoding="utf-8"))
            rows.append(dict(batch=name, status="Passed" if record["passed"] else "Failed", **record))
    table = sheet("Reproduction", "Original batch reproduction", rows, (
        ("batch", "Original batch", 42, None),
        ("candidate_rows", "Recomputed runs", 20, INTEGER),
        ("missing_count", "Missing runs", 18, INTEGER),
        ("unexpected_count", "Additional runs", 20, INTEGER),
        ("different_value_count", "Different values", 20, INTEGER),
        ("status", "Validation status", 20, None),
    ))
    metrics = sheet("CLCS metrics", "Five-station CLCS replay by scenario",
                    read(folder / "metrics" / "summary.csv"), (
        ("scenario", "Scenario", 43, None),
        ("n", "Recomputed runs", 22, INTEGER),
        ("closure_min_mean", "Closed-loop completion (min)", 32, DECIMAL),
        ("flight_min_mean", "Fleet sortie operation (min)", 32, DECIMAL),
        ("verification_tardiness_rate_mean", "Verification tardiness", 25, PERCENT),
        ("task_completion_rate_mean", "Task completion", 21, PERCENT),
        ("brier_score_mean", "Mean Brier score", 20, SMALL_DECIMAL),
    ))
    comparison_files = sorted(folder.parent.glob("work/*/reproduce/conventional_baseline_*/means.csv"))
    if not comparison_files:
        return [table, metrics]
    comparison = sheet("Paper comparison", "Recomputed five-station baseline comparison",
                       read(comparison_files[-1]), (
        ("scenario", "Scenario", 43, None), ("arm", "Scheduling method", 24, None),
        ("closure_min", "Closed-loop completion (min)", 32, DECIMAL),
        ("flight_min", "Fleet sortie operation (min)", 32, DECIMAL),
        ("verification_wait_min", "Release to verification (min)", 32, DECIMAL),
    ))
    return [table, comparison, metrics]


def phase2(folder):
    summary = read(folder / "summary.csv")
    core = (
        ("n", "Runs", 12, INTEGER),
        ("closure_min_mean", "Closed-loop completion (min)", 31, DECIMAL),
        ("flight_min_mean", "Fleet sortie operation (min)", 29, DECIMAL),
        ("decision_change_rate_mean", "Decision change rate", 24, PERCENT),
    )
    rows_weight = [row for row in summary if int(row["forecast_horizon"]) == 60]
    rows_horizon = [row for row in summary if float(row["forecast_weight"]) in (0, 1)]
    return [
        sheet("E04 Weight", "Forecast weight sensitivity at a 60 min window", rows_weight, (
            ("scenario", "Scenario", 42, None), ("forecast_weight", "Forecast weight", 19, DECIMAL),
            *core, ("mean_selected_forecast_share_abs_mean", "Mean score contribution", 27, PERCENT),
        )),
        sheet("E07 Horizon", "Forecast window sensitivity at a fixed weight", rows_horizon, (
            ("scenario", "Scenario", 42, None), ("forecast_weight", "Forecast weight", 19, DECIMAL),
            ("forecast_horizon", "Forecast window (min)", 24, INTEGER),
            *core,
        )),
        sheet("E08 Calibration", "Rectification completion probability calibration",
              read(folder / "calibration_summary.csv"), (
            ("scenario", "Scenario", 42, None), ("model", "Forecast", 23, None),
            ("n", "Predictions", 16, INTEGER), ("brier_score", "Brier score", 18, SMALL_DECIMAL),
            ("expected_calibration_error", "Expected calibration error", 29, SMALL_DECIMAL),
        )),
        sheet("E09 Decisions", "Decision changes with and without forecasting",
              [row for row in rows_weight if float(row["forecast_weight"]) == 1], (
            ("scenario", "Scenario", 42, None), ("decision_change_rate_mean", "Any change", 20, PERCENT),
            ("uav_assignment_change_rate_mean", "UAV change", 18, PERCENT),
            ("departure_time_change_rate_mean", "Departure change", 22, PERCENT),
            ("landing_station_change_rate_mean", "Landing change", 20, PERCENT),
        )),
        sheet("Paired tests", "Map-level paired tests for forecasting comparisons",
              read(folder / "paired_statistics.csv"), (
            ("scenario", "Scenario", 42, None), ("metric", "Endpoint", 21, None),
            ("comparator_weight", "Comparator weight", 22, DECIMAL),
            ("comparator_horizon", "Comparator window (min)", 27, INTEGER),
            ("family", "Test family", 18, None), ("n_maps", "Paired maps", 15, INTEGER),
            ("mean_diff", "CLCS minus comparator (min)", 33, DECIMAL),
            ("ci_low", "95% CI low", 17, DECIMAL), ("ci_high", "95% CI high", 17, DECIMAL),
            ("paired_t_p_holm", "Holm-adjusted paired t p", 27, SMALL_DECIMAL),
            ("wilcoxon_p_holm", "Holm-adjusted Wilcoxon p", 30, SMALL_DECIMAL),
        )),
    ]


def phase3(folder):
    common = (
        ("metric", "Endpoint", 21, None), ("n_maps", "Paired maps", 16, INTEGER),
        ("total_run_pairs", "Total paired samples", 23, INTEGER),
        ("analyzable_run_pairs", "Analyzable paired samples", 27, INTEGER),
        ("mean_diff", "With forecast minus without (min)", 37, DECIMAL),
        ("ci_low", "95% CI low", 16, DECIMAL), ("ci_high", "95% CI high", 16, DECIMAL),
        ("paired_t_p_holm", "Holm-adjusted paired t p", 27, SMALL_DECIMAL),
        ("wilcoxon_p_holm", "Holm-adjusted Wilcoxon p", 30, SMALL_DECIMAL),
    )
    return [
        sheet("E05 Fleet and demand", "Fleet size and demand sensitivity",
              read(folder / "E05/significance.csv"), (
            ("fleet_size", "Number of UAVs", 19, INTEGER), ("alpha", "Demand multiplier", 22, DECIMAL), *common,
        )),
        sheet("E06 Rectification", "Rectification-time uncertainty sensitivity",
              read(folder / "E06/significance.csv"), (
            ("scenario", "Scenario", 42, None), ("sd_multiplier", "Standard deviation multiplier", 33, DECIMAL),
            *common,
        )),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", type=int, choices=(1, 2, 3))
    parser.add_argument("source", type=Path)
    parser.add_argument("descriptor", type=Path)
    args = parser.parse_args()
    sheets = (phase1, phase2, phase3)[args.phase - 1](args.source)
    args.descriptor.write_text(json.dumps(dict(sheets=sheets), ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
