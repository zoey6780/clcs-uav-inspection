"""Render the demand and rectification sensitivity figures from paired results."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

from clcs1214_forecast_report import COLORS, SCENARIOS, read, save, style


ENDPOINTS = (
    ("closure_min", "Mean closed-loop completion time"),
    ("flight_min", "Fleet total sortie operating time"),
)


def supply_plot(records, out):
    alphas = sorted({float(row["alpha"]) for row in records})
    fleets = sorted({int(row["fleet_size"]) for row in records})
    fig, axes = plt.subplots(1, 2, figsize=(8.1, 3.5), layout="constrained")
    for axis, (metric, label) in zip(axes, ENDPOINTS):
        index = {(int(row["fleet_size"]), float(row["alpha"])): row
                 for row in records if row["metric"] == metric}
        matrix = np.array([
            [float(row["mean_diff"]) if (row := index[uav, alpha])["mean_diff"] else np.nan
             for alpha in alphas] for uav in fleets
        ])
        finite = np.abs(matrix[np.isfinite(matrix)])
        limit = max(.1, max(finite, default=.1))
        image = axis.imshow(matrix, cmap="RdBu_r", norm=TwoSlopeNorm(0, -limit, limit), aspect="auto")
        axis.set_xticks(range(len(alphas)), [f"{value:g}" for value in alphas])
        axis.set_yticks(range(len(fleets)), fleets)
        axis.set(xlabel="Anomaly probability multiplier", ylabel="Number of UAVs", title=label)
        for i, values in enumerate(matrix):
            for j, value in enumerate(values):
                axis.text(j, i, f"{value:+.1f}" if np.isfinite(value) else "NA",
                          ha="center", va="center", fontsize=7,
                          color="white" if abs(value) > limit * .66 else "#142536")
        fig.colorbar(image, ax=axis, shrink=.78, label="With forecast minus without (min)")
    save(fig, out, "Fig04_Fleet_Size_Demand_Intensity")


def uncertainty_plot(records, out):
    fig, axes = plt.subplots(1, 2, figsize=(8.1, 3.5), layout="constrained")
    for axis, (metric, label) in zip(axes, ENDPOINTS):
        axis.axhline(0, color="#6c7782", linestyle="--", linewidth=.8)
        for color, (scenario, display) in zip(COLORS, SCENARIOS.items()):
            rows = sorted((row for row in records if row["metric"] == metric and row["scenario"] == scenario
                           and row["mean_diff"]), key=lambda row: float(row["sd_multiplier"]))
            if not rows:
                continue
            multipliers = np.array([float(row["sd_multiplier"]) for row in rows])
            estimate = np.array([float(row["mean_diff"]) for row in rows])
            axis.plot(multipliers, estimate, marker="o", markersize=3.3, linewidth=1.2, color=color, label=display)
            lower = [float(row["ci_low"]) if row["ci_low"] else np.nan for row in rows]
            upper = [float(row["ci_high"]) if row["ci_high"] else np.nan for row in rows]
            axis.fill_between(multipliers, lower, upper, color=color, alpha=.10)
            axis.set_xticks(multipliers, [f"{multiplier:g}" for multiplier in multipliers])
        axis.set(xlabel="Rectification-time standard deviation multiplier",
                 ylabel="With forecast minus without (min)", title=label)
        style(axis)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, fontsize=8)
    save(fig, out, "Fig05_Rectification_Time_Uncertainty")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42})
    supply_plot(read(args.results / "E05/significance.csv"), args.output)
    uncertainty_plot(read(args.results / "E06/significance.csv"), args.output)


if __name__ == "__main__":
    main()
