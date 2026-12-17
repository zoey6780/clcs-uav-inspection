"""Create the forecasting figures from checked CSVs, in vector and raster form."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


SCENARIOS = {
    "base": "Regular",
    "heavy": "Higher load",
    "concentrated": "Concentrated risk",
    "heavy_concentrated": "Higher load and concentrated risk",
}
COLORS = ("#276b88", "#a04e32", "#4a7663", "#72518a")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as reader:
        return list(csv.DictReader(reader))


def save(fig, output, name):
    fig.savefig(output / (name + ".pdf"), bbox_inches="tight")
    fig.savefig(output / (name + ".png"), bbox_inches="tight", dpi=600)
    plt.close(fig)


def style(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#dbe3e8", linewidth=.5)
    axis.set_axisbelow(True)


def sensitivity(summary, output, kind):
    if kind == "weight":
        x, fixed = "forecast_weight", "forecast_horizon"
        control_value, xlabel = 60, "Forecast weight (tested settings)"
        filename = "Fig03_Forecasting_Weight_Sensitivity"
    else:
        x, fixed = "forecast_horizon", "forecast_weight"
        control_value, xlabel = 1, "Forecast horizon (min)"
        filename = "Fig06_Forecast_Horizon_Sensitivity"
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4), layout="constrained")
    for ax, (metric, label) in zip(axes, (
        ("closure_min_mean", "Mean closed-loop completion time (min)"),
        ("flight_min_mean", "Fleet total sortie operating time (min)"),
    )):
        for color, (scenario, display) in zip(COLORS, SCENARIOS.items()):
            series = sorted((float(row[x]), float(row[metric])) for row in summary
                            if row["scenario"] == scenario and float(row[fixed]) == control_value)
            xvals, yvals = zip(*series)
            positions = range(len(xvals)) if kind == "weight" else xvals
            ax.plot(positions, yvals, marker="o", color=color, label=display, linewidth=1.3, markersize=3.3)
            if kind == "horizon":
                baseline = next(float(row[metric]) for row in summary if row["scenario"] == scenario
                                and float(row["forecast_weight"]) == 0)
                ax.axhline(baseline, color=color, linestyle=":", alpha=.65, linewidth=.8)
        ax.axvline(xvals.index(1.) if kind == "weight" else 60, color="#6c7782", linestyle="--", linewidth=.8)
        ax.set(xlabel=xlabel, ylabel=label)
        if kind == "weight":
            ax.set_xticks(positions, [f"{value:g}" for value in xvals])
        else:
            ax.set_xticks(xvals)
        style(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, fontsize=8)
    save(fig, output, filename)


def calibration_plot(rows, output):
    fig, ax = plt.subplots(figsize=(4.5, 4.1), layout="constrained")
    ax.plot([0, 1], [0, 1], color="#6c7782", linestyle="--", linewidth=1, label="Perfect calibration")
    for color, name in zip(COLORS, ("CLCS", "Historical average")):
        data = sorted((float(row["mean_probability"]), float(row["observed_frequency"]), int(row["n"]))
                      for row in rows if row["scenario"] == "pooled" and row["model"] == name)
        if data:
            predicted, observed, count = zip(*data)
            ax.plot(predicted, observed, color=color, label=name, linewidth=1.2)
            ax.scatter(predicted, observed, s=[12 + 38 * c / max(count) for c in count], color=color)
    ax.set(xlabel="Mean predicted completion probability",
           ylabel="Observed completion frequency", xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    style(ax)
    save(fig, output, "Fig07_Forecast_Probability_Calibration")


def change_rates(decisions, output):
    fig, ax = plt.subplots(figsize=(7.8, 3.6), layout="constrained")
    definitions = (
        ("decision_changed", "Any decision"),
        ("aircraft_changed", "UAV assignment"),
        ("depart_changed", "Departure time"),
        ("landing_changed", "Landing station"),
    )
    for index, (color, (scenario, label)) in enumerate(zip(COLORS, SCENARIOS.items())):
        eligible = [row for row in decisions if row["scenario"] == scenario and row["shadow"]]
        if not eligible:
            continue
        rates = [sum(row[field] == "True" for row in eligible) / len(eligible) for field, _ in definitions]
        locations = [position + .18 * (index - 1.5) for position in range(len(definitions))]
        ax.bar(locations, rates, width=.16, color=color, label=label)
    ax.set_ylabel("Share of comparable decision states")
    ax.set_xticks(range(len(definitions)), [label for _, label in definitions])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="upper left", frameon=False, fontsize=8, ncols=2)
    style(ax)
    save(fig, output, "Fig08_Forecasting_Decision_Change_Rate")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42})
    summary = read(args.results / "summary.csv")
    sensitivity(summary, args.output, "weight")
    sensitivity(summary, args.output, "horizon")
    calibration_plot(read(args.results / "calibration_bins.csv"), args.output)
    change_rates(read(args.results / "decisions.csv"), args.output)


if __name__ == "__main__":
    main()
