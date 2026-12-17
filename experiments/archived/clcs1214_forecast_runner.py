"""Stage 1 metrics replay and stage 2 forecasting experiments on frozen routes."""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import gzip
import hashlib
import importlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
import statistics
import sys
import time


WEIGHTS = (0, 0.1, 0.25, 0.5, 1, 2, 5)
HORIZONS = (10, 20, 30, 45, 60, 90, 120)
FIT_SEED_START = 305_000_000
HISTORY_SEEDS_PER_LAYOUT = 200
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path, content):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_modules(source):
    sys.path.insert(0, str(source))
    supplement = importlib.import_module("supplement_20261202")
    instrumentation = importlib.import_module("clcs1214_instrumentation")
    return supplement, instrumentation


def run_job(job):
    source, layout, scenario, sample_rows, routes, combinations = job
    supplement, instrumentation = load_modules(source)
    engine = instrumentation.observed_engine(supplement)
    factor, concentrated = supplement.SCENARIOS[scenario]
    points = engine.make_points(layout, concentrated)
    flights = tuple(tuple(engine.patrol([points[p] for p in seq]) for seq in station) for station in routes)
    if sorted(p for station in routes for seq in station for p in seq) != list(range(len(points))):
        raise ValueError(f"Invalid frozen route coverage: {layout}, {scenario}")
    if any(flight.energy > 70 + engine.EPS for station in flights for flight in station):
        raise ValueError(f"Infeasible frozen route energy: {layout}, {scenario}")
    (_, inspected, _, baseline_flights), _ = instrumentation.run(
        engine, points, flights, {}, "no_reflight")
    baseline = engine.Baseline(inspected)
    baseline.flight_total = sum(flight[1] for flight in baseline_flights)
    partition = {name: [] for name in ("runs", "predictions", "decisions", "candidates", "tasks", "sorties")}
    for sample in sample_rows:
        seed = int(sample["seed"])
        cases = engine.make_cases(points, seed, factor)
        for weight, horizon in combinations:
            started = time.perf_counter()
            mode = "cfa_prediction" if weight else "cfa_no_prediction"
            result, trace = instrumentation.run(engine, points, flights, cases, mode,
                                                baseline, weight=weight, horizon=horizon, detail=True)
            metrics = result[0]
            elapsed = time.perf_counter() - started
            ident = dict(layout=layout, scenario=scenario, seed=seed, forecast_weight=weight,
                         forecast_horizon=horizon)
            partition["runs"].append(dict(**ident, simulation_seconds=elapsed,
                                          **(metrics | trace.metrics)))
            if (weight, horizon) == (1, 60):
                for metric in ("closure_min", "flight_min", "tasks", "verified"):
                    expected = sample[metric]
                    observed = metrics[metric]
                    if not ((not expected and observed is None) or (
                            expected and math.isclose(float(expected), observed, rel_tol=0, abs_tol=1e-7))):
                        raise AssertionError(f"Frozen CLCS mismatch {ident} {metric}: {expected} vs {observed}")
                for name, records in {
                    "predictions": trace.forecasts, "decisions": trace.decisions,
                    "candidates": trace.candidates, "tasks": trace.tasks, "sorties": trace.sorties,
                }.items():
                    partition[name].extend(dict(**ident, **item) for item in records)
    return partition


def historical_predictions(source, keys, predictions):
    """Fit an unconditional empirical historical rate by scenario and severity."""
    supplement, _ = load_modules(source)
    engine = supplement.engine("clcs1214_history", supplement.PATCHED)
    supplement.setup(engine, 5)
    durations = {}
    for index, (layout, scenario) in enumerate(keys):
        factor, concentrated = supplement.SCENARIOS[scenario]
        points = engine.make_points(layout, concentrated)
        for repeat in range(HISTORY_SEEDS_PER_LAYOUT):
            seed = FIT_SEED_START + index * HISTORY_SEEDS_PER_LAYOUT + repeat
            for severe, duration, _ in engine.make_cases(points, seed, factor).values():
                durations.setdefault((scenario, bool(severe)), []).append(duration)
    learned = {}
    for row in predictions:
        key = row["scenario"], row["severe"], row["horizon_min"]
        if key not in learned:
            history = durations[key[:2]]
            learned[key] = sum(value <= key[2] for value in history) / len(history)
        row["historical_probability"] = learned[key]


def calibration(predictions):
    summaries, bins = [], []
    scenarios = sorted({row["scenario"] for row in predictions})
    for scenario in [*scenarios, "pooled"]:
        rows = predictions if scenario == "pooled" else [row for row in predictions if row["scenario"] == scenario]
        if not rows:
            continue
        for source, field in (("CLCS", "probability"), ("Historical average", "historical_probability")):
            groups = [[] for _ in range(10)]
            for row in rows:
                groups[min(int(row[field] * 10), 9)].append((row[field], row["completed_in_window"]))
            errors = []
            for index, group in enumerate(groups):
                if not group:
                    continue
                mean_prob = statistics.mean(prob for prob, _ in group)
                observed = statistics.mean(outcome for _, outcome in group)
                errors.append(len(group) * abs(mean_prob - observed))
                bins.append(dict(scenario=scenario, model=source, lower=index / 10,
                                 upper=(index + 1) / 10, n=len(group),
                                 mean_probability=mean_prob, observed_frequency=observed))
            summaries.append(dict(scenario=scenario, model=source, n=len(rows),
                                  brier_score=statistics.mean(
                                      (row[field] - row["completed_in_window"]) ** 2 for row in rows),
                                  expected_calibration_error=sum(errors) / len(rows)))
    return summaries, bins


def aggregate(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["scenario"], row["forecast_weight"], row["forecast_horizon"]), []).append(row)
    results = []
    skip = {"layout", "scenario", "seed", "forecast_weight", "forecast_horizon"}
    for (scenario, weight, horizon), records in sorted(groups.items()):
        result = dict(scenario=scenario, forecast_weight=weight, forecast_horizon=horizon, n=len(records))
        for key in records[0].keys() - skip:
            vals = [row[key] for row in records if isinstance(row.get(key), (int, float))]
            if vals:
                result[key + "_mean"] = statistics.mean(vals)
                result[key + "_sd"] = statistics.stdev(vals) if len(vals) > 1 else None
        results.append(result)
    return results


def save_partition(path, result):
    temporary = path.with_suffix(".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, allow_nan=False)
    temporary.replace(path)


def validate_launch_gate(path):
    gate = json.loads(path.read_text(encoding="utf-8"))
    if not gate.get("passed"):
        raise SystemExit("Original reproduction gate has not passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--routes", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gate", type=Path)
    parser.add_argument("--phase", type=int, choices=(1, 2), required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.phase == 2 and not args.smoke:
        if args.gate is None:
            parser.error("--gate is required for formal phase 2")
        validate_launch_gate(args.gate)
    if args.workers < 1:
        parser.error("--workers must be positive")

    for variable in THREAD_VARIABLES:
        os.environ[variable] = "1"
    output = args.output.resolve()
    checkpoint = output / "checkpoints"
    checkpoint.mkdir(parents=True, exist_ok=True)
    schemes = {(1, 60)} if args.phase == 1 else (
        {(weight, 60) for weight in WEIGHTS} | {(1, horizon) for horizon in HORIZONS})
    reference = {}
    for row in read_csv(args.reference):
        if row["arm"] == "weight8":
            reference.setdefault((int(row["layout"]), row["scenario"]), []).append(row)
    plans = {(int(row["layout"]), row["scenario"]): ast.literal_eval(row["routes"])
             for row in read_csv(args.routes) if row["arm"] == "weight8"}
    if not reference or reference.keys() != plans.keys():
        raise ValueError("Frozen case keys and route keys differ")
    keys = sorted(reference)
    if args.smoke:
        keys = [keys[0]]
        reference[keys[0]] = sorted(reference[keys[0]], key=lambda row: int(row["seed"]))[:2]
    manifest = dict(phase=args.phase, smoke=args.smoke, scenarios=[list(key) for key in keys],
                    combinations=sorted(schemes), reference_sha256=fingerprint(args.reference),
                    routes_sha256=fingerprint(args.routes), original_engine_sha256=fingerprint(
                        args.source / "formal_engine_scaled.py"),
                    runner_sha256=fingerprint(Path(__file__)),
                    instrumentation_sha256=fingerprint(Path(__file__).with_name("clcs1214_instrumentation.py")),
                    python=platform.python_version(), platform=platform.platform(),
                    numeric_threads=1)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing != json.loads(json.dumps(manifest)):
            raise ValueError("Existing checkpoints have a different experiment manifest")
    else:
        write_json(manifest_path, manifest)
    write_csv(output / "seeds.csv", [
        dict(layout=key[0], scenario=key[1], seed=row["seed"], partition="frozen_original")
        for key in keys for row in reference[key]
    ])
    partitions = {key: checkpoint / f"{key[0]}_{key[1]}.json.gz" for key in keys}
    pending = [key for key, path in partitions.items() if not path.exists()]
    print(f"PHASE {args.phase} CHECKPOINTS {len(keys) - len(pending)}/{len(keys)}", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(run_job, (args.source.resolve(), *key, reference[key], plans[key],
                                        sorted(schemes))): key for key in pending}
        for index, future in enumerate(as_completed(futures), start=len(keys) - len(pending) + 1):
            key = futures[future]
            save_partition(partitions[key], future.result())
            print(f"PROGRESS {index}/{len(keys)} {key[0]} {key[1]}", flush=True)
    combined = {name: [] for name in ("runs", "predictions", "decisions", "candidates", "tasks", "sorties")}
    for path in partitions.values():
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for name, records in json.load(handle).items():
                combined[name].extend(records)
    if args.phase == 2:
        historical_predictions(args.source.resolve(), keys, combined["predictions"])
        write_csv(output / "historical_fit_seeds.csv", [
            dict(layout=key[0], scenario=key[1], seed=FIT_SEED_START + i * HISTORY_SEEDS_PER_LAYOUT + j,
                 partition="historical_baseline_fit")
            for i, key in enumerate(keys) for j in range(HISTORY_SEEDS_PER_LAYOUT)
        ])
        scores, bins = calibration(combined["predictions"])
        write_csv(output / "calibration_summary.csv", scores)
        write_csv(output / "calibration_bins.csv", bins)
    for label, records in combined.items():
        write_csv(output / f"{label}.csv", records)
    write_csv(output / "summary.csv", aggregate(combined["runs"]))
    expected = len(schemes) * sum(len(reference[key]) for key in keys)
    if len(combined["runs"]) != expected:
        raise ValueError(f"Expected {expected} runs, found {len(combined['runs'])}")
    write_json(output / "COMPLETE.json", {
        "passed": True, "runs": expected, "predictions": len(combined["predictions"]),
        "decisions": len(combined["decisions"]), "jobs": len(keys), "workers": args.workers,
    })


if __name__ == "__main__":
    main()
