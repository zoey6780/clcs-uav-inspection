"""Stage 3 CLCS supply-demand and rectification-uncertainty experiments."""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
import re
import statistics
import time

from clcs1214_forecast_runner import (
    THREAD_VARIABLES, fingerprint, load_modules, read_csv, save_partition,
    validate_launch_gate, write_csv, write_json,
)
from clcs1214_statistics import holm, paired_summary


ALPHAS = (0.5, 1.0, 1.5, 2.0, 2.5)
FLEET_SIZES = (5, 6, 7, 8, 9, 10)
SIGMA_MULTIPLIERS = (0.25, 0.5, 1.0, 1.5, 2.0)
LOGNORMAL = {False: (75.0, 0.35), True: (180.0, 0.40)}
CORE = ("closure_min", "flight_min")
UNFINISHED = re.compile(r"Unfinished jobs: cfa_prediction, inspections=(\d+), closed=(\d+)")
MILP_PROFILE_FAILURE = re.compile(r"Route MILP station (\d+) status ([12])")


def fleets(total):
    count, extra = divmod(total, 5)
    return list(dict.fromkeys(
        tuple(count + int((station - offset) % 5 < extra) for station in range(5))
        for offset in range(5)
    ))


def lognormal_parameters(median, sigma, sd_multiplier):
    mean = median * math.exp(sigma * sigma / 2)
    base_sd = mean * math.sqrt(math.expm1(sigma * sigma))
    target_sd = base_sd * sd_multiplier
    sigma_new = math.sqrt(math.log1p((target_sd / mean) ** 2))
    median_new = mean * math.exp(-sigma_new * sigma_new / 2)
    if not (math.isfinite(target_sd) and median_new > 0 and sigma_new > 0):
        raise ValueError("Infeasible lognormal parameters")
    if sd_multiplier == 1:
        median_new, sigma_new = median, sigma
    assert math.isclose(median_new * math.exp(sigma_new * sigma_new / 2), mean, rel_tol=1e-12)
    assert math.isclose(mean * math.sqrt(math.expm1(sigma_new * sigma_new)), target_sd, rel_tol=1e-12)
    return median_new, sigma_new, mean, target_sd


def scale_cases(cases, parameters, sd_multiplier):
    if sd_multiplier == 1:
        return cases.copy()
    result = {}
    for task, (severe, duration, hover) in cases.items():
        median, sigma = LOGNORMAL[bool(severe)]
        median_new, sigma_new, _, _ = parameters[bool(severe)]
        z = math.log(duration / median) / sigma
        changed_duration = median_new * math.exp(sigma_new * z)
        if not (math.isfinite(changed_duration) and changed_duration > 0):
            raise ValueError("Invalid simulated rectification duration")
        result[task] = severe, changed_duration, hover
    return result


def tuned_probability(parameters):
    # Input includes only elapsed age, horizon, observed severity and configured distribution.
    def probability(age, horizon, severe):
        median, sigma, _, _ = parameters[bool(severe)]

        def survival(minutes):
            if minutes <= 0:
                return 1.0
            return 0.5 * math.erfc(math.log(minutes / median) / (sigma * math.sqrt(2)))

        return max(0.0, min(1.0, 1.0 - survival(age + horizon) / max(1e-300, survival(age))))
    return probability


def prepare(engine, points, routes, *, cache=None):
    if sorted(point for station in routes for trip in station for point in trip) != list(range(len(points))):
        raise ValueError("Archived CLCS routes do not cover each point exactly once")
    if cache is None:
        cache = {}
    flights = []
    for station, trips in enumerate(routes):
        station_flights = []
        for trip in trips:
            if trip not in cache:
                cache[trip] = engine.patrol([points[p] for p in trip])
            flight = cache[trip]
            if flight.energy > 70 + engine.EPS or any(points[p].station != station for p in trip):
                raise ValueError("Archived CLCS route violates energy or point station membership")
            station_flights.append(flight)
        flights.append(tuple(station_flights))
    engine.DECISION_TIMES = []
    _, inspections, _, baseline_flights = engine.simulate(points, flights, {}, "no_reflight")
    baseline = engine.Baseline(inspections)
    baseline.flight_total = sum(row[1] for row in baseline_flights)
    return tuple(flights), baseline


def candidates_for_fleet(source, layout, fleet):
    # Archived profile builders use supplement.setup internally. Set the fleet
    # on every engine in this isolated worker, then restore the module function.
    import importlib

    supplement, _ = load_modules(source)
    fresh = importlib.import_module("fresh_validation_20261203")
    original_setup = supplement.setup

    def setup_with_fleet(engine, size):
        original_setup(engine, size)
        if size != 5:
            raise ValueError("E05 expects five stations")
        engine.FLEET = fleet

    started = time.perf_counter()
    supplement.setup = setup_with_fleet
    try:
        nearby, high, _, _, solver_timing = fresh.profiles(layout, "base")
    except RuntimeError as exc:
        failure = MILP_PROFILE_FAILURE.fullmatch(str(exc))
        if failure is None:
            raise
        station, status = map(int, failure.groups())
        return {}, time.perf_counter() - started, [{"station": station, "status": status}], (
            "planning_solver_timeout" if status == 1 else "planning_infeasible"
        )
    finally:
        supplement.setup = original_setup
    plans = {}
    for mask in range(32):
        route = tuple(high[i] if mask & (1 << i) else nearby[i] for i in range(5))
        plans.setdefault(route, mask)
    return plans, time.perf_counter() - started, solver_timing, None


def select_routes(engine, points, prepared, alpha, seeds):
    start = time.perf_counter()
    samples = [engine.make_cases(points, seed, alpha) for seed in seeds]
    traces, feasible = [], []
    for mask, (routes, (plan, baseline)) in prepared.items():
        results, timeouts = [], 0
        for cases in samples:
            engine.DECISION_TIMES = []
            try:
                result = engine.simulate(points, plan, cases, "cfa_prediction", baseline)[0]
            except RuntimeError as exc:
                if UNFINISHED.fullmatch(str(exc)) is None:
                    raise
                timeouts += 1
                continue
            if result["tasks"] != result["verified"] or result["max_airborne_draw"] > 70 + engine.EPS:
                raise AssertionError("Unexpected incomplete or energy-infeasible candidate")
            results.append(result)
        closure = [row["closure_min"] for row in results if row["closure_min"] is not None]
        flight = [row["flight_min"] for row in results]
        mean_closure = statistics.fmean(closure) if closure else None
        mean_flight = statistics.fmean(flight) if flight else None
        score = mean_flight + 8 * (mean_closure or 0) if flight and not timeouts else None
        traces.append({
            "mask": mask, "planning_closure_min": mean_closure, "planning_flight_min": mean_flight,
            "planning_timeouts": timeouts, "planning_objective": score,
        })
        if score is not None:
            feasible.append((score, mean_closure or 0, mask))
    selected = min(feasible)[2] if feasible else None
    return selected, traces, time.perf_counter() - start


def evaluate(instrumentation, engine, points, flights, baseline, cases, identity, *, detail, planning_failure=None):
    partition = dict(runs=[], predictions=[], decisions=[], tasks=[], sorties=[])
    for weight in (0, 1):
        ident = dict(identity, forecast_weight=weight, forecast_horizon=60)
        if flights is None:
            partition["runs"].append(dict(ident, status=planning_failure or "planning_infeasible",
                                           tasks=len(cases), verified=0, uncompleted_tasks=len(cases),
                                           task_completion_rate=0.0 if cases else None))
            continue
        started = time.perf_counter()
        mode = "cfa_prediction" if weight else "cfa_no_prediction"
        try:
            result, trace = instrumentation.run(
                engine, points, flights, cases, mode, baseline,
                weight=weight, horizon=60, detail=detail,
            )
        except RuntimeError as exc:
            match = UNFINISHED.fullmatch(str(exc))
            if match is None:
                raise
            inspected, verified = map(int, match.groups())
            partition["runs"].append(dict(
                ident, status="simulation_horizon_exceeded", tasks=len(cases), verified=verified,
                uncompleted_tasks=len(cases)-verified, task_completion_rate=verified / len(cases) if cases else None,
                inspected_before_horizon=inspected, simulation_seconds=time.perf_counter()-started,
            ))
            continue
        metrics = result[0]
        if metrics["max_airborne_draw"] > 70 + engine.EPS:
            raise AssertionError("Evaluation flight violates battery limit")
        partition["runs"].append(dict(
            ident, status="completed", simulation_seconds=time.perf_counter()-started,
            uncompleted_tasks=metrics["tasks"] - metrics["verified"],
            empty_candidate_decisions=sum(not row["candidate_count"] for row in trace.decisions),
            **(metrics | trace.metrics),
        ))
        for name, records in (("predictions", trace.forecasts), ("decisions", trace.decisions),
                              ("tasks", trace.tasks), ("sorties", trace.sorties)):
            partition[name].extend(dict(ident, **record) for record in records)
    return partition


def new_partition():
    return dict(runs=[], predictions=[], decisions=[], tasks=[], sorties=[], plans=[], planning_scores=[])


def merge_partition(partition, records):
    for key, rows in records.items():
        partition[key].extend(rows)


def supply_job(source, layout, fleet, alphas, planning_seeds, evaluation_seeds, checkpoints):
    supplement, instrumentation = load_modules(source)
    profiles, profile_seconds, solver, profile_failure = candidates_for_fleet(source, layout, fleet)
    planning_engine = supplement.engine("e05_planning", supplement.PATCHED)
    supplement.setup(planning_engine, 5)
    planning_engine.FLEET = fleet
    points = planning_engine.make_points(layout, False)
    cache = {}
    prepared = {mask: (routes, prepare(planning_engine, points, routes, cache=cache))
                for routes, mask in profiles.items()}
    engine = instrumentation.observed_engine(supplement, name="e05_observed")
    engine.FLEET = fleet
    for alpha in alphas:
        chosen, scores, seconds = select_routes(planning_engine, points, prepared, alpha, planning_seeds)
        routes, (flights, baseline) = prepared[chosen] if chosen is not None else (None, (None, None))
        identity = dict(experiment="E05", scenario="base", layout=layout, fleet_size=sum(fleet),
                        allocation="-".join(map(str, fleet)), alpha=alpha)
        partition = new_partition()
        for seed in evaluation_seeds:
            cases = engine.make_cases(points, seed, alpha)
            records = evaluate(
                instrumentation, engine, points, flights, baseline, cases, dict(identity, seed=seed),
                detail=False, planning_failure=profile_failure,
            )
            merge_partition(partition, records)
        partition["plans"].append(dict(identity, routes=routes, mask=chosen, unique_combinations=len(prepared),
                                       planning_seconds=seconds, fleet_profile_seconds=profile_seconds,
                                       solver_timing=solver, profile_failure=profile_failure))
        partition["planning_scores"].extend(dict(identity, **row) for row in scores)
        save_partition(checkpoints[alpha], partition)
        print(f"E05 CHECKPOINT map={layout} fleet={identity['allocation']} alpha={alpha}", flush=True)


def uncertainty_job(source, layout, scenario, routes, multipliers, evaluation_seeds, checkpoints):
    supplement, instrumentation = load_modules(source)
    original = supplement.engine("e06_planning", supplement.PATCHED)
    supplement.setup(original, 5)
    factor, concentrated = supplement.SCENARIOS[scenario]
    points = original.make_points(layout, concentrated)
    flights, baseline = prepare(original, points, routes)
    unscaled = {seed: original.make_cases(points, seed, factor) for seed in evaluation_seeds}
    engine = instrumentation.observed_engine(supplement, name="e06_observed")
    for multiplier in multipliers:
        parameters = {key: lognormal_parameters(*base, multiplier) for key, base in LOGNORMAL.items()}
        engine.completion_probability = original.completion_probability if multiplier == 1 else tuned_probability(parameters)
        identity = dict(experiment="E06", scenario=scenario, layout=layout, fleet_size=8,
                        allocation="2-2-2-1-1", sd_multiplier=multiplier)
        partition = new_partition()
        for seed, cases in unscaled.items():
            records = evaluate(
                instrumentation, engine, points, flights, baseline,
                scale_cases(cases, parameters, multiplier), dict(identity, seed=seed), detail=True,
            )
            merge_partition(partition, records)
        partition["plans"].append(dict(identity, routes=routes, parameters=parameters))
        save_partition(checkpoints[multiplier], partition)
        print(f"E06 CHECKPOINT map={layout} scenario={scenario} multiplier={multiplier}", flush=True)


def summarize(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in (*fields, "forecast_weight"))].append(row)
    summary = []
    for key, group in sorted(groups.items()):
        record = dict(zip((*fields, "forecast_weight"), key, strict=True))
        record.update(runs=len(group), completed=sum(r["status"] == "completed" for r in group),
                      planning_infeasible=sum(r["status"] == "planning_infeasible" for r in group),
                      planning_solver_timeouts=sum(r["status"] == "planning_solver_timeout" for r in group),
                      simulated_horizon_exceeded=sum(r["status"] == "simulation_horizon_exceeded" for r in group))
        for field in sorted(set().union(*(row.keys() for row in group))):
            if field in {*fields, "forecast_weight", "layout", "seed", "fleet_size", "forecast_horizon"}:
                continue
            samples = [row[field] for row in group if isinstance(row.get(field), (float, int))]
            if samples:
                record[field + "_mean"] = statistics.fmean(samples)
                record[field + "_sd"] = statistics.stdev(samples) if len(samples) > 1 else None
        summary.append(record)
    return summary


def paired(rows, fields):
    designs = defaultdict(dict)
    for row in rows:
        design = tuple(row[key] for key in fields)
        key = row["layout"], row["allocation"], row["seed"]
        group = designs[design].setdefault(key, {})
        if row["forecast_weight"] in group:
            raise ValueError(f"Duplicate result: {design} {key}")
        group[row["forecast_weight"]] = row
    output, map_rows = [], []
    for design, groups in sorted(designs.items()):
        ident = dict(zip(fields, design, strict=True))
        if any(set(pair) != {0, 1} or pair[0]["tasks"] != pair[1]["tasks"] for pair in groups.values()):
            raise ValueError(f"Missing λ match or unequal case count: {design}")
        for metric in CORE:
            by_rotation = defaultdict(list)
            for (layout, allocation, _), pair in groups.items():
                if any(arm["status"] != "completed" or arm.get(metric) is None for arm in pair.values()):
                    continue
                by_rotation[layout, allocation].append((pair[1][metric], pair[0][metric]))
            by_layout = defaultdict(list)
            for (layout, _), samples in sorted(by_rotation.items()):
                by_layout[layout].append(tuple(map(statistics.fmean, zip(*samples))))
            means = {layout: tuple(map(statistics.fmean, zip(*values)))
                     for layout, values in sorted(by_layout.items())}
            map_rows.extend(dict(ident, metric=metric, layout=layout, forecast_value=left,
                                 no_forecast_value=right, paired_difference=left-right,
                                 observed_rotations=len(by_layout[layout]))
                            for layout, (left, right) in means.items())
            output.append(dict(ident, metric=metric, map_count=len(means), total_run_pairs=len(groups),
                               analyzable_run_pairs=sum(map(len, by_rotation.values())),
                               analysis_family="exploratory", **paired_summary(means)))
    for pvalue in ("paired_t_p", "wilcoxon_p"):
        holm(output, pvalue, pvalue + "_holm")
    return output, map_rows


def read_routes(path):
    routes = {}
    for row in read_csv(path):
        if row["arm"] != "weight8":
            continue
        key = int(row["layout"]), row["scenario"]
        if key in routes:
            raise ValueError(f"Duplicate original route: {key}")
        routes[key] = ast.literal_eval(row["routes"])
    return routes


def run_tasks(pool, function, items):
    futures = {pool.submit(function, *args): key for key, args in items}
    for done, future in enumerate(as_completed(futures), 1):
        future.result()
        print(f"PROGRESS {done}/{len(items)} {futures[future]}", flush=True)


def save_results(experiment, directory, paths, fields, expected):
    combined = new_partition()
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            merge_partition(combined, json.load(handle))
    if len(combined["runs"]) != expected:
        raise ValueError(f"{experiment} expected {expected} runs but got {len(combined['runs'])}")
    for name, records in combined.items():
        if records:
            write_csv(directory / f"{name}.csv", records)
    write_csv(directory / "summary.csv", summarize(combined["runs"], fields))
    tests, differences = paired(combined["runs"], fields)
    write_csv(directory / "significance.csv", tests)
    write_csv(directory / "map_paired_differences.csv", differences)
    return len(combined["runs"])


def check_stage_2(gate):
    validate_launch_gate(gate)
    manifest = json.loads(gate.with_name("manifest.json").read_text(encoding="utf-8"))
    if manifest.get("phase") != 2 or manifest.get("smoke") is not False:
        raise SystemExit("A passed formal Stage 2 gate is required before running Stage 3")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--routes", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--gate", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    check_stage_2(args.gate)
    for variable in THREAD_VARIABLES:
        os.environ[variable] = "1"
    source = args.source.resolve()
    routes = read_routes(args.routes)
    if not routes:
        raise ValueError("No archived CLCS routes")
    alphas = (0.5, 2.5) if args.smoke else ALPHAS
    sizes = (5, 8) if args.smoke else FLEET_SIZES
    multipliers = (0.25, 1.0, 2.0) if args.smoke else SIGMA_MULTIPLIERS
    route_keys = sorted(routes)
    if args.smoke:
        route_keys = route_keys[:1]
    layouts = sorted({layout for layout, _ in route_keys})
    repeats = 2 if args.smoke else 10
    output = args.output.resolve()
    directories = {name: output / name for name in ("E05", "E06")}
    for directory in directories.values():
        (directory / "checkpoints").mkdir(parents=True, exist_ok=True)
    manifest = dict(
        phase=3, smoke=args.smoke, layouts=layouts, scenarios=route_keys,
        fleet_sizes=sizes, alphas=alphas, sd_multipliers=multipliers,
        evaluation_repeats=repeats, e05_planning_samples=16, forecast_weights=[0, 1],
        forecast_horizon=60, max_numeric_threads=1,
        e05_initial_profiles="archived base risk, regenerated for each balanced fleet",
        e05_combination_search="unique 32 masks, alpha-specific scenarios, frozen weight8, λ=1",
        e06_routes="archived frozen CLCS routes, shared across all uncertainty multipliers and both weights",
        e06_forecast="conditional law uses configured multiplier and observed age/severity",
        e06_draws="common standardized lognormal draw by map, scenario, point and repeat",
        e05_model_horizon_timeout="stock engine simulation bound of 14 days",
        e06_model_horizon_timeout="stock engine simulation bound of 14 days",
        source_sha256={name: fingerprint(source / name) for name in (
            "formal_engine_scaled.py", "supplement_20261202.py", "fresh_validation_20261203.py",
            "scale_weight8_20261203.py", "strict_local_20261202.py", "hybrid12_20261202.py",
            "patrol_order_trial_20261202.py",
        )},
        gate_sha256=fingerprint(args.gate), routes_sha256=fingerprint(args.routes),
        code_sha256={name: fingerprint(Path(__file__).with_name(name)) for name in (
            Path(__file__).name, "clcs1214_forecast_runner.py", "clcs1214_instrumentation.py",
            "clcs1214_statistics.py",
        )},
        python=platform.python_version(), platform=platform.platform(),
    )
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing != json.loads(json.dumps(manifest)):
            raise ValueError("Existing checkpoints have a different experiment manifest")
    else:
        write_json(manifest_path, manifest)
    supply, uncertainty, supply_paths, uncertainty_paths = [], [], [], []
    seeds = defaultdict(list)
    for index, layout in enumerate(layouts):
        planning = tuple(306_100_000 + index * 100 + rep for rep in range(16))
        evaluation = tuple(306_200_000 + index * 100 + rep for rep in range(repeats))
        seeds["E05"].extend(dict(layout=layout, seed=seed, partition=label)
                            for label, sequence in (("planning", planning), ("evaluation", evaluation)) for seed in sequence)
        for size in sizes:
            allocations = fleets(size)
            if args.smoke:
                allocations = allocations[:1]
            for allocation in allocations:
                label = "-".join(map(str, allocation))
                paths = {alpha: directories["E05"] / "checkpoints" / f"{layout}_{label}_{alpha:g}.json.gz"
                         for alpha in alphas}
                supply_paths.extend(paths.values())
                pending = [alpha for alpha, checkpoint in paths.items() if not checkpoint.exists()]
                if pending:
                    supply.append(((layout, label), (source, layout, allocation, pending, planning, evaluation, paths)))
    for index, (layout, scenario) in enumerate(route_keys):
        evaluation = tuple(306_300_000 + index * 100 + rep for rep in range(repeats))
        seeds["E06"].extend(dict(layout=layout, scenario=scenario, seed=seed, partition="evaluation")
                            for seed in evaluation)
        paths = {value: directories["E06"] / "checkpoints" / f"{layout}_{scenario}_{value:g}.json.gz"
                 for value in multipliers}
        uncertainty_paths.extend(paths.values())
        pending = [multiplier for multiplier, checkpoint in paths.items() if not checkpoint.exists()]
        if pending:
            uncertainty.append(((layout, scenario), (source, layout, scenario, routes[layout, scenario],
                                                      pending, evaluation, paths)))
    for name, directory in directories.items():
        write_csv(directory / "seeds.csv", seeds[name])
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        run_tasks(pool, supply_job, supply)
        run_tasks(pool, uncertainty_job, uncertainty)
    e05 = save_results("E05", directories["E05"], supply_paths,
                       ("fleet_size", "alpha"), 2 * repeats * len(supply_paths))
    e06 = save_results("E06", directories["E06"], uncertainty_paths,
                       ("scenario", "sd_multiplier"), 2 * repeats * len(uncertainty_paths))
    write_json(output / "COMPLETE.json", dict(
        passed=True, smoke=args.smoke, E05_runs=e05, E06_runs=e06,
        E05_checkpoints=len(supply_paths), E06_checkpoints=len(uncertainty_paths),
    ))


if __name__ == "__main__":
    main()
