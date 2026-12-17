"""Checkpointed E01/E02/E03/E10/E11/E12 driver for the frozen CLCS simulator."""
import argparse
import ast
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import hashlib
import importlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
import signal
from statistics import fmean
import sys
import time

import clcs1214_alns as alns
import clcs1214_instrumentation as instrumentation
import clcs1214_rho as rho
from clcs1214_forecast_runner import read_csv, save_partition, write_csv, write_json
from clcs1214_sample_bank import draw_points, simulator_cases, stable_seed


SCENARIOS = ("base", "heavy", "concentrated", "heavy_concentrated")
ARMS = {
    "A": ("risk", "local"), "B": ("milp", "cfa_prediction"),
    "C": ("risk", "cfa_prediction"), "D": ("nearest", "cfa_prediction"),
    "E": ("alns", "cfa_prediction"), "F": ("clcs", "cross_greedy_stay"),
    "G": ("clcs", 30), "H": ("clcs", 60), "I": ("clcs", 90),
    "J": ("alns", "selected"), "K": ("clcs", "cfa_no_prediction"), "L": ("clcs", "cfa_prediction"),
}
BENCHMARK = ("A", "E", "RHO", "J", "L")
PLAN_LIMIT_SECONDS = 300
ALNS_EVALUATIONS = 101


class BudgetExceeded(RuntimeError):
    pass


def check_clock(deadline):
    if time.perf_counter() >= deadline:
        raise BudgetExceeded("planning wall-time budget exhausted")


def arm_policy(arm, selected):
    plan, mode = ("clcs", selected) if arm == "RHO" else ARMS[arm]
    return plan, selected if mode == "selected" else mode


def rss(reset=False):
    if reset:
        try:
            Path("/proc/self/clear_refs").write_text("5\n")
        except OSError:
            return None
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return None


def modules(source):
    sys.path.insert(0, str(source))
    s = importlib.import_module("supplement_20261202")
    scale = importlib.import_module("scale_weight8_20261203")
    return s, scale


def normalize_flights(flights):
    return tuple(tuple(tuple(point for point, _ in sortie.marks) for sortie in station) for station in flights)


def prepare(e, points, route, cache):
    def flight(sequence):
        sequence = tuple(sequence)
        if sequence not in cache:
            cache[sequence] = e.patrol([points[p] for p in sequence])
        return cache[sequence]
    flights = tuple(tuple(flight(sequence) for sequence in station) for station in route)
    if any(sortie.energy > 70 + e.EPS for station in flights for sortie in station):
        raise ValueError("Prepared sorties violate the original energy limit")
    ids = sorted(p for station in route for leg in station for p in leg)
    if ids != [point.id for point in points]:
        raise ValueError("Prepared sorties must visit every point exactly once")
    if any(points[p].station != station for station, legs in enumerate(route) for leg in legs for p in leg):
        raise ValueError("Prepared routes violate station membership")
    e.DECISION_TIMES = []
    (_, inspected, _, sorties), _ = instrumentation.run(e, points, flights, {}, "no_reflight")
    reference = e.Baseline(inspected)
    reference.flight_total = sum(sortie[1] for sortie in sorties)
    return flights, reference


def plan_suite(s, scale, e, points, request, required, cases):
    layout, scenario, size = (request[name] for name in ("layout", "scenario", "size"))
    smoke = request["smoke"]
    old = request.get("historical_route")
    plans, logs = {}, []
    cache = {}

    def objective(route):
        flights, baseline = prepare(e, points, route, cache)
        values = []
        for case in cases:
            result, _ = instrumentation.run(e, points, flights, case, "cfa_prediction", baseline)
            metrics = result[0]
            values.append(metrics["flight_min"] + 8 * (metrics["closure_min"] or 0.0))
        return fmean(values)

    def timed(name, function):
        began = time.perf_counter()
        warm_start_seconds = plans["milp"]["planning_seconds"] if name == "alns" else 0.0
        allowance = max(.001, PLAN_LIMIT_SECONDS - warm_start_seconds)
        deadline = began + allowance
        memory_reset = rss(reset=True)
        def expired(signum, frame):
            raise BudgetExceeded("planning wall-time budget exhausted")
        old_handler = None
        if request["stage"] == 6 and hasattr(signal, "SIGALRM"):
            old_handler = signal.signal(signal.SIGALRM, expired)
            signal.setitimer(signal.ITIMER_REAL, allowance)
        try:
            route, count, reason = function(deadline)
            status = "completed"
        except BudgetExceeded:
            route, count, status, reason = None, None, "planning_timeout", "wall_time"
        finally:
            if old_handler is not None:
                signal.setitimer(signal.ITIMER_REAL, 0)
                signal.signal(signal.SIGALRM, old_handler)
        elapsed = time.perf_counter() - began + warm_start_seconds
        if request["stage"] == 6 and elapsed > PLAN_LIMIT_SECONDS and status == "completed":
            route, status, reason = None, "planning_timeout", "wall_time"
        peaks = [value for value in (rss() if memory_reset is not None else None,
                                     plans["milp"]["pre_shift_peak_rss_mib"] if name == "alns" else None)
                 if value is not None]
        plans[name] = dict(route=route, planning_seconds=elapsed, planning_status=status,
                           planning_stop_reason=reason, candidate_combinations=count,
                           pre_shift_peak_rss_mib=max(peaks, default=None))

    def original_routes(kind):
        def solve(deadline):
            check_clock(deadline)
            started = e.milp

            def bounded(*args, **kwargs):
                opts = dict(kwargs.get("options", {}))
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    raise BudgetExceeded("MILP deadline")
                opts["time_limit"] = min(opts.get("time_limit", remaining), remaining)
                kwargs["options"] = opts
                return started(*args, **kwargs)

            e.milp = bounded
            try:
                flights, details = e.sortie_plan(points, kind)
            finally:
                e.milp = started
            if any(station.get("solver_status") == 1 for station in details) and request["stage"] == 6:
                raise BudgetExceeded("MILP reached its time limit")
            return normalize_flights(flights), sum(row.get("candidate_routes", 0) for row in details), "finished"
        return solve

    for kind in ("risk", "nearest", "milp"):
        if kind in required or (kind == "milp" and "alns" in required):
            timed(kind, original_routes(kind))

    if "clcs" in required:
        def optimize_clcs(deadline):
            if old is not None:
                return old, 1 << size, "frozen_original_routes"
            strict, skeleton, _ = scale.profiles(size, layout, scenario)
            best = (math.inf, None)
            examined, unique = 0, set()
            for mask in range(1 << size):
                check_clock(deadline)
                plan = tuple(tuple(tuple(seq) for seq in (skeleton[k] if mask >> k & 1 else strict[k]))
                             for k in range(size))
                if plan in unique:
                    continue
                unique.add(plan)
                value = objective(plan)
                examined += 1
                if value < best[0]:
                    best = value, plan
            return best[1], examined, "enumeration_complete"
        timed("clcs", optimize_clcs)

    if "alns" in required:
        def optimize_alns(deadline):
            starting = plans["milp"]["route"]
            if starting is None:
                raise BudgetExceeded("integer planning reached its deadline")
            limit = 3 if smoke else ALNS_EVALUATIONS
            result = alns.search(e, points, starting, objective,
                                 seed=stable_seed("planning", layout, scenario, size),
                                 iterations=limit - 1, max_evaluations=limit,
                                 max_seconds=max(.01, deadline-time.perf_counter()))
            logs.extend(dict(layout=layout, size=size, scenario=scenario, **row) for row in result.convergence)
            return result.plan, result.objective_evaluations, result.stop_reason
        timed("alns", optimize_alns)
    return plans, logs


def execute_job(request, source, output, previous=None):
    stage, layout, scenario, size = (request[n] for n in ("stage", "layout", "scenario", "size"))
    s, scale = modules(source)
    e = instrumentation.observed_engine(s, size=size)
    load, concentrated = s.SCENARIOS[scenario]
    points = e.make_points(layout, concentrated)
    ident = dict(size=size, layout=layout, scenario=scenario, partition=request["partition"])
    prior = {}
    if previous is not None:
        with gzip.open(previous, "rt", encoding="utf-8") as handle:
            prior = json.load(handle)
    reused_arms = {row["arm"] for row in prior.get("runs", [])}
    active_arms = [arm for arm in request["arms"] if arm not in reused_arms]
    plans_needed = {arm_policy(arm, request["selected"])[0] for arm in active_arms}
    plan_n = 2 if request["smoke"] else 16
    planning_seeds = [stable_seed("planning", layout, scenario, k) for k in range(plan_n)]
    evaluation_seeds = [stable_seed(request["partition"], layout, scenario, k)
                        for k in range(request["repeats"])]
    if set(planning_seeds) & set(evaluation_seeds):
        raise ValueError("Seed collision between planning and evaluation partitions")
    draws = {seed: draw_points(points, seed) for seed in (*planning_seeds, *evaluation_seeds)}
    cases = {seed: simulator_cases(sample, points, e.RISK_PROBABILITY, load) for seed, sample in draws.items()}
    if prior:
        plans = {row["plan"]: row for row in prior["plans"]}
        if plans_needed - plans.keys():
            raise ValueError("Previous stage lacks a route needed for the combined comparison")
        convergence = prior["convergence"]
    else:
        plans, convergence = plan_suite(s, scale, e, points, request, plans_needed,
                                        [cases[seed] for seed in planning_seeds])
    rows, dispatch, forecasts = (prior.get(name, []) for name in ("runs", "decisions", "forecasts"))
    engines = {}
    for arm in active_arms:
        plan_type, mode = arm_policy(arm, request["selected"])
        meta = plans[plan_type]
        engine = e
        if isinstance(mode, int) and meta["route"] is not None:
            if mode not in engines:
                engines[mode] = rho.build_engine(s, instrumentation, size=size, window=mode)
            engine = engines[mode]
        route = meta["route"]
        prepared = prepare(engine, points, route, {}) if route is not None else None
        for seed in evaluation_seeds:
            task_count = len(cases[seed])
            counters = dict(ident, arm=arm, seed=seed, plan_method=plan_type,
                            dispatch_method="rho" if isinstance(mode, int) else mode,
                            rho_window=mode if isinstance(mode, int) else None,
                            **{key: meta[key] for key in ("planning_seconds", "planning_status",
                               "planning_stop_reason", "candidate_combinations", "pre_shift_peak_rss_mib")})
            if prepared is None:
                rows.append(dict(counters, status=meta["planning_status"], tasks=task_count, verified=0,
                                 task_completion_rate=0.0 if task_count else None))
                continue
            reset = rss(reset=True)
            now = time.perf_counter()
            try:
                result, trace = instrumentation.run(
                    engine, points, prepared[0], cases[seed], "rho" if isinstance(mode, int) else mode,
                    prepared[1], detail=(stage == 7 and arm == "L"),
                )
            except RuntimeError as error:
                if not str(error).startswith("Unfinished jobs:"):
                    raise
                verified = int(str(error).split("closed=")[-1])
                rows.append(dict(counters, status="simulation_horizon_exceeded", tasks=task_count, verified=verified,
                                 task_completion_rate=verified / task_count if task_count else None))
                continue
            elapsed = time.perf_counter() - now
            metrics = result[0] | trace.metrics
            if metrics["tasks"] != task_count or metrics["max_airborne_draw"] > 70 + e.EPS:
                raise AssertionError("Paired run failed validation")
            online = {
                name + "_decision_seconds": metrics.get(name + "_online_decision_seconds")
                for name in ("mean", "median", "p95", "max")
            }
            rows.append(dict(counters, **metrics, **online,
                             status="completed" if metrics["verified"] == task_count else "incomplete",
                             simulation_seconds=elapsed, total_computational_seconds=elapsed+meta["planning_seconds"],
                             peak_rss_mib=rss() if reset is not None else None,
                             rho_evaluation_budget_hits=sum(d.get("stop_reason") == "evaluation_budget" for d in trace.decisions),
                             rho_wall_budget_hits=sum(d.get("stop_reason") == "time_budget" for d in trace.decisions)))
            dispatch.extend(dict(ident, arm=arm, seed=seed, **row) for row in trace.decisions)
            forecasts.extend(dict(ident, arm=arm, seed=seed, **row) for row in trace.forecasts)
    partition = dict(runs=rows, decisions=dispatch, forecasts=forecasts, convergence=convergence,
                     plans=prior["plans"] if prior else [dict(ident, plan=name, **meta) for name, meta in plans.items()],
                     seeds=[dict(ident, seed=seed, use=use) for use, seeds in
                            (("planning", planning_seeds), ("evaluation", evaluation_seeds)) for seed in seeds])
    if stage == 7:
        partition["exogenous_samples"] = [
            dict(ident, seed=seed, point=draw.point, anomaly_uniform=draw.anomaly_uniform, severe=draw.severe,
                 rectification_minutes=draw.rectification_minutes, hover_minutes=draw.hover_minutes)
            for seed in evaluation_seeds for draw in draws[seed]
        ]
    save_partition(output, partition)
    return len(rows)


def specification(stage, maps, reserved, smoke, selected):
    dev = sorted({layout for layout, _ in maps})
    repetitions = 2 if smoke else 10

    def jobs(layouts, scenarios, size, kind, arms):
        return [dict(stage=stage, layout=layout, scenario=scenario, size=size, partition=kind,
                     arms=list(arms), repeats=repetitions, smoke=smoke, selected=selected,
                     historical_route=maps.get((layout, scenario)) if size == 5 and stage in (4, 5) else None)
                for layout in (layouts[:1] if smoke else layouts)
                for scenario in (scenarios[:1] if smoke else scenarios)]

    if stage == 4:
        return jobs(reserved["tuning_map_ids"], SCENARIOS, 5, "tuning", ("G", "H", "I")) + jobs(
            dev, SCENARIOS, 5, "development", ("A", "B", "C", "D", "E", "F", "G", "H", "I", "K", "L"))
    if stage == 5:
        return jobs(dev, SCENARIOS, 5, "development", tuple(ARMS))
    if stage == 6:
        sizes = (5,) if smoke else (5, 6, 8, 10)
        return [job for size in sizes for job in jobs(dev[:5], SCENARIOS[:2], size, "development", BENCHMARK)]
    return jobs([303121999] if smoke else reserved["independent_map_ids"],
                SCENARIOS, 5, "holdout", tuple(ARMS))


def merge(paths, output):
    tables = defaultdict(list)
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for name, records in json.load(handle).items():
                tables[name].extend(records)
    for name, records in tables.items():
        if records:
            write_csv(output / f"{name}.csv", records)
    groups = defaultdict(list)
    for row in tables["runs"]:
        groups[row["partition"], row["size"], row["scenario"], row["arm"]].append(row)
    summary = []
    for (partition, size, scenario, arm), group in sorted(groups.items()):
        complete = [row for row in group if row["status"] == "completed"]
        summary.append(dict(partition=partition, size=size, scenario=scenario, arm=arm, runs=len(group),
                            completed=len(complete), failures=len(group)-len(complete),
                            **{field: fmean(values) if (values := [row[field] for row in complete
                                                                 if row.get(field) is not None]) else None
                               for field in ("closure_min", "flight_min", "planning_seconds",
                                             "simulation_seconds", "peak_rss_mib")}))
    write_csv(output / "summary.csv", summary)
    return tables["runs"]


def select_window(rows):
    scores = {}
    for arm, window in zip(("G", "H", "I"), (30, 60, 90)):
        group = [row for row in rows if row["arm"] == arm and row["partition"] == "tuning"]
        if not group or any(row["status"] != "completed" for row in group):
            raise ValueError(f"RHO tuning is incomplete at window {window}")
        scores[window] = fmean(row["flight_min"] + 8 * (row["closure_min"] or 0.) for row in group)
    return dict(selected=min(scores, key=lambda window: (scores[window], window)), objective_by_window=scores,
                source_partition="tuning", tie_rule="shortest window")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=int, choices=(4, 5, 6, 7), required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--routes", type=Path, required=True)
    parser.add_argument("--reserved", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"
    selected = 60
    if args.stage > 4:
        if not args.calibration:
            parser.error("--calibration is required following stage 4")
        selected = json.loads(args.calibration.read_text(encoding="utf-8"))["selected"]
    reserve = json.loads(args.reserved.read_text(encoding="utf-8-sig"))
    maps = {(int(row["layout"]), row["scenario"]): ast.literal_eval(row["routes"])
            for row in read_csv(args.routes) if row["arm"] == "weight8"}
    holdout = set(reserve["independent_map_ids"])
    if len(holdout) < 10 or holdout & (set(reserve["tuning_map_ids"]) | {layout for layout, _ in maps}):
        raise ValueError("Final validation map IDs overlap other experiment partitions")
    requests = specification(args.stage, maps, reserve, args.smoke, selected)
    output = args.output.resolve()
    checkpoint = output / "checkpoints"
    checkpoint.mkdir(parents=True, exist_ok=True)
    module_files = [Path(__file__), *map(lambda module: Path(module.__file__), (alns, rho, instrumentation))]
    manifest = dict(stage=args.stage, smoke=args.smoke, rhos=selected, requests=requests,
                    python=platform.python_version(), platform=platform.platform(),
                    hardware=platform.processor(), cpu=Path("/proc/cpuinfo").read_text().split("model name")[1].splitlines()[0].strip("\t :") if Path("/proc/cpuinfo").exists() else None,
                    ram=Path("/proc/meminfo").read_text().splitlines()[0] if Path("/proc/meminfo").exists() else None,
                    solver="SciPy milp (HiGHS)", planning_time_limit=PLAN_LIMIT_SECONDS,
                    alns_objective_limit=ALNS_EVALUATIONS, threads=1, workers=1 if args.stage == 6 else args.workers,
                    hashes={path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in module_files})
    saved = output / "manifest.json"
    if saved.exists() and json.loads(saved.read_text(encoding="utf-8")) != json.loads(json.dumps(manifest)):
        raise ValueError("Existing checkpoints were created under a different experiment manifest")
    write_json(saved, manifest)
    paths = [checkpoint / f"{job['partition']}_{job['size']}_{job['layout']}_{job['scenario']}.json.gz"
             for job in requests]
    pending = [(job, path) for job, path in zip(requests, paths) if not path.exists()]
    print(f"STAGE {args.stage} CHECKPOINTS {len(paths)-len(pending)}/{len(paths)}", flush=True)
    with ProcessPoolExecutor(max_workers=manifest["workers"], mp_context=multiprocessing.get_context("spawn")) as pool:
        def previous_file(path):
            if args.stage != 5:
                return None
            if not args.previous:
                raise ValueError("Stage 5 requires the verified stage 4 development checkpoints")
            previous = args.previous / "checkpoints" / path.name
            if not previous.is_file():
                raise ValueError(f"Missing verified development checkpoint: {previous}")
            return previous
        futures = {pool.submit(execute_job, job, args.source.resolve(), path, previous_file(path)): path
                   for job, path in pending}
        for index, future in enumerate(as_completed(futures), len(paths)-len(pending)+1):
            print(f"PROGRESS {index}/{len(paths)} {futures[future].stem} runs={future.result()}", flush=True)
    rows = merge(paths, output)
    if len(rows) != sum(job["repeats"] * len(job["arms"]) for job in requests):
        raise AssertionError("Run count does not match the predeclared design")
    if args.smoke and any(row["status"] != "completed" for row in rows):
        raise AssertionError("Smoke evaluation reported unsuccessful runs")
    if args.stage == 4:
        write_json(output / "rho_calibration.json", select_window(rows))
    write_json(output / "COMPLETE.json", dict(passed=True, stage=args.stage, smoke=args.smoke,
                                              jobs=len(paths), runs=len(rows),
                                              failures=sum(row["status"] != "completed" for row in rows)))


if __name__ == "__main__":
    main()
