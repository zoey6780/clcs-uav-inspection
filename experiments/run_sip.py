"""Run the archived CLCS comparison on the supplied SIP inputs."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import csv
from hashlib import sha256
from io import StringIO
import json
from math import isclose
import os
from pathlib import Path
import platform
from statistics import fmean
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE / "archived"))
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy
import scipy
import clcs1214_advanced as original
from clcs1214_sample_bank import draw_points, simulator_cases, stable_seed

SETTING = "lognormal_14_paper"
SCENARIOS = {"regular": "base", "high": "heavy", "concentrated": "concentrated",
             "high_concentrated": "heavy_concentrated"}
METHODS = {"Baseline": ("risk", "local"), "CLCS_CFA": ("clcs", "cfa_prediction"),
           "ALNS_CFA": ("alns", "cfa_prediction"), "CLCS_RHO": ("clcs", "rho"),
           "ALNS_RHO": ("alns", "rho")}
LAYOUT = 1215   # Stable seed namespace for SIP, never used to generate geometry.
RHO_WINDOW = 30


def read_csv(data):
    return list(csv.DictReader(StringIO(data.decode("utf-8-sig"))))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def read_geometry(bundle):
    path = "SIP_Run/data/SIP/simulation_5stations_100points.csv"
    raw = bundle.read(path)
    stations, points = {}, {}
    for row in read_csv(raw):
        station = int(row["station_id"]) - 1
        # Original engine uses km. Translation preserves UTM distances.
        xy = ((float(row["east_m_UTM51N"]) - 277000) / 1000,
              (float(row["north_m_UTM51N"]) - 3460000) / 1000)
        if row["type"] == "simulated_station":
            stations[station] = xy
        elif row["type"] == "candidate_inspection":
            points[int(row["point_id"]) - 1] = (station, xy)
        else:
            raise ValueError(f"Unexpected geometry row: {row['type']}")
    if sorted(stations) != list(range(5)) or sorted(points) != list(range(100)):
        raise ValueError("Expected five stations and 100 inspection points")
    return [stations[i] for i in range(5)], points, raw


@contextmanager
def sip_inputs(supplement, stations, geometry, risks):
    """Inject geometry at the shared setup hook, including CLCS profiles and RHO."""
    setup_original = supplement.setup

    def setup(engine, size):
        setup_original(engine, size)
        engine.STATIONS = list(stations)

        def make_points(seed, concentrated=False):
            return [engine.Point(i, *geometry[i], int(risks[i]["level"]))
                    for i in range(len(geometry))]

        engine.make_points = make_points

    supplement.setup = setup
    try:
        yield
    finally:
        supplement.setup = setup_original


def load_cases(draw_bytes, geometry):
    cases = {rep: {} for rep in range(1, 11)}
    for row in read_csv(draw_bytes):
        rep, point = int(row["rep"]), int(row["point"]) - 1
        if point not in geometry or point in cases[rep] or row["major"] not in ("0", "1"):
            raise ValueError(f"Invalid draw at repetition {rep}, point {point + 1}")
        cases[rep][point] = (row["major"] == "1", float(row["rectification"]), float(row["service"]))
    return cases


def run_scenario(bundle, output, name, scenario, stations, geometry):
    folder = output / name
    folder.mkdir()
    prefix = f"SIP_Run/results/{SETTING}/{name}"
    risk_bytes, draw_bytes = (bundle.read(f"{prefix}/{file}.csv") for file in ("risk", "draws"))
    (folder / "risk.csv").write_bytes(risk_bytes)
    (folder / "draws.csv").write_bytes(draw_bytes)
    risk = {int(row["point"]) - 1: row for row in read_csv(risk_bytes)}
    if risk.keys() != geometry.keys():
        raise ValueError("Risk records do not match geometry")
    test_cases = load_cases(draw_bytes, geometry)
    supplement, scale = original.modules(HERE / "archived")
    load, _ = supplement.SCENARIOS[scenario]
    with sip_inputs(supplement, stations, geometry, risk):
        engine = original.instrumentation.observed_engine(supplement, size=5)
        points = engine.make_points(LAYOUT)
        for point in points:
            row = risk[point.id]
            if (int(row["station"]) - 1 != point.station or
                    not isclose(float(row["probability"]), load * engine.RISK_PROBABILITY[point.risk])):
                raise ValueError("Archived risk model or station differs from SIP inputs")

        planning_rows, planning_cases = [], []
        original_sample_engine = supplement.engine("sip_sample_check", supplement.SOURCE)
        supplement.setup(original_sample_engine, 5)
        for rep in range(16):
            seed = stable_seed("planning", LAYOUT, scenario, rep)
            draws = draw_points(points, seed)
            cases = simulator_cases(draws, points, engine.RISK_PROBABILITY, load)
            if cases != original_sample_engine.make_cases(points, seed, load):
                raise AssertionError("Planning samples differ from the archived generator")
            planning_cases.append(cases)
            planning_rows.extend(dict(scenario=name, planning_rep=rep+1, seed=seed,
                                      point=draw.point+1, risk_level=points[draw.point].risk,
                                      probability=float(risk[draw.point]["probability"]),
                                      anomaly=int(draw.point in cases),
                                      anomaly_uniform=draw.anomaly_uniform, major=int(draw.severe),
                                      rectification=draw.rectification_minutes, service=draw.hover_minutes)
                                 for draw in draws)
        if any(train == test for train in planning_cases for test in test_cases.values()):
            raise AssertionError("An entire planning realization duplicates a test realization")
        write_csv(folder / "planning_samples.csv", planning_rows)
        request = dict(layout=LAYOUT, scenario=scenario, size=5, smoke=False, stage=6)
        plans, convergence = original.plan_suite(
            supplement, scale, engine, points, request, {"risk", "clcs", "alns"}, planning_cases)
        write_json(folder / "plans.json", plans)
        write_csv(folder / "alns_convergence.csv", convergence)
        print(name, {method: (data["planning_status"], data["candidate_combinations"])
                     for method, data in plans.items()}, flush=True)
        rho = original.rho.build_engine(supplement, original.instrumentation, size=5, window=RHO_WINDOW)

        runs = []
        for method, (planner, mode) in METHODS.items():
            metadata = plans[planner]
            active = rho if mode == "rho" else engine
            route = metadata["route"]
            prepared = original.prepare(active, points, route, {}) if route is not None else None
            for rep, cases in test_cases.items():
                row = dict(setting=SETTING, scenario=name, rep=rep, method=method,
                           C_min=None, F_min=None, anomalies=len(cases), verified=None,
                           status=metadata["planning_status"], planning_seconds=metadata["planning_seconds"],
                           planning_stop_reason=metadata["planning_stop_reason"])
                if prepared is not None:
                    try:
                        result, trace = original.instrumentation.run(
                            active, points, prepared[0], cases, mode, prepared[1])
                    except RuntimeError as error:
                        if not str(error).startswith("Unfinished jobs:"):
                            raise
                        row["status"] = "simulation_horizon_exceeded"
                    else:
                        metrics, inspected, closed, sorties = result
                        if (len(inspected) != 100 or set(closed) != cases.keys() or
                                metrics["max_airborne_draw"] > 70 + active.EPS):
                            raise AssertionError("Run violated coverage, task pairing or energy constraints")
                        expected_c = fmean(closed.values()) if cases else None
                        expected_f = sum(sortie[1] for sortie in sorties)
                        if metrics["closure_min"] != expected_c and (
                                expected_c is None or not isclose(metrics["closure_min"], expected_c)):
                            raise AssertionError("Reported C does not match closure timestamps")
                        if not isclose(metrics["flight_min"], expected_f):
                            raise AssertionError("Reported F does not match sortie operating times")
                        row.update(C_min=metrics["closure_min"], F_min=metrics["flight_min"],
                                   verified=len(closed), relocations=trace.metrics["relocation_count"],
                                   rho_wall_budget_hits=sum(d.get("stop_reason") == "time_budget"
                                                            for d in trace.decisions))
                runs.append(row)
        write_csv(folder / "runs.csv", runs)
    return runs


def summarize(output, runs, old_runs):
    def grouped(rows, keys):
        groups = defaultdict(list)
        for row in rows:
            groups[tuple(row[k] for k in keys)].append(row)
        return groups

    def mean(rows, key):
        values = [row[key] for row in rows if row[key] is not None]
        return fmean(values) if values else None

    summary, pairs, pair_summary = [], [], []
    old_lookup = {(row["scenario"], int(row["rep"]), row["method"]): row for row in old_runs}
    current = {(row["scenario"], row["rep"], row["method"]): row for row in runs}
    if len(current) != 200:
        raise AssertionError("Expected 200 distinct runs")
    for (scenario, method), group in grouped(runs, ("scenario", "method")).items():
        summary.append(dict(scenario=scenario, method=method, n=len(group),
                            completed=sum(row["status"] == "completed" for row in group),
                            C_min=mean(group, "C_min"), F_min=mean(group, "F_min")))
    for (method,), group in grouped(summary, ("method",)).items():
        summary.append(dict(scenario="equal_weight", method=method, n=sum(r["n"] for r in group),
                            completed=sum(r["completed"] for r in group),
                            **{k: mean(group, k) if all(r[k] is not None for r in group) else None
                               for k in ("C_min", "F_min")}))
    comparisons = [("CLCS_CFA", "ALNS_CFA"), ("CLCS_RHO", "ALNS_RHO")]
    comparisons += [(method, "Baseline") for method in METHODS if method != "Baseline"]
    for scenario in SCENARIOS:
        for rep in range(1, 11):
            for left, right in comparisons:
                pair = dict(scenario=scenario, rep=rep, method=left, comparator=right)
                for metric in ("C_min", "F_min"):
                    x, y = (current[scenario, rep, method][metric] for method in (left, right))
                    pair["delta_" + metric] = x-y if x is not None and y is not None else None
                    x, y = (old_lookup[scenario, rep, "CLCS" if m == "CLCS_CFA" else m][metric]
                            for m in (left, right))
                    pair["old_delta_" + metric] = float(x)-float(y) if x and y else None
                pairs.append(pair)
    for (left, right), all_pairs in grouped(pairs, ("method", "comparator")).items():
        blocks = {s: [r for r in all_pairs if r["scenario"] == s] for s in SCENARIOS}
        for scope, group in list(blocks.items()) + [("equal_weight", all_pairs)]:
            row = dict(scenario=scope, method=left, comparator=right, n=len(group))
            for prefix in ("delta_", "old_delta_"):
                for metric in ("C_min", "F_min"):
                    key = prefix + metric
                    scenario_means = [mean(block, key) for block in blocks.values()]
                    row[key] = (fmean(scenario_means) if all(x is not None for x in scenario_means)
                                else None) if scope == "equal_weight" else mean(group, key)
                    row[key+"_n"] = sum(r[key] is not None for r in group)
                    row[key+"_lower_count"] = sum(r[key] is not None and r[key] < 0 for r in group)
            pair_summary.append(row)
    for name, rows in (("runs", runs), ("summary", summary), ("paired_runs", pairs),
                       ("paired_summary", pair_summary)):
        write_csv(output / f"{name}.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    with ZipFile(args.zip) as bundle:
        stations, geometry, raw = read_geometry(bundle)
        (args.out / "geometry.csv").write_bytes(raw)
        manifest = dict(setting=SETTING, archive_sha256=sha256(args.zip.read_bytes()).hexdigest(),
                        modules_sha256={f.name: sha256(f.read_bytes()).hexdigest()
                                        for f in sorted((HERE / "archived").glob("*.py"))},
                        entry_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                        python=platform.python_version(), platform=platform.platform(),
                        numpy=numpy.__version__, scipy=scipy.__version__,
                        planning_seed_layout=LAYOUT, planning_samples=16, test_samples=10,
                        methods=METHODS, scenarios=SCENARIOS, planning_limit_s=300,
                        alns_iterations=100, alns_evaluation_limit=101, rho_window=RHO_WINDOW,
                        rho_width=8, rho_evaluation_limit=512, rho_time_limit_s=.05)
        write_json(args.out / "manifest.json", manifest)
        runs = []
        for name, scenario in SCENARIOS.items():
            runs.extend(run_scenario(bundle, args.out, name, scenario, stations, geometry))
        old_runs = [row for row in read_csv(bundle.read("SIP_Run/results/runs.csv"))
                    if row["setting"] == SETTING]
    summarize(args.out, runs, old_runs)
    print(f"Saved {len(runs)} runs to {args.out}", flush=True)


if __name__ == "__main__":
    main()
