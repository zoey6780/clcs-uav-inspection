"""Isolated telemetry for the archived CLCS event simulator."""

from __future__ import annotations

import math
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass, field


def _replace(source, old, new, *, count=1):
    if source.count(old) != count:
        raise ValueError(f"Unexpected archived simulator source at {old!r}")
    return source.replace(old, new)


_AUDIT = "    audit={'cross':0"
_FLIGHT = "        flights.append((now,fl.flight,tag,src,fl.dest,fl.energy))"
_CHOICES = "            if not choices:\n                continue"
_PREDICT = "                        probability=completion_probability(now-found,HORIZON,cases[j][0])"
_RETURN = "                    return base, gap_weight*gap"
_SCORED = "                scored=[(c,*score(c)) for c in choices]"
_GREEDY = "                    return begin+fl.marks[0][1]"
_TIMING = "            DECISION_TIMES.append(time.perf_counter()-_decision_begin)"
_OUTPUT = "    return comparison,inspected,closed,flights"


def observed_source(source):
    """Require all hooks before compiling an observational copy of the engine."""
    source = _replace(source, _AUDIT, "    _trace = TRACE_FACTORY()\n" + _AUDIT)
    source = _replace(
        source, _FLIGHT,
        _FLIGHT + "\n        _trace.launch(now, k, fl, tag, src)",
    )
    source = _replace(
        source, _CHOICES,
        "            _forecast = []\n"
        "            _components = []\n"
        "            _shadow = None\n"
        "            if not choices:\n"
        "                _trace.decision(now, pid, None, None, choices, _components,\n"
        "                                _forecast, time.perf_counter()-_decision_begin)\n"
        "                continue",
    )
    source = _replace(
        source, _PREDICT,
        _PREDICT + "\n"
        "                        if _trace.detail:\n"
        "                            _forecast.append((j, now-found, cases[j][0], HORIZON, probability))",
    )
    source = _replace(
        source, _RETURN,
        "                    if _trace.detail:\n"
        "                        response=end-(discovered[pid]+cases[pid][1])\n"
        "                        _components.append((response,tardiness,delay,fl.flight,gap,\n"
        "                                            base,gap_weight*gap))\n" + _RETURN,
    )
    source = _replace(
        source, _GREEDY,
        "                    finish=begin+fl.marks[0][1]\n"
        "                    if _trace.detail:\n"
        "                        response=finish-(discovered[pid]+cases[pid][1])\n"
        "                        _components.append((response,None,None,fl.flight,None,finish,0.0))\n"
        "                    return finish",
    )
    source = _replace(
        source, _SCORED,
        _SCORED + "\n"
        "                _shadow=min(scored,key=lambda z:(z[1],z[0][1],z[0][0],z[0][2].dest))[0]",
    )
    source = _replace(
        source, _TIMING,
        _TIMING + "\n"
        "            _trace.decision(now, pid, (k,begin,fl), _shadow, choices, _components,\n"
        "                            _forecast, DECISION_TIMES[-1])",
    )
    source = _replace(
        source, _OUTPUT,
        "    _trace.finish(comparison, inspected, discovered, closed, cases, FLEET, operating)\n"
        + _OUTPUT,
    )
    return source


def _mean(values):
    return statistics.fmean(values) if values else None


def _p95(values):
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * 0.95
    lower = math.floor(position)
    fraction = position - lower
    return values[lower] + fraction * (values[math.ceil(position)] - values[lower])


def _action(choice):
    if choice is None:
        return None
    drone, departure, flight = choice
    return drone, departure, flight.dest


@dataclass
class RunTrace:
    detail: bool = False
    decisions: list = field(default_factory=list)
    candidates: list = field(default_factory=list)
    forecasts: list = field(default_factory=list)
    tasks: list = field(default_factory=list)
    sorties: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    def launch(self, now, aircraft, flight, kind, origin):
        self.sorties.append({
            "launch_min": now,
            "drone": aircraft,
            "origin": origin,
            "destination": flight.dest,
            "sortie_min": flight.flight,
            "energy": flight.energy,
            "kind": kind,
            "points": tuple(task for task, _ in flight.marks),
        })

    def decision(self, now, task, chosen, shadow, choices, components, forecasts, seconds):
        reference = _action(shadow)
        actual = _action(chosen)
        ordinal = len(self.decisions)
        row = {
            "decision_id": ordinal,
            "time_min": now,
            "task": task,
            "seconds": seconds,
            "candidate_count": len(choices),
            "objective_evaluations": len(choices),
            "actual": actual,
            "shadow": reference,
            "decision_changed": actual != reference if reference is not None else None,
            "aircraft_changed": actual[0] != reference[0] if reference is not None else None,
            "depart_changed": abs(actual[1] - reference[1]) > 1e-8 if reference is not None else None,
            "landing_changed": actual[2] != reference[2] if reference is not None else None,
        }
        self.decisions.append(row)
        if not self.detail:
            return
        for choice, parts in zip(choices, components, strict=bool(components)):
            response, tardiness, delay, flight, gap, base_score, forecast_score = parts
            action = _action(choice)
            score = base_score + forecast_score
            self.candidates.append({
                "decision_id": ordinal, "task": task, "action": action,
                "response_min": response, "tardiness_cost_input": tardiness,
                "patrol_delay_cost_input": delay, "sortie_min": flight,
                "capacity_shortfall": gap, "base_score": base_score,
                "weighted_forecast_score": forecast_score, "score": score,
                "forecast_share_abs": abs(forecast_score) / (abs(base_score) + abs(forecast_score))
                if base_score or forecast_score else 0.0,
                "chosen": action == actual, "shadow_chosen": action == reference,
            })
        for point, age, severe, horizon, probability in forecasts:
            self.forecasts.append({
                "decision_id": ordinal, "time_min": now, "task": point, "age_min": age,
                "severe": bool(severe), "horizon_min": horizon, "probability": probability,
            })

    def finish(self, result, inspected, discovered, closed, cases, fleet, operating):
        verification = {
            point: sortie for sortie in self.sorties if sortie["kind"] == "verify"
            for point in sortie["points"]
        }
        for p, found in discovered.items():
            severe, duration, _ = cases[p]
            release = found + duration
            finish = closed.get(p)
            sortie = verification.get(p)
            departure = sortie["launch_min"] if sortie else None
            self.tasks.append({
                "task": p, "severe": bool(severe), "discovery_min": found,
                "release_min": release, "departure_min": departure, "close_min": finish,
                "waiting_min": departure - release if departure is not None else None,
                "response_min": finish - release if finish is not None else None,
                "verification_late": operating(finish) - operating(release) > (60 if severe else 120)
                if finish is not None else None,
            })
        for record in self.forecasts:
            p = record["task"]
            release = discovered[p] + cases[p][1]
            record["completed_in_window"] = int(release <= record["time_min"] + record["horizon_min"])
        completed = [row for row in self.tasks if row["close_min"] is not None]
        responses = [row["response_min"] for row in completed]
        waiting = [row["waiting_min"] for row in completed]
        paired = [decision for decision in self.decisions if decision["shadow"] is not None]
        seconds = [decision["seconds"] for decision in self.decisions]
        last_touch = max((*inspected.values(), *closed.values()), default=0.0)
        last_landing = max(
            (sortie["launch_min"] + sortie["sortie_min"] for sortie in self.sorties),
            default=0.0,
        )
        duration = max(last_touch, last_landing)
        available = sum(fleet) * operating(duration)
        occupancy = list(fleet)
        imbalance_area, previous = 0.0, 0.0
        ideal = sum(fleet) / len(fleet)
        for sortie in self.sorties:
            launch = sortie["launch_min"]
            if sortie["origin"] != sortie["destination"]:
                imbalance_area += (operating(launch) - operating(previous)) * _mean(
                    [abs(count - ideal) for count in occupancy]
                )
                occupancy[sortie["origin"]] -= 1
                occupancy[sortie["destination"]] += 1
                previous = launch
        imbalance_area += (operating(duration) - operating(previous)) * _mean(
            [abs(count - ideal) for count in occupancy]
        )
        self.metrics = {
            "mean_verification_wait_to_departure_min": _mean(waiting),
            "mean_verification_response_min": _mean(responses),
            "p95_verification_response_min": _p95(responses),
            "verification_tardiness_rate": _mean([row["verification_late"] for row in completed]),
            "fleet_airborne_utilization": result["flight_min"] / available if available else None,
            "inspection_point_deadline_violation_rate": _mean([moment > 240 for moment in inspected.values()]),
            "relocation_count": sum(sortie["origin"] != sortie["destination"] for sortie in self.sorties),
            "station_capacity_imbalance": imbalance_area / operating(duration) if operating(duration) else None,
            "task_completion_rate": result["verified"] / result["tasks"] if result["tasks"] else None,
            "decision_change_rate": _mean([row["decision_changed"] for row in paired]),
            "uav_assignment_change_rate": _mean([row["aircraft_changed"] for row in paired]),
            "landing_station_change_rate": _mean([row["landing_changed"] for row in paired]),
            "departure_time_change_rate": _mean([row["depart_changed"] for row in paired]),
            "mean_online_decision_seconds": _mean(seconds),
            "median_online_decision_seconds": statistics.median(seconds) if seconds else None,
            "p95_online_decision_seconds": _p95(seconds),
            "max_online_decision_seconds": max(seconds, default=None),
            "candidate_count": sum(row["candidate_count"] for row in self.decisions),
            "objective_evaluations": sum(row["objective_evaluations"] for row in self.decisions),
            "brier_score": _mean([
                (row["probability"] - row["completed_in_window"]) ** 2 for row in self.forecasts
            ]),
        }


def observed_engine(supplement, *, size=5, name="clcs1214_observed", source=None):
    """Create an isolated simulator; use one engine per worker process."""
    if source is None:
        source = supplement.PATCHED
    engine = supplement.engine(name, observed_source(source))
    supplement.setup(engine, size)
    return engine


def run(engine, points, plan, cases, mode, baseline=None, *, weight=None, horizon=None, detail=False):
    """Return the original simulator tuple and separate diagnostic records."""
    if weight is not None and (not math.isfinite(weight) or weight < 0):
        raise ValueError("Prediction weight must be finite and nonnegative")
    if horizon is not None and (not math.isfinite(horizon) or horizon <= 0):
        raise ValueError("Forecast horizon must be finite and positive")
    original_weights = engine.WEIGHTS
    original_horizon = engine.HORIZON
    if weight is not None:
        engine.WEIGHTS = (*original_weights[:3], weight)
    if horizon is not None:
        engine.HORIZON = horizon
    trace = RunTrace(detail=detail)
    engine.TRACE_FACTORY = lambda: trace
    engine.DECISION_TIMES = []
    started = time.perf_counter()
    try:
        result = engine.simulate(points, plan, cases, mode, baseline)
    finally:
        engine.WEIGHTS = original_weights
        engine.HORIZON = original_horizon
        del engine.TRACE_FACTORY
    trace.metrics["instrumented_simulation_seconds"] = time.perf_counter() - started
    if detail:
        scores = defaultdict(list)
        for row in trace.candidates:
            scores[row["decision_id"]].append(row)
        for row in trace.decisions:
            parts = scores[row["decision_id"]]
            chosen = next((part for part in parts if part["chosen"]), None)
            shadow = next((part for part in parts if part["shadow_chosen"]), None)
            if chosen is not None and shadow is not None:
                row["chosen_minus_shadow_score"] = chosen["score"] - shadow["score"]
        selected = [row for row in trace.candidates if row["chosen"]]
        trace.metrics["mean_selected_forecast_share_abs"] = _mean([
            row["forecast_share_abs"] for row in selected
        ])
    return result, trace
