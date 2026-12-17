"""Adaptive large neighborhood search for the CLCS initial inspection queues."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from heapq import heapify, heappop, heappush
import math
import random
import time


Plan = tuple[tuple[tuple[int, ...], ...], ...]

DESTROY_OPERATORS = (
    "Random Removal", "Worst-Cost Removal", "Related Removal", "High-Risk Removal",
)
REPAIR_OPERATORS = (
    "Greedy Insertion", "Minimum Incremental Cost Insertion",
    "Regret-2 Insertion", "Risk-Priority Insertion",
)


@dataclass
class SearchResult:
    plan: Plan
    objective: float
    start_objective: float
    iterations: int
    objective_evaluations: int
    seconds: float
    stop_reason: str
    convergence: list[dict]
    destroy_operators: list[dict]
    repair_operators: list[dict]
    seed: int


@dataclass
class _Operator:
    name: str
    weight: float = 1.0
    calls: int = 0
    successful: int = 0
    segment_calls: int = 0
    segment_score: float = 0.0

    def record(self, reward, accepted):
        self.calls += 1
        self.successful += int(accepted)
        self.segment_calls += 1
        self.segment_score += reward

    def update(self, reaction):
        if self.segment_calls:
            average = self.segment_score / self.segment_calls
            self.weight = max(0.1, (1 - reaction) * self.weight + reaction * average)
        self.segment_calls = 0
        self.segment_score = 0.0

    def report(self):
        return dict(operator=self.name, calls=self.calls, accepted=self.successful, final_weight=self.weight)


class _Watchdog(RuntimeError):
    pass


def _check_deadline(deadline):
    if time.monotonic() >= deadline:
        raise _Watchdog


def _replace_station(plan, station, new_station):
    return plan[:station] + (new_station,) + plan[station + 1:]


class _Problem:
    def __init__(self, engine, points):
        self.engine = engine
        self.points = {point.id: point for point in points}
        if len(self.points) != len(points):
            raise ValueError("Point identifiers must be unique")
        self.flight = lru_cache(maxsize=10_000)(self._flight)
        self.station_cost = lru_cache(maxsize=20_000)(self._station_cost)
        self.max_risk = max(point.risk for point in points)
        self.spatial_scale = float(getattr(engine, "MAP_SIDE", 0.0)) or max(
            (math.dist(a, b) for a in engine.STATIONS for b in engine.STATIONS), default=1.0,
        ) or 1.0

    def _flight(self, sortie):
        return self.engine.patrol([self.points[point] for point in sortie])

    def _station_cost(self, station, sorties):
        aircraft = [0.0] * self.engine.FLEET[station]
        heapify(aircraft)
        cost = 0.0
        for route in sorties:
            flight = self.flight(route)
            departure = self.engine.start_at(heappop(aircraft), flight.flight)
            heappush(aircraft, departure + flight.ready_after)
            expected_discovery = sum(
                self.engine.RISK_PROBABILITY[self.points[point].risk] * (departure + offset)
                for point, offset in flight.marks
            )
            cost += flight.flight + 8 * expected_discovery
        return cost

    def validate(self, plan):
        if len(plan) != len(self.engine.STATIONS) or any(count <= 0 for count in self.engine.FLEET):
            raise ValueError("The planning problem expects an active fleet at every station")
        seen = set()
        for station, sorties in enumerate(plan):
            for sortie in sorties:
                if not sortie:
                    raise ValueError("Empty sorties are invalid")
                for point in sortie:
                    if point not in self.points or self.points[point].station != station or point in seen:
                        raise ValueError(f"Invalid station assignment or duplicate point {point}")
                    seen.add(point)
                if self.flight(sortie).energy > 70 + self.engine.EPS:
                    raise ValueError(f"Route exceeds the original battery bound at station {station}")
        if seen != self.points.keys():
            raise ValueError("Route plan must visit every inspection point once")

    def remove(self, plan, point):
        station = self.points[point].station
        routes = plan[station]
        revised = tuple(tuple(p for p in route if p != point) for route in routes)
        return _replace_station(plan, station, tuple(route for route in revised if route))

    def destroy(self, plan, count, operator, rng, deadline):
        points = sorted(self.points)
        if operator == DESTROY_OPERATORS[0]:
            removed = rng.sample(points, count)
        elif operator == DESTROY_OPERATORS[1]:
            removed = []
            for _ in range(count):
                _check_deadline(deadline)
                savings = []
                for point in points:
                    station = self.points[point].station
                    candidate = self.remove(plan, point)
                    saving = self.station_cost(station, plan[station]) - self.station_cost(station, candidate[station])
                    savings.append((saving, rng.random(), point, candidate))
                _, _, winner, plan = max(savings)
                removed.append(winner)
                points.remove(winner)
            return plan, removed
        elif operator == DESTROY_OPERATORS[2]:
            reference = self.points[rng.choice(points)]

            def related(point):
                candidate = self.points[point]
                distance = math.dist(reference.xy, candidate.xy) / self.spatial_scale
                risk_difference = abs(reference.risk - candidate.risk) / max(1, self.max_risk)
                return distance + 0.35 * risk_difference + 0.5 * (reference.station != candidate.station)

            removed = sorted(points, key=lambda point: (related(point), point))[:count]
        elif operator == DESTROY_OPERATORS[3]:
            removed = sorted(points, key=lambda point: (-self.points[point].risk, rng.random()))[:count]
        else:
            raise ValueError(f"Unknown destroy operator: {operator}")
        for point in removed:
            plan = self.remove(plan, point)
        return plan, removed

    def insertions(self, plan, point):
        station = self.points[point].station
        routes = plan[station]
        original = self.station_cost(station, routes)
        candidates = []
        for route_position, route in enumerate(routes):
            for point_position in range(len(route) + 1):
                new_route = route[:point_position] + (point,) + route[point_position:]
                flight = self.flight(new_route)
                if flight.energy > 70 + self.engine.EPS:
                    continue
                new_routes = routes[:route_position] + (new_route,) + routes[route_position + 1:]
                cost = self.station_cost(station, new_routes) - original
                candidates.append((cost, route_position, point_position, new_routes))
        if self.flight((point,)).energy <= 70 + self.engine.EPS:
            for route_position in range(len(routes) + 1):
                new_routes = routes[:route_position] + ((point,),) + routes[route_position:]
                cost = self.station_cost(station, new_routes) - original
                candidates.append((cost, route_position, -1, new_routes))
        if not candidates:
            raise ValueError(f"No battery-feasible insertion for point {point}")
        return sorted(candidates)

    def repair(self, plan, removed, operator, deadline):
        remaining = list(removed)
        while remaining:
            _check_deadline(deadline)
            if operator == REPAIR_OPERATORS[0]:
                point = remaining[0]
                candidate = self.insertions(plan, point)[0]
            elif operator == REPAIR_OPERATORS[3]:
                point = min(remaining, key=lambda p: (-self.points[p].risk, p))
                candidate = self.insertions(plan, point)[0]
            else:
                options = {}
                for point in remaining:
                    _check_deadline(deadline)
                    options[point] = self.insertions(plan, point)
                if operator == REPAIR_OPERATORS[1]:
                    point = min(remaining, key=lambda p: (options[p][0][0], p))
                elif operator == REPAIR_OPERATORS[2]:
                    def priority(p):
                        best, *rest = options[p]
                        regret = rest[0][0] - best[0] if rest else math.inf
                        return -regret, best[0], p
                    point = min(remaining, key=priority)
                else:
                    raise ValueError(f"Unknown repair operator: {operator}")
                candidate = options[point][0]
            plan = _replace_station(plan, self.points[point].station, candidate[-1])
            remaining.remove(point)
        return plan


def search(engine, points, initial_plan, evaluator, *, seed, iterations=100, max_evaluations=101,
           max_seconds=120.0, remove_fraction=(0.08, 0.22), update_interval=10,
           reaction=0.25, cooling=0.97, initial_temperature_fraction=0.03):
    """Search feasible plans with the caller's common-sample closed-loop objective.

    The iteration and evaluation limits are deterministic. The wall limit is a
    watchdog between evaluations and during candidate construction. An evaluator
    already in progress must return before the search can stop.
    """
    if not (iterations >= 0 and max_evaluations >= 1 and max_seconds > 0 and math.isfinite(max_seconds)):
        raise ValueError("Invalid ALNS search budget")
    if not (0 < remove_fraction[0] <= remove_fraction[1] <= 1 and points):
        raise ValueError("Invalid removal interval or no inspection points")
    if not (update_interval >= 1 and 0 < reaction <= 1 and 0 < cooling <= 1
            and initial_temperature_fraction > 0 and math.isfinite(initial_temperature_fraction)):
        raise ValueError("Invalid adaptation or annealing settings")

    started = time.monotonic()
    deadline = started + max_seconds
    problem = _Problem(engine, points)
    plan = tuple(tuple(tuple(sortie) for sortie in station) for station in initial_plan)
    problem.validate(plan)
    rng = random.Random(seed)
    initial_value = float(evaluator(plan))
    if not math.isfinite(initial_value):
        raise ValueError("The original MILP start failed closed-loop evaluation")
    current = best = plan
    value = best_value = initial_value
    scores = {plan: initial_value}
    evaluated = 1
    temperature = max(abs(value), 1.0) * initial_temperature_fraction
    destroy_ops = [_Operator(name) for name in DESTROY_OPERATORS]
    repair_ops = [_Operator(name) for name in REPAIR_OPERATORS]
    trace = [dict(iteration=0, objective_evaluations=1, current_objective=value,
                  best_objective=best_value, seconds=time.monotonic() - started)]
    done = 0
    stop_reason = "iteration_budget"

    for i in range(1, iterations + 1):
        if evaluated >= max_evaluations:
            stop_reason = "evaluation_budget"
            break
        try:
            _check_deadline(deadline)
            destroy = rng.choices(destroy_ops, weights=[op.weight for op in destroy_ops], k=1)[0]
            repair = rng.choices(repair_ops, weights=[op.weight for op in repair_ops], k=1)[0]
            n_removed = max(1, round(len(points) * rng.uniform(*remove_fraction)))
            partial, removed = problem.destroy(current, n_removed, destroy.name, rng, deadline)
            candidate = problem.repair(partial, removed, repair.name, deadline)
            problem.validate(candidate)
            _check_deadline(deadline)
        except _Watchdog:
            stop_reason = "wall_budget"
            break

        cached = candidate in scores
        if not cached:
            score = float(evaluator(candidate))
            if math.isnan(score) or score == -math.inf:
                raise ValueError("ALNS evaluator returned an invalid objective")
            scores[candidate] = score
            evaluated += 1
        score = scores[candidate]
        improved_best = score < best_value
        improved_current = score < value
        accepted = math.isfinite(score) and (
            score <= value or rng.random() < math.exp(-(score - value) / temperature)
        )
        if improved_best:
            best, best_value = candidate, score
        if accepted:
            current, value = candidate, score
        reward = 8 if improved_best else 4 if improved_current else 1 if accepted and not cached else 0
        destroy.record(reward, accepted)
        repair.record(reward, accepted)
        if i % update_interval == 0:
            for operator in (*destroy_ops, *repair_ops):
                operator.update(reaction)
        trace.append(dict(
            iteration=i, objective_evaluations=evaluated, current_objective=value,
            best_objective=best_value, proposal_objective=score if math.isfinite(score) else None,
            destroy=destroy.name, repair=repair.name, removed=n_removed, accepted=accepted,
            cached=cached, temperature=temperature, seconds=time.monotonic() - started,
        ))
        temperature = max(1e-15, temperature * cooling)
        done = i

    if time.monotonic() >= deadline:
        stop_reason = "wall_budget"
    for operator in (*destroy_ops, *repair_ops):
        operator.update(reaction)
    problem.validate(best)
    return SearchResult(best, best_value, initial_value, done, evaluated, time.monotonic() - started,
                        stop_reason, trace, [op.report() for op in destroy_ops],
                        [op.report() for op in repair_ops], seed)
