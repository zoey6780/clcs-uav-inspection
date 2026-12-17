"""Event-driven rolling-horizon dispatch on observable released verification jobs."""
from dataclasses import dataclass
from math import inf
from time import perf_counter


@dataclass(frozen=True)
class Request:
    point: int
    station: int
    released_at: float
    deadline_operating: float
    hover: float


@dataclass(frozen=True)
class Action:
    task: int
    aircraft: int
    start: float
    flight: object

    def key(self):
        return self.start, self.task, self.aircraft, self.flight.dest


@dataclass(frozen=True)
class Node:
    drones: tuple
    remaining: tuple
    cursor: float
    accrued: float
    schedule: tuple


@dataclass(frozen=True)
class Dispatch:
    action: Action | None
    candidates: tuple
    evaluations: int
    stop_reason: str
    elapsed_seconds: float
    objective: float


class Optimizer:
    def __init__(self, engine, window, *, width=8, evaluation_limit=512, time_limit=.05):
        if window not in (30, 60, 90) or min(width, evaluation_limit, time_limit) <= 0:
            raise ValueError("Invalid rolling-horizon window or computational budget")
        self.engine = engine
        self.window = window
        self.width = width
        self.evaluation_limit = evaluation_limit
        self.time_limit = time_limit

    def choose(self, *, now, drones, requests, queues, points):
        """The optimizer receives only revealed requests and current fleet state."""
        began = perf_counter()
        e = self.engine
        cutoff = now + self.window
        jobs = {job.point: job for job in requests}
        state = tuple(drones)
        queue_first = tuple(station[0] if station else None for station in queues)
        flights = {
            (request.point, origin, landing): e.refly(points[request.point], origin, landing, request.hover)
            for request in requests
            for origin in range(len(queue_first))
            for landing in sorted({origin, request.station})
        }
        shortest = {
            job.point: min((flight.marks[0][1] for (point, _, _), flight in flights.items()
                            if point == job.point and flight.energy <= 70 + e.EPS), default=self.window)
            for job in requests
        }

        def cost(job, close, flying):
            return (close - job.released_at
                    + 2 * max(0., e.operating(close) - job.deadline_operating) + .3 * flying)

        def forecast_first(aircraft):
            delays = []
            for station, flight in enumerate(queue_first):
                options = [max(now, ready) for location, ready in aircraft if location == station]
                delays.append(e.start_at(min(options), flight.flight) if options and flight is not None else
                              cutoff if flight is not None else now)
            return tuple(delays)

        old_survey = forecast_first(state)

        def score(node):
            projected = forecast_first(node.drones)
            survey = sum(.5 * max(0., new - old) + 2 * max(0., new - 240.)
                         for new, old, flight in zip(projected, old_survey, queue_first) if flight is not None)
            terminal = sum(cost(jobs[task], cutoff + shortest[task], 0.)
                           for task in node.remaining)
            return node.accrued + survey + terminal

        def actions(node):
            counts = [0] * len(queue_first)
            for station, _ in node.drones:
                counts[station] += 1
            for task in node.remaining:
                job = jobs[task]
                for aircraft, (origin, ready) in enumerate(node.drones):
                    destinations = [origin]
                    if (origin != job.station and counts[job.station] < e.CAPACITY
                            and counts[origin] > 1):
                        destinations.append(job.station)
                    for dest in destinations:
                        flight = flights[task, origin, dest]
                        if flight.energy > 70 + e.EPS:
                            continue
                        begin = e.start_at(max(node.cursor, ready, job.released_at), flight.flight)
                        if begin <= cutoff + e.EPS:
                            yield Action(task, aircraft, begin, flight)

        def extend(node, action):
            updated = list(node.drones)
            updated[action.aircraft] = (action.flight.dest, action.start + action.flight.ready_after)
            addition = cost(jobs[action.task], action.start + action.flight.marks[0][1], action.flight.flight)
            return Node(tuple(updated), tuple(task for task in node.remaining if task != action.task),
                        action.start, node.accrued + addition, (*node.schedule, action))

        root = Node(state, tuple(jobs), now, 0., ())
        root_actions = tuple(actions(root))
        evaluated = 1
        best = root
        best_score = score(root)
        frontier = [root]
        stop = "search_exhausted"
        for _ in requests:
            candidates = {}
            for node in frontier:
                choices = root_actions if not node.schedule else actions(node)
                for action in choices:
                    if evaluated >= self.evaluation_limit:
                        stop = "evaluation_budget"
                        break
                    if perf_counter() - began >= self.time_limit:
                        stop = "time_budget"
                        break
                    child = extend(node, action)
                    value = score(child)
                    evaluated += 1
                    rank = (value, -len(child.schedule), tuple(step.key() for step in child.schedule))
                    signature = child.drones, child.remaining, child.cursor
                    if signature not in candidates or rank < candidates[signature][0]:
                        candidates[signature] = rank, child
                    best_rank = (best_score, -len(best.schedule), tuple(step.key() for step in best.schedule))
                    if rank < best_rank:
                        best_score, best = value, child
                if stop != "search_exhausted":
                    break
            if not candidates or stop != "search_exhausted":
                break
            frontier = [item[1] for item in sorted(candidates.values(), key=lambda item: item[0])[:self.width]]
        chosen = best.schedule[0] if best.schedule else None
        if chosen is None and root_actions:
            feasible_now = [action for action in root_actions if action.start <= now + e.EPS]
            if feasible_now:
                # Work-conserving safeguard when terminal relaxation prefers an empty schedule.
                chosen = min(feasible_now, key=lambda action:
                             (cost(jobs[action.task], action.start + action.flight.marks[0][1], action.flight.flight),
                              action.key()))
        return Dispatch(chosen, root_actions, evaluated, stop, perf_counter() - began, best_score)


def build_engine(supplement, instrumentation, *, size=5, window=60, **budgets):
    """Install a dispatch hook in an isolated simulator without editing legacy files."""
    source = instrumentation.observed_source(supplement.PATCHED)
    anchor = "        did_launch=False\n        for pid in released:"
    hook = """        did_launch=False
        if mode=='rho' and released:
            observed = tuple(RHO_REQUEST(pid, points[pid].station, discovered[pid]+cases[pid][1],
                operating(discovered[pid]+cases[pid][1])+(60 if cases[pid][0] else 120), cases[pid][2])
                for pid in released)
            planned = RHO.choose(now=now, drones=tuple((d.station,d.ready) for d in drones),
                                 requests=observed, queues=queues, points=points)
            action = planned.action
            _trace.decision(now, action.task if action else released[0],
                            (action.aircraft,action.start,action.flight) if action else None, None,
                            [(a.aircraft,a.start,a.flight) for a in planned.candidates],
                            [], [], planned.elapsed_seconds)
            _trace.decisions[-1].update(objective_evaluations=planned.evaluations,
                                        stop_reason=planned.stop_reason, rho_objective=planned.objective)
            if action and action.start<=now+EPS:
                source_station = drones[action.aircraft].station
                target_station = points[action.task].station
                if source_station != target_station:
                    audit['cross']+=1
                    audit['stay']+=int(action.flight.dest==target_station)
                launch(action.aircraft,action.flight,'verify')
                did_launch=True
        for pid in (() if mode=='rho' else released):"""
    if source.count(anchor) != 1:
        raise ValueError("Original simulator does not match the audited RHO insertion point")
    engine = supplement.engine("clcs1214_rho_engine", source.replace(anchor, hook, 1))
    supplement.setup(engine, size)
    engine.RHO_REQUEST = Request
    engine.RHO = Optimizer(engine, window, **budgets)
    return engine
