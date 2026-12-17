"""Exogenous samples keyed by map, scenario, repeat and point."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import log
from random import Random


@dataclass(frozen=True)
class Draw:
    point: int
    anomaly_uniform: float
    severe: bool
    rectification_minutes: float
    hover_minutes: float


def stable_seed(partition, layout, scenario, repeat):
    """Use separate repeat streams without Python's process-dependent hash."""
    if partition not in {"planning", "tuning", "development", "holdout"}:
        raise ValueError("The sample bank requires an explicit experiment partition")
    payload = f"clcs-20261214:{partition}:{layout}:{scenario}:{repeat}".encode()
    return int.from_bytes(sha256(payload).digest()[:7], "big")


def draw_points(points, seed):
    """Preserve the original generator's draw sequence for canonical point order."""
    rng = Random(seed)
    draws = []
    for point in sorted(points, key=lambda item: item.id):
        anomaly = rng.random()
        severe = rng.random() < .30
        median, sigma = (180, .40) if severe else (75, .35)
        duration = rng.lognormvariate(log(median), sigma)
        hover = rng.uniform(3, 4)
        draws.append(Draw(point.id, anomaly, severe, duration, hover))
    return tuple(draws)


def simulator_cases(draws, points, risk_probability, load_factor):
    """Construct the private event-generator input from archived task draws."""
    risk = {point.id: point.risk for point in points}
    if len(risk) != len(draws) or risk.keys() != {draw.point for draw in draws}:
        raise ValueError("Unexpected task IDs in the saved exogenous sample")
    return {
        draw.point: (draw.severe, draw.rectification_minutes, draw.hover_minutes)
        for draw in draws
        if draw.anomaly_uniform < min(1., load_factor * risk_probability[risk[draw.point]])
    }


def check_original(engine, layout=20290611, seed=991100):
    """Check equivalence to the legacy generator on original scenarios."""
    for concentrated in (False, True):
        points = engine.make_points(layout, concentrated)
        draws = draw_points(points, seed)
        for load_factor in (1., 1.6):
            original = engine.make_cases(points, seed, load_factor)
            recreated = simulator_cases(draws, points, engine.RISK_PROBABILITY, load_factor)
            if original != recreated:
                raise AssertionError("Exogenous samples do not match the original generator")
