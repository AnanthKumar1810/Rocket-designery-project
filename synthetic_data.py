"""
synthetic_data.py

Generates synthetic multi-sensor flight runs for the whole 13-sensor
pipeline: a startup transient, steady-state operation, and optional
correlated fault injection.

*** Every fault signature below (which sensors move, by how much, over
what duration) is a PLACEHOLDER I invented to be structurally plausible
and give Layer 3 something with a real correlated pattern to learn from —
none of it comes from your team's engine model or real fault physics.
Swap these functions out once your propulsion sub-team / synthetic
fault-injection pipeline defines real fault signatures; nothing else in
the pipeline (Layers 1-4) needs to change. ***

Fault types (mapped from the charter's fault list to concrete, correlated
multi-sensor signatures so Layer 3 has something meaningful to classify):
  chamber_pressure_drop      - PT-01 alone drifts down
  injector_clog               - FR-01 drifts down, PT-01 follows with a lag
  turbopump_vibration_fault   - VIB-01 spikes, ST-01 drifts down with it
  cavitation                  - PT-05/PT-06 spike erratically + VIB-01 spikes
  sensor_dropout               - one random sensor reads 0 abruptly
"""

from __future__ import annotations

import random
from sensors_config import SENSOR_CONFIGS, SENSOR_IDS

FAULT_TYPES = [
    "chamber_pressure_drop",
    "injector_clog",
    "turbopump_vibration_fault",
    "cavitation",
    "sensor_dropout",
]


def _nominal_reading(sensor_id: str, rng: random.Random) -> float:
    cfg = SENSOR_CONFIGS[sensor_id]
    return cfg["nominal"] + rng.gauss(0, cfg["noise_std"])


def generate_steady_state_samples(n_samples: int, rng: random.Random) -> list[dict]:
    """Pure nominal steady-state snapshots — for training Layer 2B ONLY."""
    return [{sid: _nominal_reading(sid, rng) for sid in SENSOR_IDS} for _ in range(n_samples)]


def generate_startup_sequence(sensor_id: str, n_points: int, rng: random.Random,
                                jitter: float = 0.0) -> list[float]:
    """
    Ramp from ~5% of nominal to 100% of nominal over n_points, with a bit
    of per-run timing jitter (controls how "different" golden runs look
    from each other — used to build the DTW golden-run library).
    """
    cfg = SENSOR_CONFIGS[sensor_id]
    nominal = cfg["nominal"]
    noise = cfg["noise_std"]
    start = nominal * 0.05
    seq = []
    for i in range(n_points):
        frac = i / max(n_points - 1, 1)
        # jitter warps the ramp's effective speed slightly, run to run
        warped_frac = min(frac * (1 + jitter * rng.uniform(-1, 1)), 1.0)
        value = start + (nominal - start) * warped_frac
        seq.append(value + rng.gauss(0, noise * 0.3))
    return seq


def generate_golden_runs(sensor_id: str, n_runs: int, n_points: int, rng: random.Random) -> list[list[float]]:
    return [generate_startup_sequence(sensor_id, n_points, rng, jitter=0.15) for _ in range(n_runs)]


def apply_fault(
    readings: dict[str, float],
    fault_type: str,
    elapsed_since_fault: int,
    rng: random.Random,
) -> dict[str, float]:
    """
    Mutates a nominal reading snapshot to reflect `fault_type`, `elapsed_since_fault`
    samples after the fault began. Returns a new dict (does not mutate input).
    """
    r = dict(readings)
    e = elapsed_since_fault

    if fault_type == "chamber_pressure_drop":
        r["PT-01"] -= 0.08 * e

    elif fault_type == "injector_clog":
        r["FR-01"] -= 0.02 * e
        if e > 15:  # PT-01 follows with a lag, correlated but delayed
            r["PT-01"] -= 0.03 * (e - 15)

    elif fault_type == "turbopump_vibration_fault":
        r["VIB-01"] += 0.15 * e + rng.gauss(0, 0.3)
        r["ST-01"] -= 20 * e

    elif fault_type == "cavitation":
        r["PT-05"] += rng.gauss(0, 3 + 0.2 * e)
        r["PT-06"] += rng.gauss(0, 3 + 0.2 * e)
        r["VIB-01"] += 0.5 + rng.gauss(0, 0.4)

    elif fault_type == "sensor_dropout":
        # deterministic per-call target chosen by caller via readings key presence;
        # default to PT-01 if not otherwise specified
        target = readings.get("_dropout_target", "PT-01")
        r.pop("_dropout_target", None)
        r[target] = 0.0

    else:
        raise ValueError(f"unknown fault_type: {fault_type}")

    return r


def generate_flight_run(
    n_steady_samples: int,
    rng: random.Random,
    fault_type: str | None = None,
    fault_start: int | None = None,
    dropout_target: str | None = None,
) -> list[dict[str, float]]:
    """
    Generates n_steady_samples of steady-state readings, optionally with a
    fault injected starting at `fault_start`. Does NOT include the startup
    ramp — that's handled separately via generate_startup_sequence, since
    Layer 2A (DTW) and Layer 2B (autoencoder) look at different phases.
    """
    run = []
    for t in range(n_steady_samples):
        r = {sid: _nominal_reading(sid, rng) for sid in SENSOR_IDS}
        if fault_type and fault_start is not None and t >= fault_start:
            if fault_type == "sensor_dropout":
                r["_dropout_target"] = dropout_target or rng.choice(SENSOR_IDS)
            r = apply_fault(r, fault_type, t - fault_start, rng)
        run.append(r)
    return run
