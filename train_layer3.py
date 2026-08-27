"""
train_layer3.py

Generates labeled training examples for the Layer 3 fault classifier by
running many synthetic flights (nominal + each fault type), extracting
Layer 1 z-scores at the moment Layer 1 first flags an anomaly, and
labeling that feature vector with the fault type that caused it.

Feature vector = z-score of every sensor at the flagged timestep. This is
what makes classification possible: different faults have different
CORRELATED z-score signatures across sensors (e.g. cavitation moves
PT-05/PT-06/VIB-01 together; injector_clog moves FR-01 then PT-01 with a
lag) — that correlation pattern is what the Random Forest is actually
learning, not any single sensor's value in isolation.
"""

from __future__ import annotations

import random
from sensors_config import SENSOR_IDS, layer1_kwargs_for
from layer1_baseline import MultiSensorBaseline
from synthetic_data import generate_flight_run, FAULT_TYPES


def _extract_features_from_run(
    run: list[dict[str, float]],
    fault_type: str | None,
    fault_start: int | None,
    max_samples_after_flag: int = 10,
) -> list[tuple[list[float], str]]:
    """
    Feeds one flight run through a fresh Layer 1 bank, and for every
    anomaly-flagged timestep AFTER the fault has actually started, records
    (z_score_vector, label). Label is "nominal" if no fault was injected
    (used to teach the classifier what a false-alarm-driven flag, with no
    real underlying fault, looks like too).
    """
    bank = MultiSensorBaseline({sid: layer1_kwargs_for(sid) for sid in SENSOR_IDS})
    examples = []
    samples_collected = 0

    for t, readings in enumerate(run):
        # sensor_dropout injects a private "_dropout_target" key sometimes;
        # strip it before feeding Layer 1 (it's metadata, not a real sensor)
        clean = {k: v for k, v in readings.items() if k in SENSOR_IDS}
        results = bank.update(clean)
        any_flag = any(r.status.is_anomaly for r in results.values())

        if not any_flag:
            continue
        if fault_type is not None and (fault_start is None or t < fault_start):
            continue  # anomaly flagged before the fault even started -> not this fault's signature
        if fault_type is not None and samples_collected >= max_samples_after_flag:
            continue  # cap how many post-fault samples we take per run, keep classes balanced

        z_vector = [results[sid].z_score for sid in SENSOR_IDS]
        label = fault_type if fault_type is not None else "nominal"
        examples.append((z_vector, label))
        samples_collected += 1

    return examples


def generate_training_set(
    n_runs_per_fault: int = 15,
    n_nominal_runs: int = 15,
    n_steady_samples: int = 80,
    fault_start: int = 30,
    seed: int = 123,
) -> tuple[list[list[float]], list[str], list[str]]:
    """
    Returns (X, y, feature_names). feature_names is just SENSOR_IDS in
    order, since features are per-sensor z-scores.
    """
    rng = random.Random(seed)
    X: list[list[float]] = []
    y: list[str] = []

    for fault_type in FAULT_TYPES:
        for _ in range(n_runs_per_fault):
            run = generate_flight_run(
                n_steady_samples, rng, fault_type=fault_type, fault_start=fault_start,
            )
            for z_vec, label in _extract_features_from_run(run, fault_type, fault_start):
                X.append(z_vec)
                y.append(label)

    for _ in range(n_nominal_runs):
        run = generate_flight_run(n_steady_samples, rng, fault_type=None, fault_start=None)
        for z_vec, label in _extract_features_from_run(run, None, None):
            X.append(z_vec)
            y.append(label)

    return X, y, list(SENSOR_IDS)
