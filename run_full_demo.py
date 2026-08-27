"""
run_full_demo.py

End-to-end run: startup phase (Layer 2A/DTW) -> steady-state phase
(Layer 2B/autoencoder), with all 13 sensors going through Layer 1 the
whole time, a fault injected partway through steady-state, Layer 3
classifying it, and Layer 4's FSM making the final call.

Run with:  python run_full_demo.py [fault_type]
e.g.:      python run_full_demo.py cavitation
"""

import sys
import random

from sensors_config import SENSOR_IDS, STARTUP_KEY_SENSORS
from synthetic_data import (
    generate_golden_runs, generate_steady_state_samples,
    generate_flight_run, FAULT_TYPES,
)
from train_layer3 import generate_training_set
from pipeline import FDIRPipeline
from layer4_fsm import FSMState

STARTUP_POINTS = 15
STEADY_SAMPLES = 100
FAULT_START = 40


def main():
    fault_type = sys.argv[1] if len(sys.argv) > 1 else "cavitation"
    if fault_type not in FAULT_TYPES and fault_type != "none":
        print(f"Unknown fault type '{fault_type}'. Choose from: {FAULT_TYPES + ['none']}")
        return

    rng = random.Random(99)

    print("Setting up golden runs (Layer 2A), autoencoder training (Layer 2B), "
          "and classifier training (Layer 3)... this takes a few seconds.\n")

    golden_runs = {sid: generate_golden_runs(sid, n_runs=5, n_points=STARTUP_POINTS, rng=rng)
                   for sid in STARTUP_KEY_SENSORS}
    ae_training_data = generate_steady_state_samples(400, rng)
    X_train, y_train, _ = generate_training_set(n_runs_per_fault=20, n_nominal_runs=20, seed=7)

    pipeline = FDIRPipeline(
        golden_runs_by_sensor=golden_runs,
        autoencoder_training_data=ae_training_data,
        classifier_X_train=X_train,
        classifier_y_train=y_train,
        fsm_kwargs={"max_watch_duration": 15, "multi_sensor_abort_count": 3,
                    "recovery_normal_count": 8},
    )

    print(f"=== Running flight: fault_type='{fault_type}', injected at "
          f"t={FAULT_START} (steady-state sample index) ===\n")

    t = 0
    # --- startup phase ---
    for i in range(STARTUP_POINTS):
        readings = {sid: 0.0 for sid in SENSOR_IDS}
        for sid in STARTUP_KEY_SENSORS:
            frac = i / max(STARTUP_POINTS - 1, 1)
            from sensors_config import SENSOR_CONFIGS
            cfg = SENSOR_CONFIGS[sid]
            readings[sid] = cfg["nominal"] * (0.05 + 0.95 * frac) + rng.gauss(0, cfg["noise_std"] * 0.3)
        for sid in SENSOR_IDS:
            if sid not in STARTUP_KEY_SENSORS:
                from sensors_config import SENSOR_CONFIGS
                cfg = SENSOR_CONFIGS[sid]
                readings[sid] = cfg["nominal"] + rng.gauss(0, cfg["noise_std"])

        t += 1
        is_last = (i == STARTUP_POINTS - 1)
        entry = pipeline.run_startup_step(t, readings, startup_complete=is_last)
        if entry.fsm_state != FSMState.GO:
            print(f"  [startup t={t}] FSM -> {entry.fsm_state.value}")

    print(f"\nStartup complete. FSM state: {pipeline.fsm.state.value}\n")

    if pipeline.fsm.state == FSMState.ABORT:
        print("Aborted during startup — stopping here.")
        _print_summary(pipeline)
        return

    # --- steady-state phase, with fault injected ---
    run = generate_flight_run(
        STEADY_SAMPLES, rng,
        fault_type=None if fault_type == "none" else fault_type,
        fault_start=None if fault_type == "none" else FAULT_START,
    )

    last_state = pipeline.fsm.state
    for i, readings in enumerate(run):
        clean = {k: v for k, v in readings.items() if k in SENSOR_IDS}
        t += 1
        entry = pipeline.run_steady_state_step(t, clean)
        if entry.fsm_state != last_state:
            print(f"  [t={t}, sample {i}] FSM: {last_state.value} -> {entry.fsm_state.value}"
                  + (f"  (predicted fault: {entry.predicted_fault}, "
                     f"confidence {entry.fault_confidence:.0%})" if entry.predicted_fault else ""))
            last_state = entry.fsm_state
        if entry.fsm_state == FSMState.ABORT:
            break

    print(f"\nFinal FSM state: {pipeline.fsm.state.value}")
    _print_summary(pipeline)


def _print_summary(pipeline: FDIRPipeline):
    print("\n--- FSM transition history ---")
    for e in pipeline.fsm.history:
        print(" ", e)


if __name__ == "__main__":
    main()
