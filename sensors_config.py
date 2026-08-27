"""
sensors_config.py

Defines the 13 continuous sensors (from the project charter's sensor list)
that Layer 1 statistical baselining applies to, plus the parameters each
layer needs per sensor.

*** ALL NUMBERS BELOW ARE PLACEHOLDERS ***
None of these came from your team's engine model, real PT-01 data, or a
datasheet. They are structurally plausible round numbers for a small
bi-propellant gas-generator-cycle engine, chosen ONLY so the pipeline has
something consistent to run against end-to-end. Replace every value here
once your propulsion sub-team / Dr. Panem's data / real sensor specs are
available — nothing downstream needs to change except this file.

Excluded from this list (and why):
  TIME              - not a sensor
  THRUST, ALT, VEL,
  MASS, DRAG         - not stationary signals; they change by design over
                        the flight profile (thrust ramps, mass depletes,
                        altitude climbs). A fixed-baseline Z-score/EWMA
                        check isn't the right tool for these — they'd need
                        a phase-aware expected-trajectory comparison
                        instead, which is future work, not part of this
                        Layer 1/2/3 pipeline.
  VE-01, VE-02        - valve positions are commanded/discrete states, not
                        continuous noisy signals; needs simple
                        state-mismatch logic, not statistics.
"""

# unit is informational only (not used in any calculation) — keep it
# consistent with whatever your real sensor datasheets specify later.
SENSOR_CONFIGS = {
    "PT-01": {"name": "Chamber Pressure",         "unit": "bar", "nominal": 20.0, "noise_std": 0.30},
    "PT-02": {"name": "Fuel Tank Pressure",        "unit": "bar", "nominal": 25.0, "noise_std": 0.30},
    "PT-03": {"name": "LOX Tank Pressure",         "unit": "bar", "nominal": 25.0, "noise_std": 0.30},
    "PT-05": {"name": "Fuel Pump Outlet Pressure", "unit": "bar", "nominal": 40.0, "noise_std": 0.50},
    "PT-06": {"name": "LOX Pump Outlet Pressure",  "unit": "bar", "nominal": 40.0, "noise_std": 0.50},
    "TC-01": {"name": "Injector Temperature",      "unit": "K",   "nominal": 300.0, "noise_std": 4.0},
    "TC-02": {"name": "Nozzle Temperature",        "unit": "K",   "nominal": 800.0, "noise_std": 12.0},
    "TC-03": {"name": "Bearing Temperature",       "unit": "K",   "nominal": 350.0, "noise_std": 4.0},
    "FR-01": {"name": "Fuel Flow Rate",            "unit": "kg/s", "nominal": 5.0,  "noise_std": 0.08},
    "FR-02": {"name": "LOX Flow Rate",             "unit": "kg/s", "nominal": 12.0, "noise_std": 0.15},
    "ST-01": {"name": "Turbopump Speed",           "unit": "rpm", "nominal": 30000.0, "noise_std": 200.0},
    "VIB-01": {"name": "Turbopump Vibration",      "unit": "g",   "nominal": 2.0,  "noise_std": 0.25},
    "MR-01": {"name": "Mixture Ratio (O/F)",       "unit": "-",   "nominal": 2.4,  "noise_std": 0.04},
}

# Sensors used as the primary indicators during Layer 2A (DTW startup check).
# Startup shape matters most for these; the rest still get Layer 1 but
# aren't compared against golden-run startup shapes.
STARTUP_KEY_SENSORS = ["PT-01", "FR-01", "FR-02", "ST-01"]

SENSOR_IDS = list(SENSOR_CONFIGS.keys())


def layer1_kwargs_for(sensor_id: str) -> dict:
    """
    Maps a sensor's placeholder nominal/noise into SensorBaseline
    constructor kwargs (see layer1_baseline.py). min_std is set to roughly
    half the assumed noise floor — replace once real noise is known.
    """
    cfg = SENSOR_CONFIGS[sensor_id]
    return {
        "window_size": 50,
        "min_samples": 20,
        "bootstrap_min": 5,
        "z_threshold": 3.0,
        "ewma_alpha": 0.2,
        "ewma_threshold": 3.0,
        "min_std": max(cfg["noise_std"] * 0.3, 1e-6),
        "warmup_threshold_multiplier": 2.0,
    }
