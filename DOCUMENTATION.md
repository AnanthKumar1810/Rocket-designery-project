# FDIR Pipeline — Documentation for Review

This covers what each file does, the algorithm/math behind it, the design
decisions made, and what to look at first if you want to change something.
Read alongside the actual `.py` files — line references point you there.

---

## 1. Architecture overview

```
Sensors (13, all at once)
    |
Layer 1: Z-score + EWMA        <- runs every timestep, all sensors
    |
Layer 2A: DTW (startup only)   OR   Layer 2B: Autoencoder (steady-state only)
    |
Layer 3: Random Forest          <- only runs if 1 or 2 flagged something
    |
Layer 4: Abort FSM              <- only layer that isn't ML; makes the final call
```

**File → Layer map:**

| File | Layer | Depends on |
|---|---|---|
| `sensors_config.py` | — (shared config) | nothing |
| `layer1_baseline.py` | 1 | nothing |
| `layer2a_dtw.py` | 2A | nothing |
| `layer2b_autoencoder.py` | 2B | numpy, sklearn |
| `layer3_classifier.py` | 3 | sklearn |
| `layer4_fsm.py` | 4 | nothing |
| `synthetic_data.py` | (test data) | `sensors_config.py` |
| `train_layer3.py` | (test data) | `layer1_baseline.py`, `synthetic_data.py` |
| `pipeline.py` | (wiring) | all of the above |
| `run_full_demo.py` | (entry point) | `pipeline.py` |

---

## 2. `sensors_config.py` — shared configuration

**What it is:** a dict, `SENSOR_CONFIGS`, with one entry per sensor:
`{"nominal": ..., "noise_std": ...}`. Everything else in the pipeline reads
from this — there's no hardcoded sensor data anywhere else.

**Why 13 sensors, not 21:** 5 are excluded on purpose (see the file's
docstring) — `THRUST/ALT/VEL/MASS/DRAG` change by design over a flight
(not "stationary," so a fixed baseline is the wrong tool), `VE-01/VE-02`
are discrete valve states (not continuous noisy signals), and `TIME` isn't
a sensor.

**To change:** edit the numbers in `SENSOR_CONFIGS` directly. Nothing
downstream needs touching — this is the single source of truth. This is
the #1 thing to replace once your team has real sensor data.

---

## 3. `layer1_baseline.py` — Z-score + EWMA

**The math:**
- Z-score: `z = (x - mean) / std`, computed from a rolling window (last 50
  samples). Flags a spike if `|z| > 3` (configurable via `z_threshold`).
- EWMA: `ewma_t = alpha*x_t + (1-alpha)*ewma_(t-1)`, a smoothed running
  average. Flagged if it drifts outside a statistically-derived control
  limit: `limit = ewma_threshold * std * sqrt(alpha/(2-alpha) * (1-(1-alpha)^(2n)))`.
  This is the standard closed-form variance of an EWMA statistic — not an
  approximation.

**Why both checks exist:** Z-score catches sudden spikes; EWMA catches
slow drift that no single sample looks extreme enough to trip on its own
(e.g. injector clogging building up over seconds).

**Three bugs found and fixed here** (worth knowing if you're reviewing this
file specifically):
1. `ewma_threshold` used to be accepted but never used (dead parameter) —
   now it's the one parameter controlling EWMA sensitivity.
2. A perfectly flat sensor window (std=0) used to permanently lock the
   detector into flagging everything forever. Fixed with `min_std`, a
   noise floor — **you must set this per sensor to roughly its real noise
   level**, or the fix doesn't help in practice (see `sensors_config.py`'s
   `layer1_kwargs_for()`, which currently sets it to 30% of the
   placeholder `noise_std`).
3. A fault occurring in the first ~20 samples used to get permanently
   baked into "normal" (warm-up had no rejection logic at all). Fixed —
   outlier rejection now starts at sample 3 (`bootstrap_min`), with a
   loosened threshold (`warmup_threshold_multiplier`) since early
   estimates are noisier.

**To change:** thresholds live in `sensors_config.py`'s
`layer1_kwargs_for()`, not in this file — tune there. If you want
different sensitivity per sensor type (pressure vs. vibration), that
function is the place to branch on sensor ID.

**Known false-alarm rate:** at 3σ, expect ~1 false Z-score flag per ~370
samples, per sensor, by pure chance. Across 13 sensors this adds up —
that's why you'll see occasional `ANOMALY_WATCH` blips in the demo that
recover on their own. This is statistics, not a bug.

---

## 4. `layer2a_dtw.py` — DTW startup detection

**The math:** classic dynamic time warping — `dtw_distance(a, b)` builds a
cost matrix where each cell is the minimum cumulative cost of aligning
prefixes of the two sequences, allowing the time axis to stretch/compress.
Standard O(n×m) dynamic program (see `dtw_distance()`, ~15 lines).

**Threshold — self-calibrating, not hand-picked:** `StartupDTWDetector`
computes DTW distance between every pair of your "golden run" library, and
sets the anomaly threshold to `mean + k*std` of those pairwise distances.
A live startup has to look *more different* from every golden run than
healthy runs look from each other. `k_threshold` (default 3.0) controls
how strict this is.

**To change:** you need real golden startup sequences eventually — right
now `synthetic_data.py`'s `generate_golden_runs()` fakes them with a ramp
+ timing jitter. `STARTUP_KEY_SENSORS` in `sensors_config.py` controls
which sensors get this check (currently PT-01, FR-01, FR-02, ST-01).

---

## 5. `layer2b_autoencoder.py` — steady-state autoencoder

**The approach:** a small neural net (sklearn `MLPRegressor`, one hidden
layer, `tanh` activation) trained to reconstruct its own input — i.e.
input = target. Trained ONLY on confirmed-normal steady-state data. At
runtime, reconstruction error (`mean squared error` between input and
output) is compared against a threshold.

**Why sklearn instead of hand-written backprop:** given the "no bugs"
requirement, reusing tested library gradient descent is safer than
reimplementing it. This is a deliberate trade — if you want to see the
backprop math explicitly (e.g. for a report), I can write a manual numpy
version separately, but it carries more bug risk.

**Threshold:** same self-calibration philosophy as Layer 2A — set from
the training set's own reconstruction-error distribution
(`mean + k_threshold * std`), not a hand-picked number.

**To change:** `hidden_size` (currently 6) controls how much the
autoencoder compresses — smaller = more sensitive to small deviations but
more false positives; `k_threshold` controls strictness directly.
Training data comes from `synthetic_data.py`'s
`generate_steady_state_samples()` — swap for real nominal flight-sim logs
once available; **nothing else changes.**

---

## 6. `layer3_classifier.py` — fault classification

**The approach:** `RandomForestClassifier` (sklearn, 200 trees, max depth
6). Input feature vector = the Z-score of all 13 sensors at the moment an
anomaly was flagged. Output = predicted fault type + confidence
(probability of the top class).

**Why Z-scores as features, not raw values:** raw sensor values live on
totally different scales (pressure in bar vs. RPM in thousands) — Z-scores
normalize everything to "how many standard deviations from normal," which
is what actually makes different faults' *correlation patterns* across
sensors comparable and learnable.

**Training data:** `train_layer3.py` generates this by running many
synthetic flights per fault type, feeding each through Layer 1, and
recording the Z-score vector at every flagged timestep after the fault
starts (capped at 10 samples per run to keep classes balanced).

**Measured accuracy: 78% on held-out synthetic data.** `sensor_dropout`
specifically underperforms (56% recall) — it zeroes a randomly-different
sensor each training run, so the pattern is "some one feature is extreme,"
which is a harder generalization than the other faults' fixed sensor
combinations. If you want to improve this: increase `max_depth`, add an
explicit "max absolute Z-score" feature, or generate more dropout
examples relative to other classes.

**To change:** fault signatures (which sensors move, by how much) live in
`synthetic_data.py`'s `apply_fault()` — this is the biggest placeholder in
the whole pipeline. `layer4_fsm.py`'s `critical_fault_types` set needs to
match whatever label strings you use here.

---

## 7. `layer4_fsm.py` — Abort FSM

**Not machine learning — a plain deterministic state machine.** States:
`GO → NOMINAL → ANOMALY_WATCH → ABORT`. `ABORT` is terminal (checked first
in `process()`, returns immediately, no way back).

**Four rules govern `ANOMALY_WATCH`'s transitions**, checked in this
order (see `process()`, the `ANOMALY_WATCH` block):
1. **Confident critical fault** → immediate abort (`fault_confidence >= 0.85`
   for a fault type in `critical_fault_types`).
2. **Multi-sensor correlation** → immediate abort if `>=3` sensors are
   anomalous simultaneously.
3. **Persistence timeout** → abort if the anomaly hasn't resolved after
   `max_watch_duration` (15) samples, even without a confident classification.
4. **Recovery** → back to `NOMINAL` after `recovery_normal_count` (default
   8-10) consecutive clean samples.

**One bug found and fixed here:** a severe anomaly arriving while in
`NOMINAL` used to transition to `ANOMALY_WATCH` but wait an extra tick
before rules 1-3 could fire — meaning an instantly-severe event (e.g. 3
sensors going bad at once) took one tick longer to abort than it should
have. Fixed by letting the state fall through to evaluate `ANOMALY_WATCH`
rules in the same timestep it enters that state.

**Known limitation, found in testing, not a bug:** rule 2 (multi-sensor)
can't distinguish 3 genuinely-correlated sensors from 1 real fault + 2
coincidental background false-alarms. In one test run, exactly this
happened — the abort was still arguably correct (something real was
wrong), but the *reason* logged wasn't the full picture.

**To change:** every threshold here is a judgment call, not derived from
data — `critical_fault_types`, `fault_confidence_abort_threshold`,
`max_watch_duration`, `multi_sensor_abort_count`, `recovery_normal_count`
are all constructor arguments to `AbortFSM`, set in `run_full_demo.py`'s
`fsm_kwargs`. This is the layer most worth discussing with your team,
since it encodes actual safety philosophy, not statistics.

---

## 8. `pipeline.py` and `run_full_demo.py` — wiring

`pipeline.py`'s `FDIRPipeline` class holds one instance of each layer and
exposes two methods: `run_startup_step()` (uses Layer 2A) and
`run_steady_state_step()` (uses Layer 2B). Both always run Layer 1, and
both call Layer 3 only when Layer 1 or Layer 2 flagged something, then
always call Layer 4.

`run_full_demo.py` is the script you actually run — it builds fake golden
runs / training data, constructs the pipeline, simulates a startup phase
then a steady-state phase with an optional injected fault, and prints
every FSM state change as it happens.

**To change:** if you want a different flight profile (different burn
time, sampling rate, fault timing), the constants at the top of
`run_full_demo.py` (`STARTUP_POINTS`, `STEADY_SAMPLES`, `FAULT_START`) are
the place to start.

---

## 9. Suggested review order

If you're going through this to make changes, this order tends to surface
what depends on what:

1. `sensors_config.py` — smallest, no logic, easiest to sanity-check first
2. `layer4_fsm.py` — pure rules, no ML, no data dependency, easiest to
   reason about in isolation
3. `layer1_baseline.py` — the math is fully worked out in this doc above;
   cross-check against the code
4. `synthetic_data.py` — understand what's being faked before judging any
   layer's test results
5. `layer2a_dtw.py`, `layer2b_autoencoder.py`, `layer3_classifier.py` — the
   three "learned/calibrated" layers
6. `train_layer3.py`, `pipeline.py`, `run_full_demo.py` — the wiring, once
   you trust each individual piece
