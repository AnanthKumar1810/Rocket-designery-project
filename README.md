# FDIR Pipeline — Fault Detection, Isolation & Recovery for a Liquid Rocket Engine

## Review the project

Start with the [simulation documentation](DOCUMENTATION.md) for the study’s scope and assumptions. Review the documented difference between a model prediction and a final simulated state before interpreting the results. The project uses synthetic inputs.

A 4-layer, 13-sensor Fault Detection, Isolation, and Recovery (FDIR) system for
monitoring a liquid rocket engine from startup through steady-state burn, and
deciding — deterministically — whether to **GO** or **ABORT**.

The system is built as a **funnel**: cheap, always-on statistics run on every
sensor every tick (Layer 1); shape- and pattern-based ML runs only where it's
needed (Layer 2A during startup, Layer 2B during steady-state); a classifier
names the fault only once something has already been flagged (Layer 3); and a
plain, non-ML state machine makes the final safety call (Layer 4). No neural
network or classifier ever has direct authority to abort — only the FSM does.

```
13 sensor readings, every timestep
        │
        ▼
┌─────────────────────────────────────────────┐
│ LAYER 1 — Statistical Baseline (Z-score+EWMA)│  every sensor, every tick
└─────────────────────────────────────────────┘
        │ flags an anomaly?
        ▼
┌───────────────────┐   OR   ┌───────────────────────────┐
│ LAYER 2A — DTW     │        │ LAYER 2B — Autoencoder     │
│ (startup phase)    │        │ (steady-state phase)       │
└───────────────────┘        └───────────────────────────┘
        │                               │
        └───────────────┬───────────────┘
                         ▼ (only if 1 or 2 flagged something)
              ┌─────────────────────────┐
              │ LAYER 3 — Random Forest │  "what kind of fault is this?"
              └─────────────────────────┘
                         │
                         ▼
              ┌─────────────────────────┐
              │ LAYER 4 — Abort FSM     │  "GO or ABORT?" (deterministic)
              └─────────────────────────┘
```

---

## ⚠️ What's real vs. placeholder — read this first

| Real (structurally correct, unit-tested) | Placeholder (invented for structural completeness) |
|---|---|
| Every layer's math and logic: Z-score/EWMA formulas, DTW alignment, autoencoder training/scoring, Random Forest classification, FSM state transitions | Every sensor's nominal value and noise level (`sensors_config.py`) |
| | Every fault's signature — which sensors move, by how much, how fast (`synthetic_data.py`) |
| | The FSM's `critical_fault_types` set and its numeric thresholds (`layer4_fsm.py`) |

None of the numbers came from a real engine model or real fault-injection
data. **Swap the numbers in `sensors_config.py` and `synthetic_data.py` once
real values exist — no other file needs to change**, because every layer
reads its parameters from those two files rather than hard-coding them.

---

## Run it

```bash
pip install numpy scikit-learn --break-system-packages   # if not already installed
python run_full_demo.py cavitation
```

Other fault types you can pass: `chamber_pressure_drop`, `injector_clog`,
`turbopump_vibration_fault`, `sensor_dropout`, or `none` (a clean run — a
sanity check that the pipeline does **not** false-abort when nothing is
actually wrong).

`run_full_demo.py` calls `synthetic_data.py` to generate a fake flight
(13 sensors × N timesteps, with the chosen fault injected at some point),
feeds every timestep through `pipeline.py`, and prints every FSM state
transition as it happens.

---

## File map

| File | Role |
|---|---|
| `sensors_config.py` | The 13 sensor IDs, their nominal values/noise (placeholder), and per-sensor Layer 1 tuning |
| `layer1_baseline.py` | **Layer 1** — Z-score + EWMA statistical anomaly detector, one instance per sensor |
| `layer2a_dtw.py` | **Layer 2A** — Dynamic Time Warping check for the engine startup transient |
| `layer2b_autoencoder.py` | **Layer 2B** — Autoencoder (sklearn `MLPRegressor`) for steady-state drift |
| `layer3_classifier.py` | **Layer 3** — Random Forest that names the fault once one is suspected |
| `layer4_fsm.py` | **Layer 4** — the Abort Finite State Machine (deterministic, non-ML) |
| `pipeline.py` | Wires Layers 1→2→3→4 together per timestep |
| `synthetic_data.py` | Generates fake flight data and 5 injectable fault signatures |
| `train_layer3.py` | Builds Layer 3's training set by running synthetic faults through Layers 1–2 |
| `run_full_demo.py` | Runs one full simulated flight end-to-end and prints the FSM's decisions |

---

## Layer 1 — Statistical Baseline (Z-score + EWMA)

**File:** `layer1_baseline.py` · **Classes:** `SensorBaseline`, `MultiSensorBaseline`

### What problem it solves
This is the layer that runs on **every sensor, every single timestep**, with
no exceptions for flight phase. It answers one narrow question per sensor:
*"is this reading statistically weird compared to what this sensor has been
doing recently?"* It has no concept of what a fault looks like — it only
knows what "normal, recent history" looks like for each channel.

### The two independent statistical tests

**1. Z-score test — is this *single sample* an outlier?**

For each sensor, the class keeps a **sliding window** (a `deque` capped at
`window_size`, default 50 samples) of the most recent readings, plus running
sums (`_sum`, `_sumsq`) so the mean and variance can be recomputed in O(1)
per update instead of re-scanning the whole window:

```
mean = sum(window) / n
var  = (sumsq − n·mean²) / (n − 1)      # sample variance, Bessel-corrected
std  = sqrt(var)
z    = (value − mean) / max(std, min_std)
```

If `|z| > z_threshold` (default 3.0σ), the *instantaneous* reading is
flagged.

**2. EWMA test — is the *trend* drifting, even if no single sample is an
outlier?**

An Exponentially Weighted Moving Average is updated every tick regardless of
warm-up state:

```
ewma_t = α·value_t + (1 − α)·ewma_(t−1)      # α = ewma_alpha, default 0.2
```

A single noisy sample barely moves the EWMA, but a *sustained* shift in the
underlying signal (e.g. a slowly rising chamber pressure) will pull it away
from the historical mean over several ticks — catching drift that a
per-sample Z-score test is, by design, insensitive to.

To flag the EWMA, the code doesn't compare it to a fixed number — it derives
a proper **statistical control limit** for how much an EWMA of a stationary
random process *should* wander, using the standard EWMA control-chart
variance formula:

```
factor      = (α / (2 − α)) · (1 − (1 − α)^(2n))
sigma_ewma  = std_eff · sqrt(factor)
limit       = ewma_threshold · sigma_ewma
```

If `|ewma − mean| > limit`, the trend is flagged. Because `factor` grows with
`n` and asymptotes, this control limit is naturally narrower right after
startup and widens to its steady-state value as more samples accumulate —
exactly the behavior a real control chart wants.

### Combining the two tests
A single `update()` call can produce one of six statuses:
`NORMAL`, `ANOMALY_ZSCORE` (outlier only), `ANOMALY_EWMA` (drift only),
`ANOMALY_BOTH`, or one of two warm-up statuses. Z-score and EWMA are
deliberately kept as **separate, independently-computed flags** rather than
merged into one number, because they catch different failure shapes (spike
vs. drift) and downstream layers (Layer 3, Layer 4) use that distinction.

### Bugs this version fixes (and why they mattered)
The docstring at the top of the file records three specific defects that an
earlier version had, all fixed here:

1. **Zero-variance lockout** — if a sensor happens to read the exact same
   value for its whole window, `std = 0`, which would make *any* deviation
   register as an infinite Z-score (or divide-by-zero). Fixed with
   `_effective_std()`, which floors `std` at `min_std` (default `1e-6`).
2. **Warm-up contamination** — early in a sensor's life the window has very
   few samples, so its mean/std are unreliable; a genuinely anomalous early
   reading would otherwise get silently absorbed into the "normal" baseline.
   Fixed with two-stage warm-up: below `bootstrap_min` (5) samples, nothing
   is tested at all (`WARMING_UP`); between `bootstrap_min` and
   `min_samples` (20), tests still run but with a `warmup_threshold_multiplier`
   (2×) looser threshold, and anything that fails even *that* loose test is
   rejected from the window (`WARMUP_REJECTED`) instead of poisoning the
   baseline.
3. **Dead parameter removed** — an unused `ewma_threshold` parameter from a
   prior version that had no effect on behavior was removed to avoid a
   config knob that silently did nothing.

### Why "parallel across sensors" matters
`MultiSensorBaseline.update()` takes a dict of *all 13 sensors' readings for
one timestep* and calls each sensor's independent `SensorBaseline.update()`.
Critically, no sensor's detector depends on another sensor's result — sensor
B's Z-score doesn't need sensor A to finish first. This is what the project
calls "parallel across sensors": logically independent per-channel state
machines evaluated together each tick, not OS-level multiprocessing (which
the code deliberately avoids — see Layer 1↔Pipeline note below — because it
would add complexity for no benefit at this sample rate).

---

## Layer 2A — DTW Startup Detector

**File:** `layer2a_dtw.py` · **Classes:** `StartupDTWDetector`, `MultiSensorStartupDTW`

### What problem it solves
Layer 1 evaluates one sample at a time and has no notion of *shape over
time*. But an engine startup transient (ignition, chamber pressure ramp-up,
turbopump spin-up) is inherently a **time-series pattern**: what matters is
not just the values, but the *shape* of the curve — and healthy startups
don't all take exactly the same amount of time, so simple point-by-point
comparison would flag perfectly healthy runs just for being a few ticks
faster or slower than a reference. Layer 2A exists specifically to check
"does this startup *shape* match a healthy one," tolerating that kind of
timing jitter.

### The algorithm: Dynamic Time Warping

`dtw_distance(a, b)` implements the classic DTW dynamic program:

```
cost[i][j] = |a[i-1] - b[j-1]| + min(cost[i-1][j], cost[i][j-1], cost[i-1][j-1])
```

This finds the lowest-cost way to **stretch and compress the time axis** of
one sequence to align it with another, so that a startup which is otherwise
identical but takes 5% longer scores as *close*, not *different*. The result
is normalized by path length (`n + m`) so sequences of different lengths
remain comparable and a longer live sequence isn't penalized just for having
more samples.

### Self-calibrating threshold
Rather than hand-picking a distance cutoff (an arbitrary number an engineer
would have to guess), `StartupDTWDetector` calibrates its own threshold from
data: it requires **at least 2 "golden" (confirmed-healthy) startup runs**,
computes every pairwise DTW distance *between* those golden runs, and takes:

```
threshold = mean(pairwise_distances) + max(k · std(pairwise_distances), 0.05 · mean, 1e-6)
```

In words: *"a live startup must look more different from every golden run
than healthy golden runs naturally look from each other, by a safety
margin `k` (default 3σ), before it's flagged."* This means the threshold
automatically reflects however much natural run-to-run variation your
specific engine actually has — a noisier sensor gets a naturally looser
threshold, a very repeatable one gets a tighter threshold, without anyone
tuning it by hand. The `max(..., 0.05·mean, 1e-6)` floor exists for the same
reason as Layer 1's `min_std`: if the golden runs happen to be near-identical
(std ≈ 0), the threshold shouldn't collapse to exactly 0 and start flagging
every run.

### Evaluation
`evaluate(live_sequence)` computes the DTW distance from the live sequence to
*every* golden run and takes the **minimum** — i.e., "how close is this to
the single most similar healthy run I've ever seen?" — and flags an anomaly
if even that best match exceeds the threshold.

### Multi-sensor wrapper
`MultiSensorStartupDTW` holds one `StartupDTWDetector` per "startup-key"
sensor (defined in `sensors_config.py`) and evaluates all of them together
once the startup buffer is complete.

---

## Layer 2B — Steady-State Autoencoder

**File:** `layer2b_autoencoder.py` · **Class:** `SteadyStateAutoencoder`

### What problem it solves
Once the engine reaches steady-state, Layer 2A's job (checking a startup
*shape*) is no longer relevant — there's no more transient to compare. But a
slow, multi-sensor parameter drift (several sensors each shifting only
slightly, in a way no single sensor's Layer 1 Z-score/EWMA would individually
flag) can still indicate a developing problem. Layer 2B looks at **all 13
sensors together as one vector** and asks: *"does this whole operating point
still look like something I've seen during confirmed-healthy steady-state
operation?"*

### The algorithm: autoencoder via reconstruction error
An autoencoder is a model trained to reproduce its own input after passing
it through a narrower "bottleneck." If it was trained only on normal data, it
becomes good at reconstructing normal operating points and comparatively bad
at reconstructing anything unusual — so the **reconstruction error** (how far
the output is from the input) becomes an anomaly score.

Concretely:
1. **Vectorize**: `_vectorize()` turns a `{sensor_id: value}` reading into a
   fixed-order numeric vector, using `sensor_order` so training and live
   data always line up the same way.
2. **Scale**: a `StandardScaler` normalizes every sensor to zero mean/unit
   variance, so no single sensor (e.g. one measured in the thousands) can
   dominate the error just because of its raw units.
3. **Model**: `sklearn.neural_network.MLPRegressor` with one hidden layer of
   `hidden_size` (default 6) `tanh`-activated units — a bottleneck smaller
   than the 13-dimensional input — trained with `solver="adam"`,
   `early_stopping=True` to avoid overfitting, `max_iter=2000`. **The
   training target is the input itself** (`self.model.fit(X_scaled,
   X_scaled)`), which is what makes an off-the-shelf regressor behave as an
   autoencoder.
4. **Why sklearn instead of a hand-written network**: the file's own
   docstring explains this — reusing a mature, tested gradient-descent
   implementation is safer than hand-rolling backprop when the project's
   explicit goal is "no bugs."

### Self-calibrated threshold (same philosophy as Layer 2A)
After training, the model reconstructs its own training set and computes the
per-sample mean squared reconstruction error. The anomaly threshold is then:

```
threshold = mean(training_errors) + k_threshold · std(training_errors)
```

(`k_threshold` defaults to 4.0.) Exactly like Layer 2A's DTW threshold, this
is derived from the model's own behavior on known-good data rather than an
arbitrary constant — a lower-noise engine's autoencoder naturally learns a
tighter threshold, a noisier one a looser threshold.

### Per-sensor breakdown
`update()` returns not just the total error but `per_sensor_error` — the
squared reconstruction error contributed by *each* sensor individually. This
doesn't feed the abort decision directly, but is there for diagnosing *which*
sensors are driving an autoencoder flag when someone is inspecting a log.

---

## Layer 3 — Random Forest Fault Classifier

**File:** `layer3_classifier.py` · **Class:** `FaultClassifier`

### What problem it solves
Layers 1 and 2 only answer *"is something wrong?"* — they carry no notion of
*which* fault it is. Layer 3 only ever runs **after** Layer 1 or Layer 2 has
already raised a flag; it never runs on its own, and it never decides GO/NO-GO
by itself. Its only job is: *given that something is already suspected,
what kind of fault does this pattern most resemble?*

### Feature vector
Each classification is made from one feature vector per timestep, made up
of (see `train_layer3.py` / `pipeline.py` for how it's assembled):
- **Per-sensor Z-scores from Layer 1** (13 numbers — how far each sensor
  currently sits from its own baseline)
- (Conceptually also) reconstruction error from Layer 2B and DTW distance
  from Layer 2A when available — the docstring notes 0 is used for DTW when
  not in the startup phase, since that check simply doesn't apply then.

This is a natural feature set because it's exactly the same evidence a
human engineer reading the telemetry would look at — *which* sensors moved,
and by how much, all at once — rather than raw sensor values, which would
force the model to relearn the plant's baseline noise instead of focusing on
the pattern of deviation.

### The algorithm: Random Forest
`sklearn.ensemble.RandomForestClassifier` with `n_estimators=200`,
`max_depth=6` (capped depth — keeps individual trees simple, which reduces
overfitting risk given the training set is synthetic), and
`class_weight="balanced"` (so common fault types don't dominate training at
the expense of rarer ones, e.g. `sensor_dropout` vs. more frequent faults).

A Random Forest was chosen over a neural classifier because: (a) it handles
a modest, mixed-scale tabular feature vector like this well out of the box,
(b) it naturally produces per-class probabilities via `predict_proba`, which
Layer 4 needs as a *confidence*, not just a label, and (c) it's fast and
simple to retrain the moment real fault-signature data replaces the
synthetic placeholders.

### Output
`predict()` returns the single most likely fault label, its probability
(`confidence`), and the full probability distribution across every fault
class the model was trained on — Layer 4 uses both the label and the
confidence, not just the label, since a low-confidence guess should not
carry the same weight as a high-confidence one.

### ⚠️ Placeholder dependency
The classifier's *architecture* doesn't need to change when real data
arrives — only its training data (`synthetic_data.py`'s fault signatures)
does. This is a deliberate design choice so the ML architecture survives the
transition from synthetic to real fault data unchanged.

---

## Layer 4 — Abort Finite State Machine

**File:** `layer4_fsm.py` · **Class:** `AbortFSM`

### What problem it solves
Every layer above this one is either statistical or ML-based, and none of
them has (or should have) the authority to trigger an abort directly. Layer
4 is **not ML-based, by design**: it is a small, fully deterministic,
hand-specified state machine that converts advisory input from Layers 1–3
into the final GO/ABORT call using fixed rules anyone can read, audit, and
reason about without needing to trust a model's internals.

### States and the abort door

```
GO ──(startup completes cleanly)──► NOMINAL ──(anomaly flagged)──► ANOMALY_WATCH ──► ABORT
 │                                                                        │  ▲
 └────(anomalous DTW shape during startup)─────────────────────────────►┘  │
                                                                             │
                                        (enough consecutive normal samples)─┘
                                        (back to NOMINAL)
```

- **GO** — pre-launch / startup in progress, not yet confirmed healthy.
- **NOMINAL** — everything within limits.
- **ANOMALY_WATCH** — something has been flagged; the FSM is watching more
  closely but has not yet decided to abort.
- **ABORT** — terminal. Once entered, `process()` immediately returns
  `ABORT` forever after — **there is no transition out of ABORT**, on
  purpose. Every other transition is reversible (an `ANOMALY_WATCH` can
  return to `NOMINAL` if the anomaly clears).

### The four rules evaluated inside `ANOMALY_WATCH`
Once in `ANOMALY_WATCH`, every new timestep's `AdvisoryInput` (which carries
Layer 1's anomalous sensor list, Layer 2A/2B's boolean flags, and Layer 3's
predicted fault + confidence) is checked against four rules, **in this
order**:

1. **Confident critical-fault classification → immediate abort.**
   If Layer 3's predicted fault is in `critical_fault_types` (placeholder
   default: `{"cavitation", "sensor_dropout", "turbopump_vibration_fault"}`)
   *and* its confidence is ≥ `fault_confidence_abort_threshold` (default
   0.85), abort immediately — a confidently-identified dangerous fault
   doesn't need to wait around.

2. **Correlated multi-sensor anomaly → immediate abort.**
   If `multi_sensor_abort_count` (default 3) or more sensors are anomalous
   **simultaneously**, abort immediately, independent of what Layer 3 thinks
   the fault is. The reasoning (from the code's own comments): several
   sensors moving together at once is far less likely to be coincidental
   noise than a single sensor drifting alone, so this rule catches severe,
   correlated failures even before/without a confident classification.

3. **Anomaly persisted too long without resolving → abort anyway.**
   A running `_watch_duration` counter increments every tick the anomaly
   continues; if it reaches `max_watch_duration` (default 15 samples)
   without either clearing or triggering rules 1–2, the FSM aborts. This
   exists to cover a genuinely anomalous but never-confidently-classified
   situation — silence from Layer 3 is not itself grounds to stay `GO`
   forever.

4. **Things look normal again → count toward recovery.**
   If none of 1–3 fired this tick, a `_recovery_streak` counter increments;
   once it reaches `recovery_normal_count` (default 10 *consecutive* normal
   samples), the FSM transitions back to `NOMINAL` and both counters reset.
   Any single anomalous tick resets `_recovery_streak` back to 0 — recovery
   requires an unbroken run of normal samples, not just "mostly normal."

### Same-tick escalation (why `GO`/`NOMINAL` "fall through")
Notice in the state-transition code that when `GO` or `NOMINAL` first sees an
anomaly, it transitions to `ANOMALY_WATCH` and then **falls through into the
`ANOMALY_WATCH` rule block in the same call**, rather than waiting for the
next tick. This is deliberate: a sufficiently severe first anomaly (e.g. 3+
sensors going bad at once, or a confidently-classified critical fault right
at the start) should be able to trigger an immediate abort on the very tick
it's detected, instead of being forced to "wait a tick" purely because of how
the state machine happens to be organized internally.

### Everything here is a placeholder judgment call
The docstring is explicit that `critical_fault_types` and the numeric
thresholds (`fault_confidence_abort_threshold`, `max_watch_duration`,
`multi_sensor_abort_count`, `recovery_normal_count`) are **placeholders
representing a judgment call your team needs to make**, not something
derivable from data — unlike Layers 2A/2B's self-calibrated thresholds, there
is no statistical procedure that can tell you *how confident is confident
enough to abort a rocket*. That's a mission-risk decision for the people
responsible for the vehicle, and the FSM is built so those numbers are the
only things that need to change to reflect that decision.

---

## How `pipeline.py` wires everything together

`FDIRPipeline` builds and trains all 4 layers once at construction time
(fitting Layer 2B's autoencoder and Layer 3's classifier on the data it's
given), then exposes two per-timestep entry points matching the two flight
phases:

- **`run_startup_step(t, readings, startup_complete)`** — runs Layer 1 on
  all 13 sensors, buffers the startup-key sensors, and once
  `startup_complete` is true, runs Layer 2A (DTW) on the buffered sequence.
  If Layer 1 or Layer 2A flagged anything, it builds a Z-score feature
  vector and calls Layer 3, then always calls Layer 4 with everything
  gathered so far.
- **`run_steady_state_step(t, readings)`** — same idea, but runs Layer 2B
  (autoencoder) instead of Layer 2A, since there's no more startup shape to
  compare against.

Both methods build one `AdvisoryInput` per tick and hand it to
`self.fsm.process(advisory)` — Layer 4 is the single place either code path
converges on for the actual decision, and every step is logged to
`self.log` as a `PipelineStepLog` for later inspection (this is what
`run_full_demo.py` prints).

**A note on "parallel":** the docstring is explicit that "parallel across
sensors" refers to Layer 1 processing all 13 sensors' readings in one
`MultiSensorBaseline.update()` call with no sensor waiting on another — a
*logical* independence, not OS-level multiprocessing. Real multiprocessing
was deliberately left out: at this sample rate it would add real complexity
and bug surface for no measurable benefit, and the README/docstring says so
explicitly rather than leaving it as an unstated limitation.

---

## Known limitations (found through testing, documented rather than hidden)

1. **Layer 3 accuracy is ~78%** on held-out synthetic data. `sensor_dropout`
   specifically has low recall (56%) because — unlike the other faults,
   which affect a fixed combination of sensors — it affects a
   randomly-different single sensor on each training run, which is a
   harder pattern for a shallow forest to generalize.
2. **Layer 4's multi-sensor rule can't distinguish a correlated fault from
   coincidental noise.** In testing, one real single-sensor dropout plus two
   unrelated background false alarms combined to hit the "3 sensors at once"
   threshold. The rule fired exactly as designed — it's just worth knowing
   the trigger isn't always a genuinely correlated failure.
3. **Background false-alarm rate is expected, not a bug.** At a 3σ
   threshold across 13 sensors over ~100 samples, occasional
   `ANOMALY_WATCH` blips that self-resolve are an inherent statistical
   property of the threshold choice, not something to "fix" by raising it
   (which would trade away sensitivity to real faults).
4. **`min_std` (Layer 1) and the classifier's synthetic training data are
   only as good as the placeholder numbers feeding them.** Both should be
   retuned once real sensor noise floors are known.

---

## What to change when real data arrives

| Placeholder file | What to replace | What does *not* need to change |
|---|---|---|
| `sensors_config.py` | Nominal value / noise level per sensor | Layer 1's algorithm |
| `synthetic_data.py` | Fault signatures (which sensors move, how much, how fast) | Layer 3's Random Forest architecture |
| `layer4_fsm.py` | `critical_fault_types` set and its thresholds | The FSM's state-transition logic |

Every layer above already reads its parameters from these files rather than
hard-coding them, so swapping in real numbers is a data change, not a code
change.
