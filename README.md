# FDIR Pipeline — All 4 Layers, 13 Sensors

## Run it

```
pip install numpy scikit-learn --break-system-packages   # if not already installed
python run_full_demo.py cavitation
```

Other fault types: `chamber_pressure_drop`, `injector_clog`,
`turbopump_vibration_fault`, `cavitation`, `sensor_dropout`, `none` (clean
run, no fault — sanity check that it doesn't false-abort).

## Files

| File | What it is |
|---|---|
| `sensors_config.py` | The 13 sensors + **placeholder** nominal/noise values |
| `layer1_baseline.py` | Z-score + EWMA, bug-fixed, multi-sensor |
| `layer2a_dtw.py` | DTW startup-shape check, self-calibrating threshold |
| `layer2b_autoencoder.py` | Steady-state autoencoder (sklearn MLPRegressor) |
| `layer3_classifier.py` | Random Forest fault classifier |
| `layer4_fsm.py` | Abort FSM — the only non-ML, deterministic layer |
| `synthetic_data.py` | Generates fake flight data + 5 fault signatures |
| `train_layer3.py` | Builds Layer 3's training set from synthetic runs |
| `pipeline.py` | Wires Layers 1-4 together |
| `run_full_demo.py` | Runs one full flight end-to-end and prints the FSM's decisions |

## What's actually real vs. placeholder

**Real (structurally correct, tested):** every layer's logic — Z-score/EWMA
math, DTW alignment, autoencoder reconstruction error, Random Forest
classification, and the FSM's state transitions. All individually
unit-tested (see conversation history) before being wired together.

**Placeholder (invented for structural completeness only):**
- Every sensor's nominal value and noise level (`sensors_config.py`)
- Every fault's signature — which sensors move, by how much, how fast
  (`synthetic_data.py`)
- The FSM's `critical_fault_types` set and thresholds (`layer4_fsm.py`)

None of this came from your team's engine model, Dr. Panem's data, or a
real synthetic fault-injection pipeline. Swap the numbers in
`sensors_config.py` and `synthetic_data.py` once real ones exist — no
other file needs to change.

## Known limitations (found through testing, not swept under the rug)

1. **Layer 3 accuracy is ~78%** on held-out synthetic data.
   `sensor_dropout` specifically has low recall (56%) because it affects a
   randomly-different single sensor each training run, which is a harder
   pattern for a shallow forest to generalize than the other faults' fixed
   sensor combinations.
2. **The multi-sensor abort rule (Layer 4) can't tell correlated faults
   from coincidental noise.** In testing, a real 1-sensor dropout plus two
   unrelated background false-alarms combined to hit the "3 sensors at
   once" abort threshold. The rule still worked as designed, but it's
   worth knowing the trigger isn't always a truly correlated fault.
3. **Background false-alarm rate is real and expected**, not a bug — at a
   3σ threshold across 13 sensors over ~100 samples, you'll see occasional
   `ANOMALY_WATCH` blips that recover on their own. This is inherent to
   the statistics, not something to "fix" without raising the threshold
   (which trades away real-fault sensitivity).
4. **`min_std` (Layer 1) and the classifier's synthetic training data are
   only as good as the placeholder numbers feeding them.** Retune both
   once real sensor noise floors are known.
