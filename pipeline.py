"""
pipeline.py

Wires Layers 1-4 together into one end-to-end FDIR pipeline running across
all 13 sensors simultaneously, matching the charter's flow:

    Sensors -> Layer 1 (all sensors, every tick)
            -> Layer 2A (DTW, during startup) OR Layer 2B (autoencoder, during steady-state)
            -> Layer 3 (fault classification, only when 1/2 flags something)
            -> Layer 4 (Abort FSM, final decision)

"Parallel across sensors" here means: at every timestep, Layer 1 processes
all 13 sensor readings in a single MultiSensorBaseline.update() call — no
sensor's detector waits on another's to finish. It is not OS-level
multiprocessing (that would add real complexity/bug surface for no benefit
at this data rate); say so explicitly if you actually need it for a much
higher sample rate later.
"""

from __future__ import annotations

from dataclasses import dataclass

from sensors_config import SENSOR_IDS, STARTUP_KEY_SENSORS, layer1_kwargs_for
from layer1_baseline import MultiSensorBaseline, Status as L1Status
from layer2a_dtw import MultiSensorStartupDTW
from layer2b_autoencoder import SteadyStateAutoencoder
from layer3_classifier import FaultClassifier
from layer4_fsm import AbortFSM, AdvisoryInput, FSMState


@dataclass
class PipelineStepLog:
    timestep: int
    phase: str
    anomalous_sensors: list[str]
    dtw_anomaly: bool
    ae_anomaly: bool
    predicted_fault: str | None
    fault_confidence: float
    fsm_state: FSMState


class FDIRPipeline:
    def __init__(
        self,
        golden_runs_by_sensor: dict[str, list[list[float]]],
        autoencoder_training_data: list[dict[str, float]],
        classifier_X_train: list[list[float]],
        classifier_y_train: list[str],
        fsm_kwargs: dict | None = None,
    ):
        self.layer1 = MultiSensorBaseline({sid: layer1_kwargs_for(sid) for sid in SENSOR_IDS})
        self.layer2a = MultiSensorStartupDTW(golden_runs_by_sensor)
        self.layer2b = SteadyStateAutoencoder(SENSOR_IDS)
        self.layer2b.fit(autoencoder_training_data)
        self.layer3 = FaultClassifier(SENSOR_IDS)
        self.layer3.fit(classifier_X_train, classifier_y_train)
        self.fsm = AbortFSM(**(fsm_kwargs or {}))

        self._startup_buffers: dict[str, list[float]] = {sid: [] for sid in STARTUP_KEY_SENSORS}
        self.log: list[PipelineStepLog] = []

    def run_startup_step(self, t: int, readings: dict[str, float], startup_complete: bool) -> PipelineStepLog:
        """Call this during the startup/transient phase (before steady-state)."""
        l1_results = self.layer1.update(readings)
        anomalous = self.layer1.anomalous_sensors(l1_results)

        for sid in STARTUP_KEY_SENSORS:
            self._startup_buffers[sid].append(readings[sid])

        dtw_anomaly = False
        if startup_complete:
            dtw_results = self.layer2a.evaluate(self._startup_buffers)
            dtw_anomaly = any(r.is_anomaly for r in dtw_results.values())

        predicted_fault, confidence = None, 0.0
        if anomalous or dtw_anomaly:
            z_vector = {sid: l1_results[sid].z_score if sid in l1_results else 0.0 for sid in SENSOR_IDS}
            cls_result = self.layer3.predict(z_vector)
            predicted_fault, confidence = cls_result.predicted_fault, cls_result.confidence

        advisory = AdvisoryInput(
            timestep=t, anomalous_sensors=anomalous, dtw_anomaly=dtw_anomaly,
            autoencoder_anomaly=False, predicted_fault=predicted_fault,
            fault_confidence=confidence, startup_complete=startup_complete,
        )
        fsm_state = self.fsm.process(advisory)

        entry = PipelineStepLog(t, "STARTUP", anomalous, dtw_anomaly, False,
                                 predicted_fault, confidence, fsm_state)
        self.log.append(entry)
        return entry

    def run_steady_state_step(self, t: int, readings: dict[str, float]) -> PipelineStepLog:
        """Call this during steady-state operation (after startup completes)."""
        l1_results = self.layer1.update(readings)
        anomalous = self.layer1.anomalous_sensors(l1_results)

        ae_result = self.layer2b.update(readings)

        predicted_fault, confidence = None, 0.0
        if anomalous or ae_result.is_anomaly:
            z_vector = {sid: l1_results[sid].z_score for sid in SENSOR_IDS}
            cls_result = self.layer3.predict(z_vector)
            predicted_fault, confidence = cls_result.predicted_fault, cls_result.confidence

        advisory = AdvisoryInput(
            timestep=t, anomalous_sensors=anomalous, dtw_anomaly=False,
            autoencoder_anomaly=ae_result.is_anomaly, predicted_fault=predicted_fault,
            fault_confidence=confidence, startup_complete=True,
        )
        fsm_state = self.fsm.process(advisory)

        entry = PipelineStepLog(t, "STEADY_STATE", anomalous, False, ae_result.is_anomaly,
                                 predicted_fault, confidence, fsm_state)
        self.log.append(entry)
        return entry
