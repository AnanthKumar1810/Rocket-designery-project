"""
layer4_fsm.py

Layer 4 of the FDIR architecture: the Abort Finite State Machine.
NOT ML-based, by design — no AI layer has direct control authority.
Receives advisory flags from Layers 1-3 and makes the final GO/ABORT
decision using predefined, deterministic safety rules.

States: GO -> NOMINAL -> ANOMALY_WATCH -> ABORT
  GO:             pre-launch / engine start-up in progress, not yet
                   confirmed nominal.
  NOMINAL:        everything within acceptable limits.
  ANOMALY_WATCH:  something flagged; monitoring more closely, not yet
                   aborting.
  ABORT:          terminal. Safety conditions were met.

ABORT is a one-way door: once entered, the FSM does not leave it. Every
other transition is reversible (ANOMALY_WATCH can return to NOMINAL if the
anomaly clears).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class FSMState(str, Enum):
    GO = "GO"
    NOMINAL = "NOMINAL"
    ANOMALY_WATCH = "ANOMALY_WATCH"
    ABORT = "ABORT"


@dataclass
class AdvisoryInput:
    """One timestep's worth of advisory information from Layers 1-3."""
    timestep: int
    anomalous_sensors: list[str] = field(default_factory=list)   # from Layer 1
    dtw_anomaly: bool = False                                     # from Layer 2A
    autoencoder_anomaly: bool = False                             # from Layer 2B
    predicted_fault: str | None = None                            # from Layer 3
    fault_confidence: float = 0.0                                 # from Layer 3
    startup_complete: bool = False                                # phase signal

    @property
    def any_anomaly(self) -> bool:
        return bool(self.anomalous_sensors) or self.dtw_anomaly or self.autoencoder_anomaly


@dataclass
class FSMEvent:
    timestep: int
    old_state: FSMState
    new_state: FSMState
    reason: str

    def __repr__(self) -> str:
        return f"[t={self.timestep:>5}] {self.old_state.value} -> {self.new_state.value} ({self.reason})"


class AbortFSM:
    def __init__(
        self,
        critical_fault_types: set[str] | None = None,
        fault_confidence_abort_threshold: float = 0.85,
        max_watch_duration: int = 15,
        multi_sensor_abort_count: int = 3,
        recovery_normal_count: int = 10,
    ):
        """
        critical_fault_types:  fault labels (from Layer 3) that trigger an
            immediate abort at high confidence, regardless of how long the
            anomaly has been watched — e.g. cavitation, sensor dropout on
            a safety-critical sensor. *** Placeholder set below — this is
            a judgment call your team needs to make, not something derived
            from data. ***
        fault_confidence_abort_threshold: Layer 3 confidence needed for a
            critical fault to trigger an immediate abort.
        max_watch_duration: consecutive samples spent in ANOMALY_WATCH
            before aborting anyway, even without a confident classification
            (covers persistent-but-unclassified anomalies).
        multi_sensor_abort_count: if this many sensors are anomalous
            SIMULTANEOUSLY, abort immediately — correlated multi-sensor
            anomalies are far less likely to be noise than one sensor
            drifting alone.
        recovery_normal_count: consecutive fully-normal samples needed
            while in ANOMALY_WATCH before returning to NOMINAL.
        """
        self.critical_fault_types = critical_fault_types or {
            "cavitation", "sensor_dropout", "turbopump_vibration_fault",
        }
        self.fault_confidence_abort_threshold = fault_confidence_abort_threshold
        self.max_watch_duration = max_watch_duration
        self.multi_sensor_abort_count = multi_sensor_abort_count
        self.recovery_normal_count = recovery_normal_count

        self.state = FSMState.GO
        self._watch_duration = 0
        self._recovery_streak = 0
        self.history: list[FSMEvent] = []

    def _transition(self, timestep: int, new_state: FSMState, reason: str) -> None:
        if new_state != self.state:
            self.history.append(FSMEvent(timestep, self.state, new_state, reason))
            self.state = new_state

    def process(self, advisory: AdvisoryInput) -> FSMState:
        if self.state == FSMState.ABORT:
            return self.state  # terminal — no way back

        # --- GO: waiting for startup to complete cleanly ---
        if self.state == FSMState.GO:
            if advisory.any_anomaly and advisory.dtw_anomaly:
                # an anomalous startup shape is serious enough to watch
                # immediately rather than wait for startup to "complete"
                self._transition(advisory.timestep, FSMState.ANOMALY_WATCH,
                                  "anomalous startup shape (DTW) during GO")
                self._watch_duration = 0  # Rule 3 below increments it to 1 for this tick
                # fall through to ANOMALY_WATCH rules below so a severe
                # startup anomaly can abort in this same tick, not the next
            elif advisory.startup_complete:
                self._transition(advisory.timestep, FSMState.NOMINAL, "startup completed cleanly")
                return self.state
            else:
                return self.state

        # --- NOMINAL: everything normal, watching for the first flag ---
        elif self.state == FSMState.NOMINAL:
            if advisory.any_anomaly:
                self._transition(advisory.timestep, FSMState.ANOMALY_WATCH,
                                  f"anomaly flagged (sensors={advisory.anomalous_sensors}, "
                                  f"dtw={advisory.dtw_anomaly}, ae={advisory.autoencoder_anomaly})")
                self._watch_duration = 0  # Rule 3 below increments it to 1 for this tick
                self._recovery_streak = 0
                # fall through to ANOMALY_WATCH rules below — a severe
                # anomaly (e.g. 3+ sensors at once) shouldn't need to wait
                # a full extra tick before an immediate-abort rule applies
            else:
                return self.state

        # --- ANOMALY_WATCH: deciding whether this resolves or escalates ---
        if self.state == FSMState.ANOMALY_WATCH:
            # Rule 1: confident critical-fault classification -> immediate abort
            if (advisory.predicted_fault in self.critical_fault_types
                    and advisory.fault_confidence >= self.fault_confidence_abort_threshold):
                self._transition(advisory.timestep, FSMState.ABORT,
                                  f"critical fault '{advisory.predicted_fault}' "
                                  f"at {advisory.fault_confidence:.0%} confidence")
                return self.state

            # Rule 2: correlated multi-sensor anomaly -> immediate abort
            if len(advisory.anomalous_sensors) >= self.multi_sensor_abort_count:
                self._transition(advisory.timestep, FSMState.ABORT,
                                  f"{len(advisory.anomalous_sensors)} sensors anomalous "
                                  f"simultaneously ({advisory.anomalous_sensors})")
                return self.state

            # Rule 3: anomaly persisted too long without resolving -> abort
            if advisory.any_anomaly:
                self._watch_duration += 1
                self._recovery_streak = 0
                if self._watch_duration >= self.max_watch_duration:
                    self._transition(advisory.timestep, FSMState.ABORT,
                                      f"anomaly persisted {self._watch_duration} samples "
                                      f"without resolving or clearing classification")
                return self.state

            # Rule 4: things look normal again — count toward recovery
            self._recovery_streak += 1
            if self._recovery_streak >= self.recovery_normal_count:
                self._transition(advisory.timestep, FSMState.NOMINAL,
                                  f"{self._recovery_streak} consecutive normal samples — recovered")
                self._watch_duration = 0
            return self.state

        return self.state
