"""Adaptive terrain-to-gait locomotion controller for SCUTTLE v3.

Supports three evaluation modes from Paper §IV-B (Study 3):
  1. `fixed_tripod`: always commands the nominal paving tripod gait.
  2. `vision_imu`: uses Ground Sense terrain prediction + 1 s temporal hysteresis
     + IMU vibration check, falling back to the 5-down `wave` gait on uncertainty.
  3. `oracle`: selects the ideal preset from ground-truth terrain identity.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, Dict, Optional

from scuttle.simulation.gaits import GaitGenerator


TERRAIN_TO_GAIT: Dict[str, str] = {
    "paving": "tripod",
    "tile": "tripod_short",
    "grass": "tripod_high",
    "gravel": "ripple",
    "sand": "wave",
    "ice": "tripod_short",
    "rubber": "tripod",
    "unsure": "wave",
}


class ControllerMode(str, Enum):
    FIXED_TRIPOD = "fixed_tripod"
    VISION_IMU = "vision_imu"
    ORACLE = "oracle"


@dataclass
class ControllerStatus:
    active_gait: str
    predicted_terrain: str
    confidence: float
    imu_vibration_rms: float
    fallback_triggered: bool


class AdaptiveGaitController:
    """Closed-loop controller bridging terrain perception and gait generation."""

    def __init__(
        self,
        mode: ControllerMode = ControllerMode.VISION_IMU,
        vote_window_frames: int = 10,
        confidence_threshold: float = 0.55,
    ) -> None:
        self.mode = ControllerMode(mode)
        self.gait = GaitGenerator(initial_preset="tripod")
        self.vote_window_frames = vote_window_frames
        self.confidence_threshold = confidence_threshold
        self._terrain_history: Deque[str] = deque(maxlen=vote_window_frames)
        self._imu_z_history: Deque[float] = deque(maxlen=25)
        self.last_status = ControllerStatus(
            active_gait="tripod",
            predicted_terrain="paving",
            confidence=1.0,
            imu_vibration_rms=0.0,
            fallback_triggered=False,
        )

    def reset(self) -> None:
        self.gait.reset("tripod")
        self._terrain_history.clear()
        self._imu_z_history.clear()

    def update_perception(
        self,
        predicted_terrain: Optional[str] = None,
        confidence: float = 1.0,
        imu_accel_z: Optional[float] = None,
        oracle_terrain: Optional[str] = None,
    ) -> ControllerStatus:
        """Select gait preset according to `mode`, temporal hysteresis, and IMU gate."""
        if imu_accel_z is not None:
            self._imu_z_history.append(float(imu_accel_z))

        vib_rms = 0.0
        if len(self._imu_z_history) >= 5:
            mean_z = sum(self._imu_z_history) / len(self._imu_z_history)
            vib_rms = (
                sum((v - mean_z) ** 2 for v in self._imu_z_history) / len(self._imu_z_history)
            ) ** 0.5

        fallback = False
        if self.mode == ControllerMode.FIXED_TRIPOD:
            chosen = "tripod"
            terr = "paving"
            conf = 1.0
        elif self.mode == ControllerMode.ORACLE:
            terr = oracle_terrain or predicted_terrain or "paving"
            chosen = TERRAIN_TO_GAIT.get(terr, "wave")
            conf = 1.0
        else:
            raw_terr = predicted_terrain or "unsure"
            if confidence < self.confidence_threshold:
                raw_terr = "unsure"
                fallback = True

            self._terrain_history.append(raw_terr)
            voted_terr, count = Counter(self._terrain_history).most_common(1)[0]
            if voted_terr == "unsure" or count < max(1, len(self._terrain_history) // 2):
                chosen = "wave"
                fallback = True
            else:
                chosen = TERRAIN_TO_GAIT.get(voted_terr, "wave")

            # IMU safety gate: excessive vertical shock on smooth/fast terrain forces cautious wave
            if vib_rms > 3.2 and chosen in ("tripod", "tripod_short"):
                chosen = "wave"
                fallback = True
            terr = voted_terr
            conf = confidence

        self.gait.set_preset(chosen)
        self.last_status = ControllerStatus(
            active_gait=chosen,
            predicted_terrain=terr,
            confidence=float(conf),
            imu_vibration_rms=float(vib_rms),
            fallback_triggered=fallback,
        )
        return self.last_status

    def step_action(self, dt: float):
        """Advance gait phase and return 12-element joint target vector (radians)."""
        targets = self.gait.step(dt)
        return self.gait.targets_to_array(targets)
