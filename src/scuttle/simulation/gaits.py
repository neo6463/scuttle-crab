"""Quasi-static and dynamic hexapod gait synthesis for SCUTTLE v3.

Implements all terrain-mapped gait presets from Paper Table II plus the
fault-tolerant 4-leg crawl mode (`analysis_v3/gait_results_v3.json`), with strict
software yaw clamping (`±45°` on LM/RM, `±70°` on corners, `[-30°, +68°]` lift).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

from scuttle.config import LEG_NAMES, SCUTTLE_CONFIG, ScuttleConfig


@dataclass(frozen=True)
class GaitPreset:
    """Parameters defining a periodic hexapod gait in joint space."""

    name: str
    cycle_hz: float
    yaw_amp_deg: float
    lift_amp_deg: float
    stance_lift_deg: float
    duty_factor: float  # fraction of cycle in stance [0.5, 0.9]
    phase_offsets: Dict[str, float]
    parked_legs: Tuple[str, ...] = ()


GAIT_PRESETS: Dict[str, GaitPreset] = {
    # Paving: fast 3-down tripod
    "tripod": GaitPreset(
        name="tripod",
        cycle_hz=1.40,
        yaw_amp_deg=11.0,
        lift_amp_deg=24.0,
        stance_lift_deg=-2.0,
        duty_factor=0.52,
        phase_offsets={"LF": 0.0, "RM": 0.0, "LR": 0.0, "RF": 0.5, "LM": 0.5, "RR": 0.5},
    ),
    # Tile: short-stride tripod to minimize lateral foot slip
    "tripod_short": GaitPreset(
        name="tripod_short",
        cycle_hz=1.15,
        yaw_amp_deg=6.5,
        lift_amp_deg=18.0,
        stance_lift_deg=-2.0,
        duty_factor=0.55,
        phase_offsets={"LF": 0.0, "RM": 0.0, "LR": 0.0, "RF": 0.5, "LM": 0.5, "RR": 0.5},
    ),
    # Grass: high-swing tripod to clear turf blades
    "tripod_high": GaitPreset(
        name="tripod_high",
        cycle_hz=1.00,
        yaw_amp_deg=10.5,
        lift_amp_deg=42.0,
        stance_lift_deg=-3.0,
        duty_factor=0.54,
        phase_offsets={"LF": 0.0, "RM": 0.0, "LR": 0.0, "RF": 0.5, "LM": 0.5, "RR": 0.5},
    ),
    # Gravel: 4-down ripple/tetrapod gait for rolling-stone stability
    "ripple": GaitPreset(
        name="ripple",
        cycle_hz=0.80,
        yaw_amp_deg=9.5,
        lift_amp_deg=36.0,
        stance_lift_deg=-2.5,
        duty_factor=0.67,
        phase_offsets={
            "LF": 0.00,
            "RR": 0.00,
            "RM": 0.33,
            "LR": 0.33,
            "RF": 0.67,
            "LM": 0.67,
        },
    ),
    # Sand / unsure fallback: 5-down wave gait for maximum support & minimal sinkage
    "wave": GaitPreset(
        name="wave",
        cycle_hz=0.65,
        yaw_amp_deg=9.0,
        lift_amp_deg=38.0,
        stance_lift_deg=-3.0,
        duty_factor=0.83,
        phase_offsets={
            "LF": 0.0 / 6.0,
            "RF": 3.0 / 6.0,
            "LM": 1.0 / 6.0,
            "RM": 4.0 / 6.0,
            "LR": 2.0 / 6.0,
            "RR": 5.0 / 6.0,
        },
    ),
    # Fault-tolerant 4-leg crawl (both middle legs parked at +65 deg)
    "crawl_4leg": GaitPreset(
        name="crawl_4leg",
        cycle_hz=0.55,
        yaw_amp_deg=10.0,
        lift_amp_deg=30.0,
        stance_lift_deg=-2.0,
        duty_factor=0.75,
        phase_offsets={"LF": 0.0, "RR": 0.25, "RF": 0.50, "LR": 0.75, "LM": 0.0, "RM": 0.0},
        parked_legs=("LM", "RM"),
    ),
}


def _yaw_sign_for_forward(leg: str) -> float:
    """Return +1/-1 so positive stride sweep drives the robot in +X (forward).

    In Pod frame P (z up, x radially outward):
      - Left legs (LF +45°, LM +90°, LR +135°): +P_y points backward (-X).
        Positive yaw rotation (+Z) rotates +P_x toward +P_y (backward -> pushes body forward!).
        Wait: during STANCE, foot moves backward relative to body (-X in B, +P_y in P),
        which means stance yaw goes from negative -> positive for left legs, and positive -> negative for right legs!
      - Let's verify:
        For LM (+90°): P_x = +Y_B, P_y = -X_B.
        Rotating by +dyaw around +Z_B moves tip (r, 0) to (r cos dyaw, r sin dyaw) in P,
        which in B is (-r sin dyaw, +r cos dyaw). So +dyaw moves the foot BACKWARD (-X_B)!
        Therefore during SWING (foot lifted, moving forward +X_B), left legs sweep toward -yaw,
        and during STANCE (pushing ground backward -X_B), left legs sweep toward +yaw!
        For RM (-90°): P_x = -Y_B, P_y = +X_B. +dyaw moves tip to (+r sin dyaw, -r cos dyaw) in B -> FORWARD (+X_B)!
        So for right legs, SWING sweeps toward +yaw and STANCE sweeps toward -yaw!
    """
    return 1.0 if leg.startswith("L") else -1.0


class GaitGenerator:
    """Phase-continuous joint-space trajectory generator with smooth preset transitions."""

    def __init__(self, cfg: ScuttleConfig = SCUTTLE_CONFIG, initial_preset: str = "tripod") -> None:
        self.cfg = cfg
        if initial_preset not in GAIT_PRESETS:
            raise KeyError(f"Unknown gait preset: {initial_preset}")
        self.preset: GaitPreset = GAIT_PRESETS[initial_preset]
        self._phase: float = 0.0
        self._last_targets: Dict[str, Tuple[float, float]] = {leg: (0.0, 0.0) for leg in LEG_NAMES}
        self._blend_alpha: float = 1.0
        self._blend_rate: float = 4.0  # 0.25 s smooth transition between presets

    def set_preset(self, preset_name: str) -> None:
        """Switch smoothly to `preset_name` without discontinuous joint jumps."""
        if preset_name not in GAIT_PRESETS:
            raise KeyError(f"Unknown gait preset: {preset_name}")
        if preset_name != self.preset.name:
            self.preset = GAIT_PRESETS[preset_name]
            self._blend_alpha = 0.0

    def reset(self, preset_name: str | None = None) -> None:
        if preset_name is not None:
            self.preset = GAIT_PRESETS[preset_name]
        self._phase = 0.0
        self._blend_alpha = 1.0
        self._last_targets = {leg: (0.0, 0.0) for leg in LEG_NAMES}

    def step(self, dt: float) -> Dict[str, Tuple[float, float]]:
        """Advance gait phase by `dt` seconds and return clamped (yaw_rad, lift_rad) per leg."""
        self._phase = (self._phase + dt * self.preset.cycle_hz) % 1.0
        if self._blend_alpha < 1.0:
            self._blend_alpha = min(1.0, self._blend_alpha + dt * self._blend_rate)

        targets: Dict[str, Tuple[float, float]] = {}
        duty = self.preset.duty_factor
        swing_dur = max(1e-4, 1.0 - duty)

        for leg in LEG_NAMES:
            if leg in self.preset.parked_legs:
                raw_yaw_deg = 0.0
                raw_lift_deg = 65.0
            else:
                phi = (self._phase + self.preset.phase_offsets[leg]) % 1.0
                s = _yaw_sign_for_forward(leg)
                if phi < duty:
                    # Stance phase: foot sweeps backward (-s -> +s) on the ground
                    u = phi / duty
                    # Cosine-eased linear progression for smooth velocity at transitions
                    sweep = -1.0 + 2.0 * u
                    raw_yaw_deg = s * self.preset.yaw_amp_deg * sweep
                    raw_lift_deg = self.preset.stance_lift_deg
                else:
                    # Swing phase: foot lifts in a smooth half-sine arch and sweeps forward (+s -> -s)
                    u = (phi - duty) / swing_dur
                    sweep = 1.0 - 2.0 * (0.5 - 0.5 * math.cos(math.pi * u))
                    raw_yaw_deg = s * self.preset.yaw_amp_deg * sweep
                    lift_curve = math.sin(math.pi * u)
                    raw_lift_deg = self.preset.stance_lift_deg + self.preset.lift_amp_deg * lift_curve

            y_rad = math.radians(raw_yaw_deg)
            l_rad = math.radians(raw_lift_deg)
            if self._blend_alpha < 1.0:
                py, pl = self._last_targets[leg]
                a = self._blend_alpha
                y_rad = (1.0 - a) * py + a * y_rad
                l_rad = (1.0 - a) * pl + a * l_rad

            clamped = self.cfg.clamp_joint_rad(leg, y_rad, l_rad)
            targets[leg] = clamped
            self._last_targets[leg] = clamped

        return targets

    def targets_to_array(self, targets: Dict[str, Tuple[float, float]]):
        """Flatten per-leg dict into ordered 12-element actuator array matching MJCF order."""
        import numpy as np

        arr = np.zeros(len(LEG_NAMES) * 2, dtype=float)
        for idx, leg in enumerate(LEG_NAMES):
            arr[2 * idx], arr[2 * idx + 1] = targets[leg]
        return arr
