"""MuJoCo and MJX physics simulation package for SCUTTLE v3."""

from scuttle.simulation.build_model import build_all_models, build_mjcf_xml
from scuttle.simulation.env import ScuttleSimEnv, SimState
from scuttle.simulation.gaits import GaitGenerator, GaitPreset, GAIT_PRESETS
from scuttle.simulation.adaptive_controller import AdaptiveGaitController, ControllerMode
from scuttle.simulation.scenes import TERRAIN_PARAMS, build_all_scenes

__all__ = [
    "AdaptiveGaitController",
    "ControllerMode",
    "GAIT_PRESETS",
    "GaitGenerator",
    "GaitPreset",
    "ScuttleSimEnv",
    "SimState",
    "TERRAIN_PARAMS",
    "build_all_models",
    "build_all_scenes",
    "build_mjcf_xml",
]
