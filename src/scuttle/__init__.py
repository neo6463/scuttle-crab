"""SCUTTLE v3 embodied computer vision hexapod package."""

import os

# Default to headless EGL before any downstream module imports `mujoco`
os.environ.setdefault("MUJOCO_GL", "egl")

from scuttle.config import SCUTTLE_CONFIG, ScuttleConfig

__all__ = ["SCUTTLE_CONFIG", "ScuttleConfig"]
__version__ = "0.3.0"
