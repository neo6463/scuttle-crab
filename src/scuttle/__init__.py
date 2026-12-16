"""SCUTTLE v3 embodied computer vision hexapod package."""

import os
import sys


def default_mujoco_gl() -> str | None:
    """Return the headless MuJoCo GL backend appropriate for this OS.

    Linux servers/Colab use EGL for headless GPU rendering. Windows and macOS do not
    ship EGL in MuJoCo's Python bindings (setting ``MUJOCO_GL=egl`` there raises at
    ``import mujoco``), so they keep MuJoCo's native OpenGL default (GLFW/WGL/CGL).
    """
    return "egl" if sys.platform.startswith("linux") else None


# Default to headless EGL on Linux before any downstream module imports `mujoco`
_gl = default_mujoco_gl()
if _gl is not None:
    os.environ.setdefault("MUJOCO_GL", _gl)

from scuttle.config import SCUTTLE_CONFIG, ScuttleConfig  # noqa: E402

__all__ = ["SCUTTLE_CONFIG", "ScuttleConfig", "default_mujoco_gl"]
__version__ = "0.3.0"
