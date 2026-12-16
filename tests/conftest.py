"""Pytest configuration selecting a headless MuJoCo GL backend before mujoco import.

Linux uses EGL; Windows/macOS keep MuJoCo's native OpenGL backend (EGL is Linux-only).
"""

import os
import sys

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")
