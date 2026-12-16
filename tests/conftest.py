"""Pytest configuration ensuring headless MuJoCo EGL backend before mujoco import."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
