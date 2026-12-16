"""Headless MuJoCo simulation environment wrapper for SCUTTLE v3."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from scuttle.config import LEG_NAMES, SCUTTLE_CONFIG, SIM_SCENES_DIR, ScuttleConfig
from scuttle.simulation.scenes import COURSE_SCENE, TERRAIN_PARAMS, course_terrain_at_x


def _ensure_gl_backend() -> None:
    """Default to EGL on Linux (headless) unless the user specified a backend.

    On Windows/macOS MuJoCo's native OpenGL context (GLFW/WGL/CGL) is used instead,
    because the EGL backend only exists on Linux.
    """
    from scuttle import default_mujoco_gl

    backend = default_mujoco_gl()
    if backend is not None and "MUJOCO_GL" not in os.environ:
        os.environ["MUJOCO_GL"] = backend


@dataclass
class SimState:
    """Snapshot of SCUTTLE v3 state, sensors, and actuator telemetry."""

    time_s: float
    base_pos_m: np.ndarray  # (3,)
    base_quat_wxyz: np.ndarray  # (4,)
    base_linvel_m_s: np.ndarray  # (3,)
    base_angvel_rad_s: np.ndarray  # (3,)
    joint_pos_rad: Dict[str, Tuple[float, float]]
    joint_vel_rad_s: Dict[str, Tuple[float, float]]
    actuator_torque_nm: Dict[str, Tuple[float, float]]
    foot_contact_n: Dict[str, float]
    imu_accel_m_s2: np.ndarray  # (3,)
    imu_gyro_rad_s: np.ndarray  # (3,)
    tof_distances_m: Dict[str, float] = field(default_factory=dict)


class ScuttleSimEnv:
    """Interactive MuJoCo environment for SCUTTLE v3 physics, cameras, ToF, and IMU."""

    def __init__(
        self,
        scene: str | Path = "paving",
        cfg: ScuttleConfig = SCUTTLE_CONFIG,
        granular_drag: bool = True,
        render_width: int = 640,
        render_height: int = 480,
    ) -> None:
        _ensure_gl_backend()
        import mujoco

        self._mj = mujoco
        self.cfg = cfg
        self.granular_drag = granular_drag
        self.render_width = render_width
        self.render_height = render_height

        scene_path = Path(scene)
        if not scene_path.exists():
            candidate = SIM_SCENES_DIR / (scene if str(scene).endswith(".xml") else f"{scene}.xml")
            if not candidate.exists():
                raise FileNotFoundError(f"Scene XML not found: {scene} (checked {candidate})")
            scene_path = candidate
            self.scene_name = candidate.stem
        else:
            self.scene_name = scene_path.stem

        self.model = mujoco.MjModel.from_xml_path(str(scene_path))
        self.data = mujoco.MjData(self.model)
        self._renderer: Optional[mujoco.Renderer] = None

        # Pre-resolve body and sensor indices for fast stepping
        self._torso_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso")
        self._leg_body_ids = {
            leg: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_leg")
            for leg in LEG_NAMES
        }
        self._joint_qpos_adr = {}
        self._joint_dof_adr = {}
        for leg in LEG_NAMES:
            yj = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{leg}_yaw")
            lj = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{leg}_lift")
            self._joint_qpos_adr[leg] = (int(self.model.jnt_qposadr[yj]), int(self.model.jnt_qposadr[lj]))
            self._joint_dof_adr[leg] = (int(self.model.jnt_dofadr[yj]), int(self.model.jnt_dofadr[lj]))

        self._sensor_slices: Dict[str, Tuple[int, int]] = {}
        for i in range(self.model.nsensor):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_SENSOR, i)
            if name:
                adr = int(self.model.sensor_adr[i])
                dim = int(self.model.sensor_dim[i])
                self._sensor_slices[name] = (adr, adr + dim)

        self.reset()

    @property
    def dt(self) -> float:
        return float(self.model.opt.timestep)

    def _get_sensor(self, name: str, default: float = 0.0) -> np.ndarray:
        if name not in self._sensor_slices:
            return np.array([default], dtype=float)
        s, e = self._sensor_slices[name]
        return self.data.sensordata[s:e].copy()

    def _ensure_renderer(self, width: Optional[int] = None, height: Optional[int] = None):
        w = width or self.render_width
        h = height or self.render_height
        if self._renderer is not None and (self._renderer.width != w or self._renderer.height != h):
            self._renderer.close()
            self._renderer = None
        if self._renderer is None:
            self._renderer = self._mj.Renderer(self.model, height=h, width=w)
        return self._renderer

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def reset(self, settle_steps: int = 50) -> SimState:
        """Reset robot to standing neutral pose and settle gently onto the ground."""
        self._mj.mj_resetData(self.model, self.data)
        self.data.ctrl[:] = 0.0
        for _ in range(settle_steps):
            self._mj.mj_step(self.model, self.data)
        self._mj.mj_forward(self.model, self.data)
        return self.get_state()

    def _apply_granular_drag(self) -> None:
        """Apply velocity-proportional lateral drag when feet contact compliant substrates."""
        base_name = self.scene_name.replace("_mjx", "")
        if base_name == COURSE_SCENE:
            # Multi-terrain course: drag of the strip under each leg (sand/grass strips behave
            # like their single-terrain scenes; paving/tile have k = 0).
            ks = {
                leg: TERRAIN_PARAMS[course_terrain_at_x(float(self.data.xpos[self._leg_body_ids[leg], 0]))].granular_drag_k
                for leg in LEG_NAMES
            }
        else:
            terrain = TERRAIN_PARAMS.get(base_name)
            if terrain is None or terrain.granular_drag_k <= 0.0:
                return
            ks = dict.fromkeys(LEG_NAMES, terrain.granular_drag_k)
        for leg in LEG_NAMES:
            k = ks[leg]
            bid = self._leg_body_ids[leg]
            touch = float(self._get_sensor(f"{leg}_foot_touch")[0])
            if touch > 0.05 and k > 0.0:
                # body cvel: [ang_vel (3), lin_vel (3)] in world frame at subtree COM
                v_lin = self.data.cvel[bid, 3:6]
                self.data.xfrc_applied[bid, 0] = -k * v_lin[0]
                self.data.xfrc_applied[bid, 1] = -k * v_lin[1]
            else:
                self.data.xfrc_applied[bid, :3] = 0.0

    def step(self, ctrl_rad: Optional[np.ndarray] = None, n_substeps: int = 1) -> SimState:
        """Advance simulation by `n_substeps` physics steps with 12 joint targets (radians)."""
        if ctrl_rad is not None:
            arr = np.asarray(ctrl_rad, dtype=float)
            if arr.shape != (12,):
                raise ValueError(f"Expected ctrl_rad shape (12,), got {arr.shape}")
            # Enforce hardware software limits per leg (e.g. LM/RM ±45°)
            clamped = arr.copy()
            for idx, leg in enumerate(LEG_NAMES):
                clamped[2 * idx], clamped[2 * idx + 1] = self.cfg.clamp_joint_rad(
                    leg, float(arr[2 * idx]), float(arr[2 * idx + 1])
                )
            self.data.ctrl[:] = clamped

        for _ in range(n_substeps):
            if self.granular_drag:
                self._apply_granular_drag()
            self._mj.mj_step(self.model, self.data)

        return self.get_state()

    def get_state(self) -> SimState:
        """Read current robot pose, joint telemetry, foot contacts, IMU, and ToF sensors."""
        joint_pos = {}
        joint_vel = {}
        act_torque = {}
        foot_contact = {}
        for leg in LEG_NAMES:
            qy, ql = self._joint_qpos_adr[leg]
            dy, dl = self._joint_dof_adr[leg]
            joint_pos[leg] = (float(self.data.qpos[qy]), float(self.data.qpos[ql]))
            joint_vel[leg] = (float(self.data.qvel[dy]), float(self.data.qvel[dl]))
            act_torque[leg] = (
                float(self._get_sensor(f"{leg}_yaw_frc")[0]),
                float(self._get_sensor(f"{leg}_lift_frc")[0]),
            )
            foot_contact[leg] = float(self._get_sensor(f"{leg}_foot_touch")[0])

        tofs = {}
        for name in ("tof_left", "tof_right", "tof_rear"):
            if name in self._sensor_slices:
                val = float(self._get_sensor(name)[0])
                tofs[name] = val if val >= 0.0 else float("inf")

        return SimState(
            time_s=float(self.data.time),
            base_pos_m=self.data.qpos[0:3].copy(),
            base_quat_wxyz=self.data.qpos[3:7].copy(),
            base_linvel_m_s=self.data.qvel[0:3].copy(),
            base_angvel_rad_s=self.data.qvel[3:6].copy(),
            joint_pos_rad=joint_pos,
            joint_vel_rad_s=joint_vel,
            actuator_torque_nm=act_torque,
            foot_contact_n=foot_contact,
            imu_accel_m_s2=self._get_sensor("imu_accel"),
            imu_gyro_rad_s=self._get_sensor("imu_gyro"),
            tof_distances_m=tofs,
        )

    def camera_intrinsics(
        self, camera_name: str = "cam_left", width: Optional[int] = None, height: Optional[int] = None
    ) -> np.ndarray:
        """Compute exact 3x3 pinhole intrinsic matrix K from the MuJoCo camera fovy."""
        w = width or self.render_width
        h = height or self.render_height
        cid = self._mj.mj_name2id(self.model, self._mj.mjtObj.mjOBJ_CAMERA, camera_name)
        fovy_deg = float(self.model.cam_fovy[cid])
        fy = (h / 2.0) / math.tan(math.radians(fovy_deg) / 2.0)
        fx = fy  # MuJoCo uses square pixels
        return np.array(
            [
                [fx, 0.0, w / 2.0],
                [0.0, fy, h / 2.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=float,
        )

    def render_camera(
        self,
        camera_name: str = "overview",
        width: Optional[int] = None,
        height: Optional[int] = None,
        depth: bool = False,
    ) -> np.ndarray | Tuple[np.ndarray, np.ndarray]:
        """Render RGB (uint8 HxWx3) and optional metric depth (float32 HxW in metres)."""
        renderer = self._ensure_renderer(width, height)
        renderer.disable_depth_rendering()
        renderer.update_scene(self.data, camera=camera_name)
        rgb = renderer.render().copy()
        if not depth:
            return rgb

        renderer.enable_depth_rendering()
        renderer.update_scene(self.data, camera=camera_name)
        depth_m = renderer.render().copy()
        renderer.disable_depth_rendering()
        return rgb, depth_m

    def render_stereo(
        self,
        width: Optional[int] = None,
        height: Optional[int] = None,
        depth: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """Render OV9281 stereo pair (left_rgb, right_rgb, left_depth_m, right_depth_m)."""
        if depth:
            left_rgb, left_depth = self.render_camera("cam_left", width, height, depth=True)
            right_rgb, right_depth = self.render_camera("cam_right", width, height, depth=True)
            return left_rgb, right_rgb, left_depth, right_depth
        left_rgb = self.render_camera("cam_left", width, height, depth=False)
        right_rgb = self.render_camera("cam_right", width, height, depth=False)
        return left_rgb, right_rgb, None, None

    def total_mass_kg(self) -> float:
        return float(np.sum(self.model.body_mass))
