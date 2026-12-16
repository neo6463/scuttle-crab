"""Programmatic MJCF generator for SCUTTLE v3 (standard MuJoCo and MJX variants).

Generates:
  - `simulation/assets/scuttle_v3.xml`     (full CAD visual meshes + analytical colliders + cameras + ToF + IMU)
  - `simulation/assets/scuttle_v3_mjx.xml` (primitive-only MJX-compatible model for GPU-batched JAX rollouts)

All kinematic offsets, joint limits, masses, and sensor poses are sourced directly
from `scuttle.config.SCUTTLE_CONFIG`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Tuple

from scuttle.config import LEG_NAMES, SCUTTLE_CONFIG, SIM_ASSETS_DIR, ScuttleConfig


def _z_quat(deg: float) -> str:
    """Return MuJoCo quaternion 'w x y z' for pure rotation around Z by `deg`."""
    half = math.radians(deg) / 2.0
    return f"{math.cos(half):.6f} 0 0 {math.sin(half):.6f}"


def _zaxis_to_site_z_str(dx: float, dy: float, dz: float) -> str:
    """Return MuJoCo `zaxis` string aligning site +Z with unit direction (dx, dy, dz)."""
    norm = math.sqrt(dx * dx + dy * dy + dz * dz)
    return f"{dx / norm:.6f} {dy / norm:.6f} {dz / norm:.6f}"


def _lift_servo_euler_and_pos(cfg: ScuttleConfig) -> Tuple[str, str]:
    """Match `parts_spider.lift_servo_T`: pos=(c=0.028, lift_y_b=-0.01265, z_L=0.009), Rx(-90)@Rz(90)."""
    # Rx(-90) @ Rz(90) column vectors:
    # col0 (local X) = (0, 0, -1), col1 (local Y) = (-1, 0, 0), col2 (local Z) = (0, 1, 0)
    # In MuJoCo xyaxes (first 2 cols): "0 0 -1 -1 0 0"
    pos = f"{cfg.coxa_length_m:.5f} -0.01265 {cfg.lift_z_in_pod_m:.5f}"
    xyaxes = "0 0 -1 -1 0 0"
    return pos, xyaxes


def build_mjcf_xml(cfg: ScuttleConfig = SCUTTLE_CONFIG, mjx_mode: bool = False) -> str:
    """Build the SCUTTLE v3 MJCF robot XML (included by terrain scenes).

    Parameters
    ----------
    cfg:
        SCUTTLE v3 configuration dataclass.
    mjx_mode:
        If True, omit high-triangle visual meshes, cameras, and rangefinder sensors
        to maximize JAX/MJX GPU simulation throughput.
    """
    kp = 5.0
    kv = 0.20
    stall = cfg.servo.stall_torque_nm
    c = cfg.coxa_length_m
    z_l = cfg.lift_z_in_pod_m
    fx, _, fz = cfg.foot_in_lift_m
    foot_r = cfg.foot_radius_m
    foot_center_z = fz + foot_r  # -0.0665 + 0.005 = -0.0615 m -> lowest point at -0.0665 m
    kx, _, kz = cfg.knee_in_lift_m

    # Mass split verified from checks_v3.json:
    # torso (body 293.34g + 6 static hip_mount/yaw_servo 180.84g) = 0.4742 kg
    # coxa link = 0.03072 kg, leg link = 0.02893 kg -> total = 0.8321 kg (832.1 g)
    torso_mass = 0.4742
    coxa_mass = 0.03072
    leg_mass = 0.02893

    lift_servo_pos, lift_servo_xy = _lift_servo_euler_and_pos(cfg)

    lines = [
        f'<!-- SCUTTLE v3 Spider Hexapod MJCF ({"MJX GPU" if mjx_mode else "Full CAD Visual + Sensors"}) -->',
        f'<mujoco model="scuttle_v3{"_mjx" if mjx_mode else ""}">',
        '  <compiler angle="degree" coordinate="local"/>',
        '  <option timestep="0.002" gravity="0 0 -9.80665" integrator="implicitfast" '
        # MJX/Warp: 4 Newton iterations diverged on low-friction ice (mu 0.03) and tile (mu 0.28)
        # under the tripod gait (C MuJoCo NaN/Inf, torso launched); >= 15 converges to the same
        # trajectory as 30, so 15/30 is the speed-safe minimum (experiments/results/gpu_gait_sweep).
        + ('solver="Newton" iterations="15" ls_iterations="30"' if mjx_mode else 'iterations="30"')
        + "/>",
        "",
        "  <default>",
        '    <joint damping="0.015" armature="0.0005"/>',
        '    <default class="visual">',
        '      <geom contype="0" conaffinity="0" group="1"/>',
        "    </default>",
        '    <default class="collision">',
        '      <!-- contype=2, conaffinity=1 prevents self-collision while colliding with ground (contype=1) -->',
        '      <geom contype="2" conaffinity="1" group="3" rgba="0.2 0.8 0.3 0.25"/>',
        "    </default>",
        '    <default class="foot">',
        '      <geom type="sphere" contype="2" conaffinity="1" group="2" priority="1" '
        'friction="1.1 0.01 0.005" solref="0.01 1.0" solimp="0.9 0.95 0.001" rgba="0.11 0.11 0.12 1"/>',
        "    </default>",
        '    <default class="mg90s">',
        f'      <position kp="{kp}" kv="{kv}" ctrllimited="true" forcelimited="true" '
        f'forcerange="{-stall:.6f} {stall:.6f}"/>',
        "    </default>",
        "  </default>",
        "",
        "  <asset>",
        '    <material name="v2_white" rgba="0.925 0.925 0.906 1" specular="0.3" shininess="0.4"/>',
        '    <material name="v2_grey" rgba="0.737 0.753 0.776 1" specular="0.2" shininess="0.3"/>',
        '    <material name="v2_black" rgba="0.055 0.055 0.063 1" specular="0.5" shininess="0.6"/>',
        '    <material name="v2_red" rgba="0.769 0.102 0.133 1" specular="0.3" shininess="0.4"/>',
        '    <material name="v2_dark" rgba="0.220 0.235 0.267 1" specular="0.2" shininess="0.3"/>',
        '    <material name="v2_leg" rgba="0.329 0.345 0.376 1" specular="0.2" shininess="0.3"/>',
        '    <material name="v2_gunmetal" rgba="0.275 0.282 0.306 1" specular="0.6" shininess="0.7"/>',
        '    <material name="tpu_black" rgba="0.110 0.110 0.118 1" specular="0.1" shininess="0.1"/>',
        '    <material name="servo_blue" rgba="0.086 0.173 0.471 1" specular="0.3" shininess="0.4"/>',
        '    <material name="oled_glow" rgba="0.769 0.878 1.0 1" emission="0.6" specular="0.1"/>',
    ]

    if not mjx_mode:
        for mesh_file in (
            "shell",
            "tray",
            "face",
            "body_accents_red",
            "tof_frame_B",
            "body_optics_dark",
            "body_lens_rings",
            "oled_glow",
            "hip_mount",
            "mg90s",
            "coxa_asm",
            "femur",
            "spider_tibia",
            "knee_accents",
            "foot_cap",
        ):
            lines.append(f'    <mesh name="{mesh_file}" file="meshes/{mesh_file}.stl"/>')

    lines += [
        "  </asset>",
        "",
        "  <worldbody>",
        f'    <body name="torso" pos="0 0 {cfg.tray_underside_z_m:.4f}">',
        '      <freejoint name="root"/>',
        f'      <inertial pos="0.0003 0.0010 0.0080" mass="{torso_mass:.5f}" '
        'diaginertia="0.00062 0.00078 0.00105"/>',
        '      <site name="imu_site" pos="0 0 0.006" size="0.004" rgba="1 0.8 0 0.6"/>',
    ]

    if not mjx_mode:
        lines += [
            '      <!-- Torso CAD visual meshes -->',
            '      <geom class="visual" type="mesh" mesh="shell" material="v2_white"/>',
            '      <geom class="visual" type="mesh" mesh="tray" material="v2_grey"/>',
            '      <geom class="visual" type="mesh" mesh="face" material="v2_black"/>',
            '      <geom class="visual" type="mesh" mesh="body_accents_red" material="v2_red"/>',
            '      <geom class="visual" type="mesh" mesh="tof_frame_B" material="v2_black"/>',
            '      <geom class="visual" type="mesh" mesh="body_optics_dark" material="v2_black"/>',
            '      <geom class="visual" type="mesh" mesh="body_lens_rings" material="v2_gunmetal"/>',
            '      <geom class="visual" type="mesh" mesh="oled_glow" material="oled_glow"/>',
            "",
            '      <!-- Dual OV9281 stereo cameras (52 mm baseline, 75 deg HFOV) -->',
            f'      <camera name="cam_left" mode="fixed" '
            f'pos="{cfg.camera.torso_x_m + 0.0015:.5f} {cfg.camera.torso_y_offset_m:.5f} {cfg.camera.torso_z_m:.5f}" '
            f'xyaxes="0 -1 0 0 0 1" fovy="{cfg.camera.vfov_deg:.2f}"/>',
            f'      <camera name="cam_right" mode="fixed" '
            f'pos="{cfg.camera.torso_x_m + 0.0015:.5f} {-cfg.camera.torso_y_offset_m:.5f} {cfg.camera.torso_z_m:.5f}" '
            f'xyaxes="0 -1 0 0 0 1" fovy="{cfg.camera.vfov_deg:.2f}"/>',
            '      <camera name="follow_side" mode="trackcom" pos="0.0 -0.45 0.22" xyaxes="1 0 0 0 0.45 0.9" fovy="45"/>',
            '      <camera name="follow_iso" mode="trackcom" pos="0.34 -0.32 0.24" xyaxes="0.68 0.73 0 -0.35 0.33 0.88" fovy="45"/>',
            "",
            '      <!-- Layout B 3x VL53L1X ToF sites (8 deg upward tilt, +Z is ray direction) -->',
        ]
        for tof in cfg.tof_sensors.values():
            px, py, pz = tof.pos_torso_m
            zax = _zaxis_to_site_z_str(*tof.dir_torso)
            lines.append(
                f'      <site name="{tof.name}" pos="{px:.5f} {py:.5f} {pz:.5f}" '
                f'zaxis="{zax}" size="0.003" rgba="1 0 0 0.7"/>'
            )
    else:
        lines += [
            '      <!-- MJX lightweight torso visuals -->',
            '      <geom class="visual" type="box" pos="0 0 0.010" size="0.056 0.047 0.010" material="v2_grey"/>',
            '      <geom class="visual" type="ellipsoid" pos="0 0 0.022" size="0.056 0.047 0.018" material="v2_white"/>',
            '      <geom class="visual" type="box" pos="0.054 0 0.019" size="0.004 0.032 0.012" material="v2_black"/>',
        ]

    # Torso collider covering compact beetle hull (with 45.4 mm belly clearance)
    lines.append(
        '      <geom class="collision" name="torso_col" type="box" pos="0 0 0.019" size="0.056 0.046 0.019"/>'
    )

    # Six identical rotated spider pods
    for leg in LEG_NAMES:
        hip = cfg.hips[leg]
        yaw_lo, yaw_hi = (
            cfg.middle_yaw_limits_deg if leg in ("LM", "RM") else cfg.corner_yaw_limits_deg
        )
        lift_lo, lift_hi = cfg.lift_limits_deg
        q_hip = _z_quat(hip.yaw_deg)

        lines += [
            "",
            f'      <!-- Leg {leg} -->',
        ]
        if not mjx_mode:
            lines += [
                f'      <geom class="visual" type="mesh" mesh="hip_mount" pos="{hip.x_m:.4f} {hip.y_m:.4f} {hip.z_m:.4f}" quat="{q_hip}" material="v2_dark"/>',
                f'      <geom class="visual" type="mesh" mesh="mg90s" pos="{hip.x_m:.4f} {hip.y_m:.4f} {hip.z_m:.4f}" quat="{q_hip}" material="servo_blue"/>',
            ]
        lines += [
            f'      <body name="{leg}_pod" pos="{hip.x_m:.4f} {hip.y_m:.4f} {hip.z_m:.4f}" quat="{q_hip}">',
            f'        <body name="{leg}_coxa" pos="0 0 0">',
            f'          <joint name="{leg}_yaw" type="hinge" axis="0 0 1" range="{yaw_lo:.1f} {yaw_hi:.1f}"/>',
            f'          <inertial pos="0.021 -0.004 0.011" mass="{coxa_mass:.5f}" diaginertia="1.2e-5 1.4e-5 1.1e-5"/>',
        ]
        if not mjx_mode:
            lines += [
                '          <geom class="visual" type="mesh" mesh="coxa_asm" material="v2_dark"/>',
                f'          <geom class="visual" type="mesh" mesh="mg90s" pos="{lift_servo_pos}" xyaxes="{lift_servo_xy}" material="servo_blue"/>',
            ]
        else:
            lines.append(
                f'          <geom class="visual" type="capsule" fromto="0 0 0.009 {c:.4f} 0 {z_l:.4f}" size="0.008" material="v2_dark"/>'
            )

        lines += [
            f'          <geom class="collision" type="capsule" fromto="0 0 0.009 {c:.4f} 0 {z_l:.4f}" size="0.008"/>',
            f'          <body name="{leg}_leg" pos="{c:.4f} 0 {z_l:.4f}">',
            f'            <!-- axis (0, -1, 0): +lift angle raises the foot upward, matching parts_spider.lift_rot -->',
            f'            <joint name="{leg}_lift" type="hinge" axis="0 -1 0" range="{lift_lo:.1f} {lift_hi:.1f}"/>',
            f'            <inertial pos="0.028 0 -0.014" mass="{leg_mass:.5f}" diaginertia="2.4e-5 2.6e-5 0.6e-5"/>',
        ]
        if not mjx_mode:
            lines += [
                '            <geom class="visual" type="mesh" mesh="femur" material="v2_leg"/>',
                '            <geom class="visual" type="mesh" mesh="spider_tibia" material="v2_dark"/>',
                '            <geom class="visual" type="mesh" mesh="knee_accents" material="v2_red"/>',
                '            <geom class="visual" type="mesh" mesh="foot_cap" material="tpu_black"/>',
            ]
        else:
            lines += [
                f'            <geom class="visual" type="capsule" fromto="0 0 0 {kx:.4f} 0 {kz:.4f}" size="0.006" material="v2_leg"/>',
                f'            <geom class="visual" type="capsule" fromto="{kx:.4f} 0 {kz:.4f} {fx:.4f} 0 {foot_center_z:.4f}" size="0.005" material="v2_dark"/>',
            ]

        lines += [
            f'            <geom class="collision" type="capsule" fromto="0 0 0 {kx:.4f} 0 {kz:.4f}" size="0.006"/>',
            f'            <geom class="collision" type="capsule" fromto="{kx:.4f} 0 {kz:.4f} {fx:.4f} 0 {foot_center_z:.4f}" size="0.005"/>',
            f'            <geom class="foot" name="{leg}_foot_geom" pos="{fx:.4f} 0 {foot_center_z:.4f}" size="{foot_r:.4f}"/>',
            f'            <site name="{leg}_foot_site" pos="{fx:.4f} 0 {fz:.4f}" size="{foot_r + 0.002:.4f}" rgba="0 0 0 0"/>',
            "          </body>",
            "        </body>",
            "      </body>",
        ]

    lines += [
        "    </body>",
        "  </worldbody>",
        "",
        "  <actuator>",
    ]

    for leg in LEG_NAMES:
        yaw_lo, yaw_hi = (
            cfg.middle_yaw_limits_deg if leg in ("LM", "RM") else cfg.corner_yaw_limits_deg
        )
        lift_lo, lift_hi = cfg.lift_limits_deg
        lines.append(
            f'    <position class="mg90s" name="{leg}_yaw_act" joint="{leg}_yaw" '
            f'ctrlrange="{math.radians(yaw_lo):.5f} {math.radians(yaw_hi):.5f}"/>'
        )
        lines.append(
            f'    <position class="mg90s" name="{leg}_lift_act" joint="{leg}_lift" '
            f'ctrlrange="{math.radians(lift_lo):.5f} {math.radians(lift_hi):.5f}"/>'
        )

    lines += [
        "  </actuator>",
        "",
        "  <sensor>",
        '    <accelerometer name="imu_accel" site="imu_site"/>',
        '    <gyro name="imu_gyro" site="imu_site"/>',
    ]

    if not mjx_mode:
        for tof in cfg.tof_sensors.values():
            lines.append(
                f'    <rangefinder name="{tof.name}" site="{tof.name}" cutoff="{tof.max_range_m:.1f}"/>'
            )

    for leg in LEG_NAMES:
        lines.append(f'    <touch name="{leg}_foot_touch" site="{leg}_foot_site"/>')
        lines.append(f'    <actuatorfrc name="{leg}_yaw_frc" actuator="{leg}_yaw_act"/>')
        lines.append(f'    <actuatorfrc name="{leg}_lift_frc" actuator="{leg}_lift_act"/>')

    lines += [
        "  </sensor>",
        "</mujoco>",
        "",
    ]
    return "\n".join(lines)


def build_all_models(output_dir: Path = SIM_ASSETS_DIR) -> Tuple[Path, Path]:
    """Write both `scuttle_v3.xml` and `scuttle_v3_mjx.xml` to `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    full_path = output_dir / "scuttle_v3.xml"
    mjx_path = output_dir / "scuttle_v3_mjx.xml"
    full_path.write_text(build_mjcf_xml(SCUTTLE_CONFIG, mjx_mode=False), encoding="utf-8")
    mjx_path.write_text(build_mjcf_xml(SCUTTLE_CONFIG, mjx_mode=True), encoding="utf-8")
    return full_path, mjx_path


if __name__ == "__main__":
    p1, p2 = build_all_models()
    print(f"Wrote {p1} and {p2}")
