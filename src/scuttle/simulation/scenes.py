"""Programmatic MuJoCo terrain and perception scene builder for SCUTTLE v3.

Contact priority note (informed by KingKongRobotics/jumper):
MuJoCo uses the higher-priority geom's contact parameters outright instead of
mixing them. SCUTTLE's TPU foot colliders carry `priority="1"`, so every terrain
geom sets `priority="2"` to ensure surface-specific friction, `solref`, and
`solimp` govern foot-ground contact cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

from scuttle.config import SIM_SCENES_DIR


@dataclass(frozen=True)
class TerrainPhysics:
    """Physical contact and visual properties for a MuJoCo ground surface."""

    name: str
    friction: str
    solref: str
    solimp: str
    rgba: str
    rgb2: str
    builtin_tex: str
    tex_mark: str = "none"
    tex_repeat: str = "12 12"
    granular_drag_k: float = 0.0  # optional N/(m/s) lateral drag when foot penetrates soft ground


TERRAIN_PARAMS: Dict[str, TerrainPhysics] = {
    "paving": TerrainPhysics(
        name="paving",
        friction="1.10 0.010 0.005",
        solref="0.010 1.0",
        solimp="0.90 0.95 0.001",
        rgba="0.52 0.54 0.57 1",
        rgb2="0.43 0.45 0.48 1",
        builtin_tex="checker",
        tex_repeat="16 16",
    ),
    "tile": TerrainPhysics(
        name="tile",
        friction="0.28 0.005 0.002",
        solref="0.008 1.0",
        solimp="0.95 0.98 0.001",
        rgba="0.86 0.87 0.89 1",
        rgb2="0.76 0.78 0.81 1",
        builtin_tex="checker",
        tex_repeat="20 20",
    ),
    "grass": TerrainPhysics(
        name="grass",
        friction="0.95 0.020 0.010",
        solref="0.035 1.0",
        solimp="0.65 0.90 0.018",
        rgba="0.22 0.48 0.19 1",
        rgb2="0.16 0.37 0.13 1",
        builtin_tex="flat",
        tex_mark="random",
        tex_repeat="10 10",
        granular_drag_k=1.8,
    ),
    "gravel": TerrainPhysics(
        name="gravel",
        friction="0.75 0.015 0.008",
        solref="0.022 1.0",
        solimp="0.78 0.92 0.008",
        rgba="0.48 0.45 0.41 1",
        rgb2="0.34 0.31 0.28 1",
        builtin_tex="flat",
        tex_mark="random",
        tex_repeat="18 18",
        granular_drag_k=0.8,
    ),
    "sand": TerrainPhysics(
        name="sand",
        friction="0.65 0.020 0.010",
        solref="0.050 1.0",
        solimp="0.45 0.85 0.025",
        rgba="0.82 0.72 0.50 1",
        rgb2="0.71 0.60 0.39 1",
        builtin_tex="flat",
        tex_mark="random",
        tex_repeat="14 14",
        granular_drag_k=4.5,
    ),
    "ice": TerrainPhysics(
        name="ice",
        friction="0.03 0.0005 0.0005",
        solref="0.008 1.0",
        solimp="0.95 0.98 0.001",
        rgba="0.76 0.89 0.97 1",
        rgb2="0.68 0.83 0.94 1",
        builtin_tex="gradient",
        tex_repeat="6 6",
    ),
    "rubber": TerrainPhysics(
        name="rubber",
        friction="1.80 0.020 0.010",
        solref="0.012 1.0",
        solimp="0.88 0.95 0.002",
        rgba="0.15 0.15 0.17 1",
        rgb2="0.21 0.21 0.24 1",
        builtin_tex="checker",
        tex_repeat="24 24",
    ),
    # Unseen-domain indoor carpet: held out from Ground Sense training together with
    # `rubber` (Paper RQc "unseen carpet" protocol). Compliant, high-friction pile.
    "carpet": TerrainPhysics(
        name="carpet",
        friction="1.25 0.030 0.015",
        solref="0.025 1.0",
        solimp="0.75 0.92 0.006",
        rgba="0.42 0.12 0.16 1",
        rgb2="0.30 0.08 0.11 1",
        builtin_tex="flat",
        tex_mark="random",
        tex_repeat="48 48",
        granular_drag_k=0.4,
    ),
}


def _scene_header(model_relpath: str, name: str) -> str:
    return (
        f'<mujoco model="scuttle_scene_{name}">\n'
        f'  <include file="{model_relpath}"/>\n'
        '  <visual>\n'
        '    <headlight diffuse="0.72 0.72 0.74" ambient="0.35 0.35 0.38" specular="0.3 0.3 0.3"/>\n'
        '    <map znear="0.01" zfar="25"/>\n'
        '    <global offwidth="1280" offheight="960"/>\n'
        '  </visual>\n'
    )


def build_terrain_scene_xml(terrain_name: str, mjx_mode: bool = False) -> str:
    """Create a MuJoCo XML scene string for one of the standard terrain presets."""
    t = TERRAIN_PARAMS[terrain_name]
    model_file = "../scuttle_v3_mjx.xml" if mjx_mode else "../scuttle_v3.xml"

    extra_obstacles = []
    if terrain_name == "gravel":
        # Low pebble bumps (visual texture + mild foot disturbance). MJX has no ellipsoid-box
        # collision, so the *_mjx variant approximates each pebble with a flat x-aligned capsule
        # of the same top height (6.5 mm) and length; GPU sweeps then still see gravel bumps.
        for idx in range(24):
            px = 0.20 + (idx % 6) * 0.14 + (0.03 if idx % 2 else -0.02)
            py = -0.24 + (idx // 6) * 0.16
            if mjx_mode:
                shape = f'type="capsule" pos="{px:.3f} {py:.3f} 0.0005" euler="0 90 0" size="0.006 0.010"'
            else:
                shape = f'type="ellipsoid" pos="{px:.3f} {py:.3f} 0.0025" size="0.016 0.013 0.004"'
            extra_obstacles.append(
                f'    <geom name="pebble_{idx}" {shape} priority="2" friction="{t.friction}" '
                f'rgba="0.40 0.38 0.35 1"/>'
            )

    extra_block = "\n".join(extra_obstacles)
    return (
        _scene_header(model_file, f"{terrain_name}{'_mjx' if mjx_mode else ''}")
        + "  <asset>\n"
        + f'    <texture name="ground_tex" type="2d" builtin="{t.builtin_tex}" '
        + (f'mark="{t.tex_mark}" markrgb="{t.rgb2[:t.rgb2.rfind(" ")]}" ' if t.tex_mark != "none" else "")
        + f'rgb1="{t.rgba[:t.rgba.rfind(" ")]}" rgb2="{t.rgb2[:t.rgb2.rfind(" ")]}" width="256" height="256"/>\n'
        + f'    <material name="ground_mat" texture="ground_tex" texrepeat="{t.tex_repeat}" texuniform="true" reflectance="0.08"/>\n'
        + "  </asset>\n"
        + "  <worldbody>\n"
        + '    <light pos="0.5 -0.6 1.5" dir="-0.3 0.3 -1.0" directional="true"/>\n'
        + '    <camera name="overview" pos="0.32 -0.35 0.24" xyaxes="0.72 0.69 0 -0.34 0.36 0.87" fovy="45"/>\n'
        + '    <camera name="top_down" pos="0.25 0.0 0.85" xyaxes="0 1 0 -1 0 0" fovy="45"/>\n'
        + f'    <geom name="ground" type="plane" pos="0 0 0" size="8 8 0.1" material="ground_mat" '
        + f'priority="2" friction="{t.friction}" solref="{t.solref}" solimp="{t.solimp}"/>\n'
        + (f"{extra_block}\n" if extra_block else "")
        + "  </worldbody>\n"
        + "</mujoco>\n"
    )


def build_stereo_objects_scene_xml() -> str:
    """Create a calibrated perception arena with metric targets and ToF walls."""
    t = TERRAIN_PARAMS["paving"]
    return (
        _scene_header("../scuttle_v3.xml", "stereo_objects")
        + "  <asset>\n"
        + '    <texture name="floor_tex" type="2d" builtin="checker" rgb1="0.56 0.58 0.61" '
        + 'rgb2="0.44 0.46 0.49" width="256" height="256"/>\n'
        + '    <material name="floor_mat" texture="floor_tex" texrepeat="16 16" texuniform="true" reflectance="0.05"/>\n'
        + '    <texture name="target_tex" type="2d" builtin="checker" rgb1="0.86 0.20 0.18" '
        + 'rgb2="0.68 0.12 0.12" width="128" height="128"/>\n'
        + '    <material name="red_tex_mat" texture="target_tex" texrepeat="4 4"/>\n'
        + '    <texture name="green_tex" type="2d" builtin="checker" rgb1="0.16 0.66 0.30" '
        + 'rgb2="0.10 0.48 0.20" width="128" height="128"/>\n'
        + '    <material name="green_tex_mat" texture="green_tex" texrepeat="4 4"/>\n'
        + '    <texture name="blue_tex" type="2d" builtin="checker" rgb1="0.18 0.36 0.78" '
        + 'rgb2="0.11 0.24 0.56" width="128" height="128"/>\n'
        + '    <material name="blue_tex_mat" texture="blue_tex" texrepeat="4 4"/>\n'
        + '    <texture name="wall_tex" type="2d" builtin="checker" rgb1="0.90 0.90 0.90" '
        + 'rgb2="0.18 0.18 0.20" width="256" height="256"/>\n'
        + '    <material name="wall_mat" texture="wall_tex" texrepeat="10 4"/>\n'
        + "  </asset>\n"
        + "  <worldbody>\n"
        + '    <light pos="0.3 -0.5 1.6" dir="-0.15 0.25 -1.0" directional="true"/>\n'
        + '    <light pos="0.8 0.5 1.4" dir="-0.2 -0.2 -1.0" directional="true"/>\n'
        + '    <camera name="overview" pos="-0.20 -0.55 0.36" xyaxes="0.82 0.57 0 -0.24 0.34 0.91" fovy="50"/>\n'
        + f'    <geom name="ground" type="plane" pos="0 0 0" size="8 8 0.1" material="floor_mat" '
        + f'priority="2" friction="{t.friction}" solref="{t.solref}" solimp="{t.solimp}"/>\n'
        + "\n"
        + '    <!-- Metric targets at known ground-truth coordinates for stereo depth & Eq.(1) homography -->\n'
        + '    <geom name="target_red_box" type="box" pos="0.46 0.13 0.08" size="0.06 0.06 0.08" material="red_tex_mat"/>\n'
        + '    <geom name="target_green_cyl" type="cylinder" pos="0.72 -0.14 0.09" size="0.055 0.09" material="green_tex_mat"/>\n'
        + '    <geom name="target_blue_box" type="box" pos="0.98 0.03 0.105" size="0.07 0.07 0.105" material="blue_tex_mat"/>\n'
        + '    <geom name="back_calib_wall" type="box" pos="1.55 0.0 0.25" size="0.03 0.90 0.25" material="wall_mat"/>\n'
        + "\n"
        + '    <!-- Side & rear obstacle panels inside Layout B 8-deg upward ToF cones -->\n'
        + '    <geom name="tof_wall_left" type="box" pos="0.0 0.45 0.18" size="0.30 0.02 0.18" rgba="0.65 0.68 0.72 1"/>\n'
        + '    <geom name="tof_wall_right" type="box" pos="0.0 -0.60 0.18" size="0.30 0.02 0.18" rgba="0.65 0.68 0.72 1"/>\n'
        + '    <geom name="tof_wall_rear" type="box" pos="-0.52 0.0 0.18" size="0.02 0.35 0.18" rgba="0.65 0.68 0.72 1"/>\n'
        + "  </worldbody>\n"
        + "</mujoco>\n"
    )


def build_stair_scene_xml() -> str:
    """Create the 50 mm stair-climb verification scene matching Fig. 3(c) of the paper."""
    t = TERRAIN_PARAMS["paving"]
    return (
        _scene_header("../scuttle_v3.xml", "stair_50mm")
        + "  <asset>\n"
        + '    <texture name="ground_tex" type="2d" builtin="checker" rgb1="0.52 0.54 0.57" '
        + 'rgb2="0.43 0.45 0.48" width="256" height="256"/>\n'
        + '    <material name="ground_mat" texture="ground_tex" texrepeat="16 16" texuniform="true"/>\n'
        + "  </asset>\n"
        + "  <worldbody>\n"
        + '    <light pos="0.4 -0.5 1.5" dir="-0.2 0.2 -1.0" directional="true"/>\n'
        + '    <camera name="overview" pos="0.18 -0.36 0.18" xyaxes="0.88 0.47 0 -0.18 0.34 0.92" fovy="45"/>\n'
        + f'    <geom name="ground" type="plane" pos="0 0 0" size="8 8 0.1" material="ground_mat" '
        + f'priority="2" friction="{t.friction}" solref="{t.solref}" solimp="{t.solimp}"/>\n'
        + '    <!-- 50 mm step matching build_v3.py _step_prop -->\n'
        + f'    <geom name="step_50mm" type="box" pos="0.195 0 0.025" size="0.08 0.18 0.025" '
        + f'priority="2" friction="{t.friction}" rgba="0.68 0.70 0.73 1"/>\n'
        + "  </worldbody>\n"
        + "</mujoco>\n"
    )


COURSE_SCENE = "multi_terrain_course"
# Terrain strips of the closed-loop course along +x: (terrain, x_min, x_max) in metres.
COURSE_STRIPS: Tuple[Tuple[str, float, float], ...] = (
    ("paving", -0.40, 0.20),
    ("grass", 0.20, 0.55),
    ("sand", 0.55, 0.90),
    ("tile", 0.90, 1.60),
)


def course_terrain_at_x(x: float) -> str:
    """Ground-truth terrain of the course strip containing world coordinate `x`."""
    for name, _, x_max in COURSE_STRIPS:
        if x < x_max:
            return name
    return COURSE_STRIPS[-1][0]


def build_multi_terrain_course_xml() -> str:
    """Sequential paving -> grass -> sand -> tile strip course for closed-loop adaptive switching."""
    strips = ""
    for name, x_min, x_max in COURSE_STRIPS:
        t = TERRAIN_PARAMS[name]
        strips += (
            f'    <geom name="strip_{name}" type="box" pos="{(x_min + x_max) / 2:g} 0 -0.025" '
            f'size="{(x_max - x_min) / 2:g} 0.8 0.025" material="{name}_mat" priority="2" '
            f'friction="{t.friction}" solref="{t.solref}" solimp="{t.solimp}"/>\n'
        )

    return (
        _scene_header("../scuttle_v3.xml", COURSE_SCENE)
        + "  <asset>\n"
        + '    <texture name="paving_tex" type="2d" builtin="checker" rgb1="0.52 0.54 0.57" rgb2="0.43 0.45 0.48" width="128" height="128"/>\n'
        + '    <material name="paving_mat" texture="paving_tex" texrepeat="8 8" texuniform="true"/>\n'
        + '    <texture name="grass_tex" type="2d" builtin="flat" mark="random" rgb1="0.22 0.48 0.19" rgb2="0.16 0.37 0.13" markrgb="0.16 0.37 0.13" width="128" height="128"/>\n'
        + '    <material name="grass_mat" texture="grass_tex" texrepeat="6 6" texuniform="true"/>\n'
        + '    <texture name="sand_tex" type="2d" builtin="flat" mark="random" rgb1="0.82 0.72 0.50" rgb2="0.71 0.60 0.39" markrgb="0.71 0.60 0.39" width="128" height="128"/>\n'
        + '    <material name="sand_mat" texture="sand_tex" texrepeat="8 8" texuniform="true"/>\n'
        + '    <texture name="tile_tex" type="2d" builtin="checker" rgb1="0.86 0.87 0.89" rgb2="0.76 0.78 0.81" width="128" height="128"/>\n'
        + '    <material name="tile_mat" texture="tile_tex" texrepeat="10 10" texuniform="true"/>\n'
        + "  </asset>\n"
        + "  <worldbody>\n"
        + '    <light pos="0.8 -0.8 1.8" dir="-0.2 0.2 -1.0" directional="true"/>\n'
        + '    <camera name="overview" pos="0.85 -1.10 0.55" xyaxes="1 0 0 0 0.45 0.89" fovy="45"/>\n'
        + strips
        + "  </worldbody>\n"
        + "</mujoco>\n"
    )


def build_all_scenes(scenes_dir: Path = SIM_SCENES_DIR) -> Dict[str, Path]:
    """Generate all standard, MJX, perception, and stair MuJoCo XML scene files."""
    scenes_dir.mkdir(parents=True, exist_ok=True)
    written: Dict[str, Path] = {}

    for name in TERRAIN_PARAMS:
        p = scenes_dir / f"{name}.xml"
        p.write_text(build_terrain_scene_xml(name, mjx_mode=False), encoding="utf-8")
        written[name] = p

        pmjx = scenes_dir / f"{name}_mjx.xml"
        pmjx.write_text(build_terrain_scene_xml(name, mjx_mode=True), encoding="utf-8")
        written[f"{name}_mjx"] = pmjx

    for key, fn in (
        ("stereo_objects", build_stereo_objects_scene_xml),
        ("stair_50mm", build_stair_scene_xml),
        ("multi_terrain_course", build_multi_terrain_course_xml),
    ):
        p = scenes_dir / f"{key}.xml"
        p.write_text(fn(), encoding="utf-8")
        written[key] = p

    return written


if __name__ == "__main__":
    out = build_all_scenes()
    print(f"Built {len(out)} scenes in {SIM_SCENES_DIR}")
