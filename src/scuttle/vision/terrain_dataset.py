"""Domain-randomized MuJoCo Ground Sense dataset (RQc *simulation* benchmark).

Frames are rendered from SCUTTLE's left OV9281 camera (`cam_left`) in the single-
terrain scenes, with per-episode randomization of lighting (direction, intensity,
colour temperature, headlight), ground material (texture scale, tint, reflectance)
and per-frame randomization of robot pose (position, heading, roll/pitch sway,
torso height, leg joint angles). The look-ahead ground band is cropped with
`extract_ground_patch` and stored at the MobileNetV3 input size.

Splits are made at the *episode* level (60/20/20 train/val/test per seen terrain)
so near-duplicate frames of one episode never leak across splits. Unseen surfaces
(`rubber`, `carpet`) are rendered only for open-set evaluation.

All images are synthetic MuJoCo renders: results obtained on this dataset are
simulation benchmarks, not real-world Ground Sense accuracy.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from scuttle.config import LEG_NAMES
from scuttle.vision.terrain import SEEN_TERRAINS, extract_ground_patch

UNSEEN_TERRAINS: Tuple[str, ...] = ("rubber", "carpet")


@dataclass(frozen=True)
class GroundSenseDatasetSpec:
    """Configuration of the domain-randomized Ground Sense dataset."""

    seen_terrains: Tuple[str, ...] = SEEN_TERRAINS
    unseen_terrains: Tuple[str, ...] = UNSEEN_TERRAINS
    episodes_per_terrain: int = 40
    unseen_episodes_per_terrain: int = 10
    frames_per_episode: int = 20
    render_width: int = 320
    render_height: int = 240
    patch_width: int = 224
    patch_height: int = 112
    split_fractions: Tuple[float, float, float] = (0.6, 0.2, 0.2)
    seed: int = 2026

    def to_dict(self) -> Dict:
        return asdict(self)


def episode_splits(n_episodes: int, fractions: Sequence[float], rng: np.random.Generator) -> List[str]:
    """Assign episodes to train/val/test with exact 60/20/20-style counts."""
    n_train = int(round(fractions[0] * n_episodes))
    n_val = int(round(fractions[1] * n_episodes))
    labels = ["train"] * n_train + ["val"] * n_val + ["test"] * (n_episodes - n_train - n_val)
    order = rng.permutation(n_episodes)
    out = [""] * n_episodes
    for slot, ep in enumerate(order):
        out[ep] = labels[slot]
    return out


def _quat_from_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ]
    )


class _VisualRandomizer:
    """Applies and restores per-episode lighting/material randomization on a model."""

    def __init__(self, model, ground_material: str = "ground_mat") -> None:
        import mujoco

        self.model = model
        self.mat_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, ground_material)
        self._base = {
            "light_dir": model.light_dir.copy(),
            "light_diffuse": model.light_diffuse.copy(),
            "light_specular": model.light_specular.copy(),
            "head_ambient": model.vis.headlight.ambient.copy(),
            "head_diffuse": model.vis.headlight.diffuse.copy(),
            "mat_texrepeat": model.mat_texrepeat.copy(),
            "mat_rgba": model.mat_rgba.copy(),
            "mat_reflectance": model.mat_reflectance.copy(),
        }

    def restore(self) -> None:
        m, b = self.model, self._base
        m.light_dir[:] = b["light_dir"]
        m.light_diffuse[:] = b["light_diffuse"]
        m.light_specular[:] = b["light_specular"]
        m.vis.headlight.ambient[:] = b["head_ambient"]
        m.vis.headlight.diffuse[:] = b["head_diffuse"]
        m.mat_texrepeat[:] = b["mat_texrepeat"]
        m.mat_rgba[:] = b["mat_rgba"]
        m.mat_reflectance[:] = b["mat_reflectance"]

    def randomize(self, rng: np.random.Generator) -> Dict[str, float]:
        self.restore()
        m = self.model
        az = rng.uniform(-math.pi, math.pi)
        el = math.radians(rng.uniform(30.0, 85.0))
        direction = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), -math.sin(el)])
        intensity = rng.uniform(0.35, 1.05)
        warm = rng.uniform(-0.08, 0.08)  # colour temperature shift (+ warm / - cool)
        tint = np.array([1.0 + warm, 1.0, 1.0 - warm])
        if m.nlight > 0:
            m.light_dir[0] = direction
            m.light_diffuse[0] = np.clip(intensity * tint, 0.0, 1.2)
            m.light_specular[0] = rng.uniform(0.05, 0.35)
        amb = rng.uniform(0.12, 0.50)
        dif = rng.uniform(0.30, 0.90)
        m.vis.headlight.ambient[:] = amb
        m.vis.headlight.diffuse[:] = dif
        scale = rng.uniform(0.6, 1.6)
        rgb_jitter = rng.uniform(0.90, 1.10, size=3)
        if self.mat_id >= 0:
            m.mat_texrepeat[self.mat_id] = self._base["mat_texrepeat"][self.mat_id] * scale
            m.mat_rgba[self.mat_id, :3] = np.clip(self._base["mat_rgba"][self.mat_id, :3] * rgb_jitter, 0, 1)
            m.mat_reflectance[self.mat_id] = rng.uniform(0.0, 0.15)
        return {
            "light_azimuth_deg": math.degrees(az),
            "light_elevation_deg": math.degrees(el),
            "light_intensity": float(intensity),
            "colour_shift": float(warm),
            "headlight_ambient": float(amb),
            "headlight_diffuse": float(dif),
            "texrepeat_scale": float(scale),
        }


def _randomize_pose(env, rng: np.random.Generator) -> None:
    d = env.data
    d.qpos[:] = 0.0
    d.qvel[:] = 0.0
    d.qpos[0] = rng.uniform(-2.5, 2.5)
    d.qpos[1] = rng.uniform(-2.5, 2.5)
    d.qpos[2] = rng.uniform(0.086, 0.098)
    d.qpos[3:7] = _quat_from_rpy(
        math.radians(rng.uniform(-4.0, 4.0)),
        math.radians(rng.uniform(-6.0, 6.0)),
        rng.uniform(-math.pi, math.pi),
    )
    for leg in LEG_NAMES:
        qy, ql = env._joint_qpos_adr[leg]
        d.qpos[qy] = rng.uniform(-0.35, 0.35)
        d.qpos[ql] = rng.uniform(-0.10, 0.90)
    env._mj.mj_forward(env.model, d)


def render_patch(env, spec: GroundSenseDatasetSpec) -> np.ndarray:
    rgb = env.render_camera("cam_left", width=spec.render_width, height=spec.render_height, depth=False)
    patch = extract_ground_patch(rgb)
    return cv2.resize(patch, (spec.patch_width, spec.patch_height), interpolation=cv2.INTER_AREA)


def generate_ground_sense_dataset(
    spec: GroundSenseDatasetSpec = GroundSenseDatasetSpec(),
    out_path: Optional[Path | str] = None,
    verbose: bool = True,
) -> Dict[str, np.ndarray]:
    """Render the dataset; returns arrays and optionally saves a compressed `.npz`."""
    from scuttle.simulation.env import ScuttleSimEnv

    rng = np.random.default_rng(spec.seed)
    patches: List[np.ndarray] = []
    labels: List[str] = []
    splits: List[str] = []
    episodes: List[int] = []
    lighting: List[List[float]] = []
    episode_id = 0

    plan = [(t, spec.episodes_per_terrain, False) for t in spec.seen_terrains]
    plan += [(t, spec.unseen_episodes_per_terrain, True) for t in spec.unseen_terrains]
    for terrain, n_ep, unseen in plan:
        env = ScuttleSimEnv(scene=terrain, render_width=spec.render_width, render_height=spec.render_height)
        try:
            vis = _VisualRandomizer(env.model)
            ep_split = ["unseen"] * n_ep if unseen else episode_splits(n_ep, spec.split_fractions, rng)
            for ep in range(n_ep):
                light = vis.randomize(rng)
                for _ in range(spec.frames_per_episode):
                    _randomize_pose(env, rng)
                    patches.append(render_patch(env, spec))
                    labels.append(terrain)
                    splits.append(ep_split[ep])
                    episodes.append(episode_id)
                    lighting.append(list(light.values()))
                episode_id += 1
            vis.restore()
        finally:
            env.close()
        if verbose:
            print(f"  rendered {terrain:7s}: {n_ep} episodes x {spec.frames_per_episode} frames")

    data = {
        "patches": np.stack(patches).astype(np.uint8),
        "labels": np.array(labels),
        "splits": np.array(splits),
        "episodes": np.array(episodes, dtype=np.int32),
        "lighting": np.array(lighting, dtype=np.float32),
        "lighting_keys": np.array(list(light.keys())),
    }
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_path, **data)
    return data


def load_ground_sense_dataset(path: Path | str) -> Dict[str, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}
