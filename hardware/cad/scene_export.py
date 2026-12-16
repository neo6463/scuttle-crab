"""GLB scene export for the Blender renderer (mm Z-up -> glTF m Y-up)."""
from __future__ import annotations

import numpy as np
import trimesh
from trimesh.visual.material import PBRMaterial
from trimesh.visual import TextureVisuals

from geom import Rx

# colour palette (sRGB 0-255) + roughness, metallic
PALETTE = {
    "petg_orange": ((236, 120, 40), 0.55, 0.0),
    "petg_dark": ((60, 64, 72), 0.55, 0.0),
    "petg_light": ((214, 218, 222), 0.6, 0.0),
    "petg_blue": ((52, 120, 196), 0.5, 0.0),
    "tpu": ((28, 28, 30), 0.9, 0.0),
    "servo": ((22, 44, 120), 0.45, 0.0),
    "horn": ((240, 240, 240), 0.5, 0.0),
    "steel": ((165, 168, 175), 0.35, 0.9),
    "brass": ((190, 150, 70), 0.35, 0.9),
    "pcb_green": ((20, 110, 60), 0.5, 0.0),
    "pcb_black": ((25, 25, 28), 0.5, 0.0),
    "pcb_blue": ((25, 60, 150), 0.5, 0.0),
    "alu": ((190, 192, 196), 0.35, 0.8),
    "battery": ((60, 60, 70), 0.6, 0.0),
    "glass": ((15, 15, 20), 0.1, 0.0),
    "red": ((200, 40, 40), 0.5, 0.0),
    "ghost": ((150, 200, 255), 0.5, 0.0),
    "glow": ((150, 255, 210), 0.3, 0.0),
}


def colourise(m: trimesh.Trimesh, key: str):
    rgb, rough, metal = PALETTE.get(key, PALETTE["petg_light"])
    mat = PBRMaterial(name=key, baseColorFactor=[rgb[0], rgb[1], rgb[2], 255],
                      roughnessFactor=rough, metallicFactor=metal)
    m.visual = TextureVisuals(material=mat)
    return m


def export_glb(items, path):
    """items: iterable of (name, trimesh (mm, Z-up, already placed), colour key)."""
    sc = trimesh.Scene()
    R = Rx(-90)
    for name, m, key in items:
        c = m.copy()
        c.apply_transform(R)
        c.apply_scale(0.001)
        colourise(c, key)
        sc.add_geometry(c, node_name=name, geom_name=name)
    sc.export(path)
    return path
