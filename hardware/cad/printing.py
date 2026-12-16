"""Print orientation, quantities and plate layout for the Snapmaker U1.

Every printed part is modelled in its assembly frame; PRINT[name]["rot"]
turns it into the orientation it is printed in (largest flat face down,
bolt holes horizontal only where they are teardrops, no supports).
"""
from __future__ import annotations

import numpy as np

from geom import Rx, Ry

PRINT = {
    # name: qty, material, rotation (applied in the modelling frame), why
    "chassis":      dict(qty=1, mat="PETG", rot=np.eye(4), why="floor on the bed; wall holes are teardrops / short bridges"),
    "lid":          dict(qty=1, mat="PETG", rot=Rx(180), why="top face on the bed; locating lips point up"),
    "deck":         dict(qty=1, mat="PETG", rot=np.eye(4), why="plate on the bed, standoffs up"),
    "eye_bar":      dict(qty=1, mat="PETG", rot=np.eye(4), why="foot on the bed; holder windows are vertical"),
    "oled_clamp":   dict(qty=1, mat="PETG", rot=Ry(90), why="flat plate"),
    "battery_door": dict(qty=1, mat="PETG", rot=Ry(-90), why="outer face on the bed, lip up"),
    "socket_cover": dict(qty=2, mat="PETG", rot=Ry(-90), why="plate on the bed, bosses up (print 2 for the 4-leg build)"),
    "hip_bracket":  dict(qty=6, mat="PETG", rot=Rx(90), why="C-bracket on its side: arms grow in-plane (no layer-split "
                                                           "under the horn load), pivot holes are teardrops"),
    "coxa":         dict(qty=6, mat="PETG", rot=np.eye(4), why="servo pocket open upwards"),
    "femur_horn":   dict(qty=6, mat="PETG", rot=Rx(-90), why="flat plate, horn recess up"),
    "femur_pivot":  dict(qty=6, mat="PETG", rot=Rx(90), why="flat plate, nut pockets up"),
    "tibia":        dict(qty=6, mat="PETG", rot=Rx(90), why="flat plate (bending loads in the layer plane)"),
    "foot_cap":     dict(qty=6, mat="TPU 95A", rot=None, why="sole on the bed, opening up"),
}

PLATES = {
    "A_body": ["chassis", "lid", "eye_bar", "battery_door", "oled_clamp", "socket_cover", "socket_cover"],
    "B_deck_coxae": ["deck"] + ["coxa"] * 6,
    "C_legs": ["hip_bracket"] * 6 + ["femur_horn"] * 6 + ["femur_pivot"] * 6 + ["tibia"] * 6,
    "D_feet_TPU": ["foot_cap"] * 6,
}
PLATE_MATERIAL = {"A_body": "PETG", "B_deck_coxae": "PETG", "C_legs": "PETG", "D_feet_TPU": "TPU 95A"}


def print_shape(model, name):
    """CadQuery shape in print orientation (not yet moved onto the bed)."""
    import parts_pod as PP
    from geom import place
    if name == "foot_cap":
        return PP.foot_cap(model.P)[1]
    return place(model.S[name], PRINT[name]["rot"])
