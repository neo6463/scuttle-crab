"""SCUTTLE v2 assembly: compact beetle body on six hangers + the printed pods.

Re-uses the pod parts (coxa, femur plates, tibia, foot) unchanged; the old
hip_bracket is replaced by body_v2.hanger, the old body by body_v2 parts.
"""
from __future__ import annotations

import math

import numpy as np

import assembly as A
import body_v2 as B
import parts_pod as PP
import scene_export
from geom import T, Rz

scene_export.PALETTE.update({
    "v2_white": ((236, 236, 231), 0.30, 0.0),
    "v2_red": ((196, 26, 34), 0.35, 0.0),
    "v2_black": ((14, 14, 16), 0.18, 0.0),
    "v2_grey": ((188, 192, 198), 0.50, 0.0),
    "v2_dark": ((56, 60, 68), 0.50, 0.0),
    "v2_leg": ((84, 88, 96), 0.50, 0.0),
    "v2_gunmetal": ((70, 72, 78), 0.35, 1.0),
})
scene_export.PALETTE["glow"] = ((196, 224, 255), 0.3, 0.0)      # cool white-blue OLED pixels

POD_COLOUR = {"hanger": "v2_dark", "coxa": "v2_dark", "femur_horn": "v2_leg", "femur_pivot": "v2_leg",
              "tibia": "v2_dark", "foot_cap": "tpu"}
BODY_COLOUR = {"tray": "v2_grey", "shell": "v2_white", "face": "v2_black", "strip": "v2_red",
               "rear_bar": "v2_red", "vent_L": "v2_red", "vent_R": "v2_red", "rvent_L": "v2_red",
               "rvent_R": "v2_red", "tof_frame_L": "v2_red", "tof_frame_R": "v2_red", "tof_frame_B": "v2_black"}
COMP_COLOUR = dict(A.COMP_COLOUR, bat_holder="pcb_black", cell_18650="petg_blue", cam="pcb_green")
BODY_PARTS = tuple(BODY_COLOUR)


class MeshCacheV2(A.MeshCache):
    """MeshCache whose dome parts come from body_v2's manifold mesh stage
    (their B-rep entry in S is None)."""

    def __init__(self, S, P, tol=0.05):
        super().__init__(S, tol)
        self.P = P

    def mesh(self, key):
        if key in B.MESH_PARTS and key not in self.m:
            self.m[key] = B.mesh_part(self.P, key)
        if key in ("tray", "face") and key not in self.m:  # curved walls 0.25 mm from the dome lip: absolute deflection
            from meshing import shape_to_trimesh
            self.m[key] = shape_to_trimesh(self.S[key], 0.015, 0.08, absolute=True)
        return super().mesh(key)


class ModelV2(A.Model):
    def __init__(self, P):
        self.P = P
        pp = PP.pod_parts(P)
        pp.pop("hip_bracket")
        self.pod_parts = {"hanger": (B.hanger(P), "static"), **pp}
        comps = PP.pod_components(P)
        comps.pop("pod_connector")
        self.pod_comps = comps
        fast = [f for f in PP.pod_fasteners(P) if not (f[2] == "static" and f[3] == "M3x10_socket")]
        fast += [(s, M, "static", kind) for (s, M, kind) in B.hanger_fasteners(P)]
        self.pod_fast = fast
        self.body_parts = B.body_parts(P)
        self.body_comps = B.body_components(P)
        self.body_fast = B.body_fasteners(P)
        S = {n: s for n, (s, g) in self.pod_parts.items()}
        for n, (s, M, g, kind) in self.pod_comps.items():
            S.setdefault(kind, s)
        for (s, M, g, kind) in self.pod_fast:
            S.setdefault(kind, s)
        S.update(self.body_parts)
        for n, (s, M, kind) in self.body_comps.items():
            S.setdefault(kind, s)
        for (s, M, kind) in self.body_fast:
            S.setdefault(kind, s)
        self.S = S

    def instances(self, pose=None, removed=(), parked=(), explode=0.0, fasteners=True, purchased=True):
        P = self.P
        pose = pose or {}
        e = explode
        out = []
        for leg in P.LEGS:
            if leg in removed:
                continue
            yaw, lift = pose.get(leg, (0.0, 0.0))
            if leg in parked:
                yaw, lift = 0.0, P.pod.lift_max
            G = self.pod_frames(leg, yaw, lift, e)
            if e:
                # hangers drop away from the floor, the rest follows radially
                G = {k: T(0, 0, -0.6 * e) @ v for k, v in G.items()}
            for n, (s, g) in self.pod_parts.items():
                out.append(A.Inst(f"{leg}/{n}", n, G[g], POD_COLOUR[n], "tpu" if n == "foot_cap" else "printed", leg))
            if purchased:
                for n, (s, M, g, kind) in self.pod_comps.items():
                    out.append(A.Inst(f"{leg}/{n}", kind, G[g] @ M, COMP_COLOUR.get(kind, "steel"), "purchased", leg))
            if fasteners:
                for i, (s, M, g, kind) in enumerate(self.pod_fast):
                    out.append(A.Inst(f"{leg}/f{i:02d}_{kind}", kind, G[g] @ M, "steel", "fastener", leg))
        up = {"tray": T(), "face": T(0.9 * e, 0, 0.25 * e), "shell": T(0, 0, 1.7 * e), "strip": T(0, 0, 2.3 * e),
              "rear_bar": T(-0.8 * e, 0, 1.7 * e), "vent_L": T(0.4 * e, 0.5 * e, 2.1 * e),
              "vent_R": T(0.4 * e, -0.5 * e, 2.1 * e), "rvent_L": T(-0.5 * e, 0.6 * e, 2.0 * e),
              "rvent_R": T(-0.5 * e, -0.6 * e, 2.0 * e), "tof_frame_L": T(0, 0.6 * e, 0),
              "tof_frame_R": T(0, -0.6 * e, 0), "tof_frame_B": T(-0.6 * e, 0, 0)}
        for n in BODY_PARTS:
            out.append(A.Inst(f"body/{n}", n, up[n], BODY_COLOUR[n], "printed", "body"))
        if purchased:
            coff = {"pi5": T(0, 0, 0.9 * e), "oled": T(1.3 * e, 0, 0.25 * e), "cam_L": T(0.9 * e, 0, 0.25 * e),
                    "cam_R": T(0.9 * e, 0, 0.25 * e), "bat_holder": T(0, 0.3 * e, 0.6 * e), "cell": T(0, 0.3 * e, 0.9 * e),
                    "tof_L": T(0, 0.3 * e, 0), "tof_R": T(0, -0.3 * e, 0), "tof_B": T(-0.3 * e, 0, 0)}
            for n, (s, M, kind) in self.body_comps.items():
                out.append(A.Inst(f"body/{n}", kind, coff.get(n, np.eye(4)) @ M, COMP_COLOUR.get(kind, "steel"),
                                  "purchased", "body"))
        if fasteners and not e:
            for i, (s, M, kind) in enumerate(self.body_fast):
                out.append(A.Inst(f"body/f{i:03d}_{kind}", kind, M, "steel", "fastener", "body"))
        return out


# --------------------------------------------------------------- render-only overlays
def face_pixels(P, pitch=0.92):
    """Pixel-art happy face for the 128 x 64 OLED (blocks of 4 x 4 pixels):
    two closed-eye arcs, a small smile and two blush marks. Returns block
    centres (u, v) in mm on the display, u to the robot's left, v up."""
    o = P.oled
    nu, nv = int(o.view_w / pitch), int(o.view_h / pitch)
    cells = []
    for i in range(nu):
        for j in range(nv):
            u = (i - (nu - 1) / 2) * pitch
            v = (j - (nv - 1) / 2) * pitch
            on = False
            for ex in (-8.5 * pitch, 8.5 * pitch):     # eyes: upper half-rings (centred on a block)
                r = math.hypot(u - ex, v + 0.2)
                if v >= -0.3 and abs(r - 3.5) < 0.55 * pitch:
                    on = True
            r = math.hypot(u, v + 0.2)                  # smile: shallow lower arc
            if v <= -2.0 and abs(r - 3.0) < 0.55 * pitch and abs(u) < 2.4:
                on = True
            for bx in (-12.5 * pitch, 12.5 * pitch):   # blush: 3 x 2 blocks
                if abs(u - bx) < 1.4 and -3.9 < v < -1.9:
                    on = True
            if on:
                cells.append((u, v))
    return cells


def face_overlay(P, dx=0.0):
    """Emissive pixel face on the OLED (one mesh) over the black, glossy display glass
    (the OLED component is one solid coloured as its blue PCB)."""
    import trimesh
    Mo = B.oled_M(P)
    glass = trimesh.creation.box((34.5, 23.0, 0.06))
    glass.apply_translation((0, 0, 0.035))
    glass.apply_transform(T(dx, 0, 0) @ Mo)
    blocks = []
    for (u, v) in face_pixels(P):
        b = trimesh.creation.box((0.8, 0.8, 0.2))
        b.apply_translation((u, v, 0.15))
        blocks.append(b)
    m = trimesh.util.concatenate(blocks)
    m.apply_transform(T(dx, 0, 0) @ Mo)
    return [("oled_glass", glass, "glass"), ("face_px", m, "glow")]


def lens_overlays(P, dx=0.0):
    import trimesh
    c = P.cam
    out = []
    for sd, k in ((1, "L"), (-1, "R")):
        M = T(dx, 0, 0) @ B.cam_M(P, sd)
        barrel = trimesh.creation.cylinder(c.lens_d / 2 + 0.05, c.lens_h, sections=64)
        barrel.apply_translation((0, 0, c.holder_h + c.lens_h / 2))
        glass = trimesh.creation.cylinder(c.lens_d / 2 - 2.2, 0.3, sections=64)
        glass.apply_translation((0, 0, c.holder_h + c.lens_h + 0.1))
        ring = trimesh.creation.annulus(c.lens_d / 2 - 2.2, c.lens_d / 2 - 0.6, 0.3, sections=64)
        ring.apply_translation((0, 0, c.holder_h + c.lens_h + 0.12))
        for nm, m, col in ((f"lens{k}_barrel", barrel, "pcb_black"), (f"lens{k}_glass", glass, "glass"),
                           (f"lens{k}_ring", ring, "v2_gunmetal")):
            m.apply_transform(M)
            out.append((nm, m, col))
    return out


def stand_pose(P):
    return {leg: (0.0, 0.0) for leg in P.LEGS}


def walk_pose(P):
    """Mid-stride tripod snapshot (LF, RM, LR swinging), yaw within the +-20 deg box."""
    return {"LF": (15.0, 30.0), "RM": (-15.0, 30.0), "LR": (15.0, 30.0),
            "RF": (-12.0, 0.0), "LM": (12.0, 0.0), "RR": (-12.0, 0.0)}
