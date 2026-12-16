"""SCUTTLE full assembly: placement of every part in the body frame B.

An *instance* is (name, key, M, colour, category):
  key       index into the shape library (Model.S)
  M         4x4 placement in B (mm)
  category  printed | tpu | purchased | fastener
Poses: {leg: (yaw_deg, lift_deg)}; `removed` legs get a socket cover;
`parked` legs are lifted to +70 deg (a disabled servo is driven there, or
the pod is unplugged and the leg tied up).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import parts_body as PB
import parts_pod as PP
from geom import T, Rz, loc

PRINTED_COLOUR = {
    "chassis": "petg_orange", "lid": "petg_orange", "deck": "petg_dark", "eye_bar": "petg_dark",
    "oled_clamp": "petg_dark", "battery_door": "petg_orange", "socket_cover": "petg_orange",
    "hip_bracket": "petg_dark", "coxa": "petg_dark", "femur_horn": "petg_orange", "femur_pivot": "petg_orange",
    "tibia": "petg_dark", "foot_cap": "tpu",
}
COMP_COLOUR = {
    "MG90S": "servo", "horn": "horn", "623ZZ": "steel", "dupont_2x3": "pcb_black", "dupont_2x3_female": "pcb_black",
    "pi5": "pcb_green", "pca9685": "pcb_blue", "battery": "battery", "ubec": "pcb_black", "pi_buck": "pcb_green",
    "switch": "steel", "oled": "pcb_blue", "tof": "pcb_black", "cam": "pcb_green",
}
BODY_PARTS = ("chassis", "deck", "lid", "eye_bar", "oled_clamp", "battery_door")


@dataclass
class Inst:
    name: str
    key: str
    M: np.ndarray
    colour: str
    cat: str
    group: str = ""


def comp_key(n):
    for pre, k in (("tof_", "tof"), ("cam_", "cam"), ("conn_", "dupont_2x3_female")):
        if n.startswith(pre):
            return k
    return n


class Model:
    """All shapes built once + their placements."""

    def __init__(self, P):
        self.P = P
        self.pod_parts = PP.pod_parts(P)
        self.pod_comps = PP.pod_components(P)
        self.pod_fast = PP.pod_fasteners(P)
        self.body_parts = PB.body_parts(P)
        self.body_comps = PB.body_components(P)
        self.body_fast = PB.body_fasteners(P)
        S = {n: s for n, (s, g) in self.pod_parts.items()}
        for n, (s, M, g, kind) in self.pod_comps.items():
            S.setdefault(kind, s)
        for (s, M, g, kind) in self.pod_fast:
            S.setdefault(kind, s)
        S.update(self.body_parts)
        for n, (s, M, kind) in self.body_comps.items():
            S.setdefault(comp_key(n), s)
        for (s, M, kind) in self.body_fast:
            S.setdefault(kind, s)
        self.S = S

    # ------------------------------------------------------------------
    def pod_frames(self, leg, yaw, lift, e=0.0):
        P = self.P
        Mp = PB.pod_M(P, leg)
        Lp = T(P.pod.c, 0, P.pod.z_L)
        return {
            "static": Mp @ T(e, 0, 0),
            "coxa": Mp @ T(1.6 * e, 0, 0) @ Rz(yaw),
            "leg": Mp @ T(2.4 * e, 0, -0.25 * e) @ Rz(yaw) @ PP.lift_rot(P, lift) @ Lp,
        }

    def instances(self, pose=None, removed=(), parked=(), explode=0.0, fasteners=True, purchased=True):
        P = self.P
        pose = pose or {}
        e = explode
        out = []
        for leg in P.LEGS:
            if leg in removed:
                out.append(Inst(f"{leg}/socket_cover", "socket_cover", PB.pod_M(P, leg) @ T(e, 0, 0),
                                "petg_orange", "printed", leg))
                continue
            yaw, lift = pose.get(leg, (0.0, 0.0))
            if leg in parked:
                yaw, lift = 0.0, P.pod.lift_max
            G = self.pod_frames(leg, yaw, lift, e)
            for n, (s, g) in self.pod_parts.items():
                out.append(Inst(f"{leg}/{n}", n, G[g], PRINTED_COLOUR[n], "tpu" if n == "foot_cap" else "printed", leg))
            if purchased:
                for n, (s, M, g, kind) in self.pod_comps.items():
                    out.append(Inst(f"{leg}/{n}", kind, G[g] @ M, COMP_COLOUR.get(kind, "steel"), "purchased", leg))
            if fasteners:
                for i, (s, M, g, kind) in enumerate(self.pod_fast):
                    out.append(Inst(f"{leg}/f{i:02d}_{kind}", kind, G[g] @ M, "steel", "fastener", leg))
        # explode: internals lifted clear of the 68 mm tub walls, battery slides out of the rear door
        off = {"chassis": T(), "deck": T(0, 0, 1.9 * e), "lid": T(0, 0, 3.5 * e), "eye_bar": T(0, 0, 4.3 * e),
               "oled_clamp": T(-0.7 * e, 0, 0), "battery_door": T(-1.3 * e, 0, 0)}
        for n in BODY_PARTS:
            out.append(Inst(f"body/{n}", n, off[n], PRINTED_COLOUR[n], "printed", "body"))
        if purchased:
            coff = {"pi5": T(0, 0, 2.5 * e), "pca9685": T(0, 0, 2.3 * e), "battery": T(-3.0 * e, 0, 0),
                    "cam_L": T(-0.5 * e, 0, 4.3 * e), "cam_R": T(-0.5 * e, 0, 4.3 * e),
                    "ubec": T(0, 0, 0.35 * e), "pi_buck": T(0, 0, 0.35 * e)}
            for n, (s, M, kind) in self.body_comps.items():
                k = comp_key(n)
                out.append(Inst(f"body/{n}", k, coff.get(n, np.eye(4)) @ M, COMP_COLOUR.get(k, "steel"),
                                "purchased", "body"))
        if fasteners and not e:
            for i, (s, M, kind) in enumerate(self.body_fast):
                out.append(Inst(f"body/f{i:03d}_{kind}", kind, M, "steel", "fastener", "body"))
        return out


# ------------------------------------------------------------- exports


def export_step(model, insts, path):
    import cadquery as cq
    from scene_export import PALETTE
    assy = cq.Assembly(name="SCUTTLE")
    for it in insts:
        rgb = PALETTE[it.colour][0]
        assy.add(model.S[it.key], name=it.name.replace("/", "__"), loc=loc(it.M),
                 color=cq.Color(rgb[0] / 255, rgb[1] / 255, rgb[2] / 255))
    assy.export(str(path), "STEP")
    return path


class MeshCache:
    def __init__(self, S, tol=0.05):
        self.S, self.tol, self.m, self.man = S, tol, {}, {}

    def mesh(self, key):
        from meshing import shape_to_trimesh
        if key not in self.m:
            self.m[key] = shape_to_trimesh(self.S[key], self.tol, 0.2)
        return self.m[key]

    def manifold(self, key):
        from meshing import to_manifold
        if key not in self.man:
            self.man[key] = to_manifold(self.mesh(key))
        return self.man[key]

    def placed(self, it):
        m = self.mesh(it.key).copy()
        m.apply_transform(it.M)
        return m

    def placed_manifold(self, it):
        return self.manifold(it.key).transform(it.M[:3, :4])


def export_glb(MC, insts, path, extra=()):
    from scene_export import export_glb as _exp
    items = [(it.name.replace("/", "__"), MC.placed(it), it.colour) for it in insts]
    items += list(extra)
    return _exp(items, path)


def oled_face_meshes(P, dx=0.0):
    """Render-only 'face' on the OLED glass (two eyes + mouth)."""
    import trimesh
    Mo = PB.oled_pose(P)
    out = []
    for (cx, cy, w, h, nm) in ((-7.0, 2.0, 6.5, 6.5, "eyeL"), (7.0, 2.0, 6.5, 6.5, "eyeR"), (0.0, -5.0, 9.0, 1.5, "mouth")):
        b = trimesh.creation.box((w, h, 0.2))
        b.apply_translation((cx, cy, 0.12))
        b.apply_transform(T(dx, 0, 0) @ Mo)
        out.append((f"face_{nm}", b, "glow"))
    return out


# --------------------------------------------------------------- poses


def stand_pose(P):
    return {leg: (0.0, 0.0) for leg in P.LEGS}


def walk_pose(P):
    """Mid-stride tripod snapshot (LF, RM, LR in swing)."""
    return {"LF": (20.0, 35.0), "RM": (-20.0, 35.0), "LR": (20.0, 35.0),
            "RF": (-15.0, 0.0), "LM": (15.0, 0.0), "RR": (-15.0, 0.0)}


def four_leg_pose(P):
    """Middle pods removed; corner legs yawed towards lateral (see analysis)."""
    return {"LF": (30.0, 0.0), "RF": (-30.0, 0.0), "LR": (-30.0, 0.0), "RR": (30.0, 0.0)}
