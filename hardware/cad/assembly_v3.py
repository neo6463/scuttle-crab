"""SCUTTLE v3 assembly: v2 compact beetle body + 6-leg agile spider legs."""
from __future__ import annotations

import numpy as np

import assembly as A
import assembly_v2 as AV
import body_v2 as B
import parts_spider as PS
from geom import Rz, T

POD_COLOUR = {
    "hip_mount": "v2_dark",
    "coxa_cap": "v2_dark",
    "coxa": "v2_dark",
    "femur_horn": "v2_leg",
    "femur_pivot": "v2_leg",
    "spider_tibia": "v2_dark",
    "knee_accent": "v2_red",
    "foot_cap": "tpu",
}


class MeshCacheV3(AV.MeshCacheV2):
    """MeshCache reusing body_v2 manifold dome/accents and high-res tray/face."""
    pass


class ModelV3(A.Model):
    def __init__(self, P):
        self.P = P
        self.pod_parts = PS.pod_parts(P)
        self.pod_comps = PS.pod_components(P)
        self.pod_fast = PS.pod_fasteners(P)

        # Body: v2 dome/face/accents + tray_v3 (skip building v2 tray)
        self.body_parts = {"tray": PS.tray_v3(P), "face": B.face_module(P)}
        self.body_parts.update({n: None for n in B.MESH_PARTS})
        for w in ("L", "R", "B"):
            self.body_parts[f"tof_frame_{w}"] = B.tof_frame(P, w)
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

    def pod_frames(self, leg, yaw, lift, e=0.0):
        P = self.P
        Mp = B.pod_M(P, leg)
        Lp = T(P.pod.c, 0.0, P.pod.z_L)
        if e:
            return {
                "static": Mp @ T(0.0, 0.0, -0.6 * e),
                "coxa": Mp @ T(1.2 * e, 0.0, -0.6 * e) @ Rz(yaw),
                "leg": Mp @ T(2.4 * e, 0.0, -0.75 * e) @ Rz(yaw) @ PS.lift_rot(P, lift) @ Lp,
            }
        return {
            "static": Mp,
            "coxa": Mp @ Rz(yaw),
            "leg": Mp @ Rz(yaw) @ PS.lift_rot(P, lift) @ Lp,
        }

    def instances(self, pose=None, removed=(), parked=(), explode=0.0, fasteners=True, purchased=True):
        P = self.P
        pose = pose or {}
        e = explode
        out = []
        ka_shift = T(0.0, -(P.pod.tibia_t - 0.3), 0.0)
        for leg in P.LEGS:
            if leg in removed:
                continue
            yaw, lift = pose.get(leg, (0.0, 0.0))
            if leg in parked:
                yaw, lift = 0.0, P.pod.lift_max
            G = self.pod_frames(leg, yaw, lift, e)
            for n, (s, g) in self.pod_parts.items():
                if n == "knee_accent":
                    out.append(A.Inst(f"{leg}/knee_accent_p", n, G[g], POD_COLOUR[n], "printed", leg))
                    out.append(A.Inst(f"{leg}/knee_accent_m", n, G[g] @ ka_shift, POD_COLOUR[n], "printed", leg))
                    continue
                out.append(A.Inst(f"{leg}/{n}", n, G[g], POD_COLOUR[n],
                                  "tpu" if n == "foot_cap" else "printed", leg))
            if purchased:
                for n, (s, M, g, kind) in self.pod_comps.items():
                    out.append(A.Inst(f"{leg}/{n}", kind, G[g] @ M, AV.COMP_COLOUR.get(kind, "steel"),
                                      "purchased", leg))
            if fasteners:
                for i, (s, M, g, kind) in enumerate(self.pod_fast):
                    out.append(A.Inst(f"{leg}/f{i:02d}_{kind}", kind, G[g] @ M, "steel", "fastener", leg))

        up = {
            "tray": T(),
            "face": T(0.9 * e, 0, 0.25 * e),
            "shell": T(0, 0, 1.7 * e),
            "strip": T(0, 0, 2.3 * e),
            "rear_bar": T(-0.8 * e, 0, 1.7 * e),
            "vent_L": T(0.4 * e, 0.5 * e, 2.1 * e),
            "vent_R": T(0.4 * e, -0.5 * e, 2.1 * e),
            "rvent_L": T(-0.5 * e, 0.6 * e, 2.0 * e),
            "rvent_R": T(-0.5 * e, -0.6 * e, 2.0 * e),
            "tof_frame_L": T(0, 0.6 * e, 0),
            "tof_frame_R": T(0, -0.6 * e, 0),
            "tof_frame_B": T(-0.6 * e, 0, 0),
        }
        for n in AV.BODY_PARTS:
            out.append(A.Inst(f"body/{n}", n, up[n], AV.BODY_COLOUR[n], "printed", "body"))
        if purchased:
            coff = {
                "pi5": T(0, 0, 0.9 * e),
                "oled": T(1.3 * e, 0, 0.25 * e),
                "cam_L": T(0.9 * e, 0, 0.25 * e),
                "cam_R": T(0.9 * e, 0, 0.25 * e),
                "bat_holder": T(0, 0.3 * e, 0.6 * e),
                "cell": T(0, 0.3 * e, 0.9 * e),
                "tof_L": T(0, 0.3 * e, 0),
                "tof_R": T(0, -0.3 * e, 0),
                "tof_B": T(-0.3 * e, 0, 0),
            }
            for n, (s, M, kind) in self.body_comps.items():
                out.append(A.Inst(f"body/{n}", kind, coff.get(n, np.eye(4)) @ M,
                                  AV.COMP_COLOUR.get(kind, "steel"), "purchased", "body"))
        if fasteners and not e:
            for i, (s, M, kind) in enumerate(self.body_fast):
                out.append(A.Inst(f"body/f{i:03d}_{kind}", kind, M, "steel", "fastener", "body"))
        return out


def stand_pose(P):
    return {leg: (0.0, 0.0) for leg in P.LEGS}


def walk_pose(P):
    """Agile spider tripod mid-stride (LF, RM, LR swinging forward & lifted)."""
    return {
        "LF": (18.0, 38.0), "RM": (-18.0, 38.0), "LR": (18.0, 38.0),
        "RF": (-14.0, 0.0), "LM": (14.0, 0.0), "RR": (-14.0, 0.0),
    }


def climb_pose(P):
    """Step-climbing pose: front legs reaching onto a 50 mm step, middle & rear supporting."""
    return {
        "LF": (-10.0, 58.0), "RF": (10.0, 58.0),
        "LM": (8.0, 0.0), "RM": (-8.0, 0.0),
        "LR": (12.0, -5.0), "RR": (-12.0, -5.0),
    }
