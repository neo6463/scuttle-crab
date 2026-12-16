"""SCUTTLE v2: compact "beetle" body (Dec 2026).

Replaces the 150 x 125 mm octagonal tub (plate A) with a two-part body about
115 x 96 x 44 mm, styled after the "Scuttle - Compact, Smart, Expressive"
concept image: a grey tray, a removable white dome with red accents, and a
black face (1.3" OLED between two OV9281 cameras).

Architecture (frame B: x forward, y left, z up, ground at z = 0)
* The body sits ON TOP of the six pods. Its flat floor (underside
  z = 93.6) rests on the upper arms of six new C-brackets ("hangers",
  replacing the hip_brackets that were never printed). A hanger keeps
  the old bracket's arm geometry (yaw horn under the upper arm, 623ZZ
  bearing in the lower arm), so the printed coxae, femurs, tibiae and
  feet fit unchanged. Two M3x8 screws go down through the floor into
  heat-set inserts in the top of each hanger web.
* The yaw axes move in to LM (0, +-44), LF/RF (+54, +-36) at +-45 deg and
  LR/RR (-54, +-36) at +-135 deg. Adjacent legs stay collision-free while
  both yaw within +-20 deg.
* Inside: Raspberry Pi 5 + Active Cooler (right half, ports forward, behind
  the face), one 18650 in a holder (left half), three VL53L1X boards in
  windows in the tray wall (centred left, right and back), the OLED and
  two OV9281 cameras in the face module.

Part frames are B (the body is not moved by any pose). Hanger frame = pod
frame P (see parts_pod).
"""
from __future__ import annotations

import hashlib
import math
import os
from functools import lru_cache

import cadquery as cq
import numpy as np
import shapely.geometry as sg
from cadquery import Vector as V

import components as C
import params
import parts_pod as PP
from geom import (T, Rx, Ry, Rz, box, circle2, cut, cyl, extrude, fuse, hull2, place, rect2, slot2,
                  teardrop2, try_fillet)

# ------------------------------------------------------------------ layout
LAYOUT = {"LM": ((0.0, 44.0), 90.0), "LF": ((54.0, 36.0), 45.0), "LR": ((-54.0, 36.0), 135.0)}


class ParamsV2(params.Params):
    """Params with the compact v2 leg layout (everything else unchanged)."""

    def yaw_axis(self, leg: str):
        (x, y), a = LAYOUT["L" + leg[1]]
        return ((x, y), a) if leg[0] == "L" else ((x, -y), -a)


def load() -> ParamsV2:
    P = params.load()
    P.__class__ = ParamsV2
    P.cam.back_h = 2.5        # FPC connector side of the OV9281 board (was a 4 mm envelope)
    P.tof.header_h = 3.0      # VL53 boards: wires soldered straight on, no header
    return P


def pod_M(P, leg):
    (x, y), ang = P.yaw_axis(leg)
    return T(x, y, P.Z0) @ Rz(ang)


# ------------------------------------------------------------------ numbers
FLOOR_T = 3.0             # floor thickness
WALL = 2.0                # tray wall
SHELL_T = 2.0             # dome wall
Z_PL = 113.0              # parting line tray/dome = eye height (face centre)
XF, XR, HW = 57.5, -57.7, 48.0
NF, NR = 4.0, 3.0         # superellipse exponents, front / rear half of the plan outline (dome)
NR_BASE = 6.0             # rear exponent at the parting line / tray: clears the Pi 5's rear-right corner
H_DOME = 21.5             # dome height above the parting line (top at z 134.5)
PF, PS, PR = 7.0, 2.6, 2.3   # vertical profile exponents: blunt front (OLED), round sides, rounder tail
# dome sections above the parting line: (z, x_front, x_rear, half width)
def _nr(t):
    """Rear plan exponent: square at the parting line (Pi corner, chamfer ring), round from t 0.45."""
    if t <= 0.14:
        return NR_BASE
    if t >= 0.45:
        return NR
    s = 1 - (t - 0.14) / 0.31
    return NR + (NR_BASE - NR) * s * s


def _dome_sections():
    """Helmet dome: each direction follows a superellipse profile from the parting line
    (vertical) to the top (horizontal). Sections are spaced by profile angle, so they
    crowd near the top where the outline shrinks fast and the loft stays smooth."""
    out = []
    for deg in (0, 4, 8, 13, 19, 25, 31, 37, 43, 49, 55, 61, 67, 73, 78, 82, 85.5, 88):
        t = math.sin(math.radians(deg))
        g = lambda p: (1 - t ** p) ** (1 / p)
        out.append((round(Z_PL + H_DOME * t, 3), round(XF * g(PF), 3), round(XR * g(PR), 3), round(HW * g(PS), 3),
                    NF, round(_nr(t), 3)))
    return out


DOME = _dome_sections()
# face (black stadium): centre on the parting line
FACE_HW, FACE_R = 36.0, 14.0
FACE_T = 2.5
FACE_GAP = 0.25
CH = WALL + 0.25          # parting-line chamfer (dome starts 2.25 mm in, 45 deg out)
EYE_Z = Z_PL
CAM_Y = 26.0              # stereo baseline 52 mm
LENS_PROUD = 3.0          # lens front stands this far proud of the face
PI_STANDOFF = 5.5         # PCB bottom above the floor top (bolt heads + cables pass underneath)
PI_Y0 = -39.5             # Pi PCB edge (HDMI side) in B y
TOF_Z = 0.0               # set below (sensor height)
BAT = dict(L=77.0, W=21.0, H=20.5, rail=3.5)   # 1x18650 holder (Keystone 1042 class) on two rails
BAT_Y0 = 18.0
WIRE = 3.0                # wires soldered behind the VL53 boards

# web of the hanger (pod frame P)
HX0, HX1, HHW = -36.5, -28.5, 13.0
INS_X, INS_Y = -32.5, 5.0          # heat-set inserts in the web top (two, at y = +-INS_Y)
SLOT_X = (-41.0, -37.5)            # servo-cable slot through the floor, just inboard of the web
SLOT_HW = 4.5


def floor_z(P):
    return P.Z0 + P.upper_arm_z[1]          # 93.6


def floor_top(P):
    return floor_z(P) + FLOOR_T


# ------------------------------------------------------------------ outline
def outline_xy(xf=XF, xr=XR, hw=HW, n=96, nf=NF, nr=NR_BASE):
    """Plan outline: two superellipse halves (front exponent nf, rear nr)."""
    xc, a = (xf + xr) / 2, (xf - xr) / 2
    pts = []
    for i in range(n):
        t = 2 * math.pi * i / n
        c, s = math.cos(t), math.sin(t)
        e = nf if c >= 0 else nr
        pts.append((xc + a * math.copysign(abs(c) ** (2 / e), c), hw * math.copysign(abs(s) ** (2 / e), s)))
    return pts


def outline_x(y, xf=XF, hw=HW):
    """Front outline x at lateral position y (front half)."""
    return xf * (1 - (abs(y) / hw) ** NF) ** (1 / NF)


def outline_poly(off=0.0):
    p = sg.Polygon(outline_xy(n=360))
    return p.buffer(off, join_style=1) if off else p


def section_wire(z, xf, xr, hw, nf=NF, nr=NR_BASE):
    pts = outline_xy(xf, xr, hw, n=64, nf=nf, nr=nr)
    e = cq.Edge.makeSpline([V(x, y, z) for x, y in pts], periodic=True)
    return cq.Wire.assembleEdges([e])


@lru_cache(None)
def base_wire():
    return section_wire(0.0, XF, XR, HW)


def wire_at(z, off=0.0):
    w = base_wire()
    if off:
        w = w.offset2D(off, "arc")[0]
    return w.translate(V(0, 0, z))


def prism_from_wire(w, z0, z1, hole=None):
    f = cq.Face.makeFromWires(w, [hole] if hole is not None else [])
    return cq.Solid.extrudeLinear(f, V(0, 0, z1 - z0)).translate(V(0, 0, z0 - w.Center().z))


@lru_cache(None)
def tray_out(fz):
    s = prism_from_wire(wire_at(fz), fz, Z_PL)
    return try_fillet(s, 2.8, lambda e: e.Center().z < fz + 0.05)


@lru_cache(None)
def dome_out():
    return cq.Solid.makeLoft([section_wire(*s) for s in DOME], False)


CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".cache_v2")


def _key(*a):
    return hashlib.md5(repr((DOME, NF, NR, NR_BASE) + a).encode()).hexdigest()[:10]


def cached(name, key, fn):
    """B-rep disk cache for the slow dome offsets (delete .cache_v2/ after changing DOME)."""
    os.makedirs(CACHE, exist_ok=True)
    p = os.path.join(CACHE, f"{name}_{key}.brep")
    if os.path.exists(p):
        s = cq.Shape.importBrep(p)
        s = s.Solids()[0] if s.ShapeType() != "Solid" and len(s.Solids()) == 1 else s
        if s.isValid():
            return s
        os.remove(p)                      # stale or broken entry: rebuild it
    s = fn()
    if not s.isValid():
        raise RuntimeError(f"{name}: invalid result, not cached")
    s.exportBrep(p)
    return s


def offset_solid(s, t):
    from OCP.BRepOffset import BRepOffset_Mode
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeOffsetShape
    from OCP.GeomAbs import GeomAbs_JoinType
    # OCCT occasionally returns a null shape for one particular distance: retry with a
    # looser tolerance, then nudge the distance by 0.01 mm
    for tt, tol in ((t, 1e-4), (t, 1e-3), (t - 0.01 * np.sign(t), 1e-4), (t + 0.01 * np.sign(t), 1e-4)):
        mk = BRepOffsetAPI_MakeOffsetShape()
        mk.PerformByJoin(s.wrapped, tt, tol, BRepOffset_Mode.BRepOffset_Skin, False, False,
                         GeomAbs_JoinType.GeomAbs_Arc)
        if not mk.IsDone() or mk.Shape().IsNull():
            continue
        r = cq.Shape.cast(mk.Shape())
        if r.ShapeType() == "Shell":
            r = cq.Solid.makeSolid(r)
        if r.isValid() and abs(r.Volume()) > 1.0:
            return r
    raise RuntimeError(f"offset {t} failed")


@lru_cache(None)
def dome_off(t):
    """Dome grown (t > 0) or shrunk (t < 0) along the surface normal."""
    if t == 0:
        return dome_out()
    mark = os.path.join(CACHE, f"dome_off{t:+.2f}_{_key(t)}.failed")
    if os.path.exists(mark):
        raise RuntimeError(f"offset {t} failed earlier (delete {mark} to retry)")
    try:
        return cached(f"dome_off{t:+.2f}", _key(t), lambda: offset_solid(dome_out(), t))
    except RuntimeError:
        os.makedirs(CACHE, exist_ok=True)
        open(mark, "w").close()
        raise


@lru_cache(None)
def dome_hollow():
    def mk():
        d = dome_out()
        bottom = min(d.Faces(), key=lambda f: f.Center().z)
        return d.hollow([bottom], -SHELL_T)
    return cached("dome_hollow", _key(SHELL_T), mk)


PROUD = 0.8          # accents stand this far proud of the white dome


@lru_cache(None)
def dome_grown():
    """Dome scaled about the centre of its base so the surface sits ~PROUD
    outside the original (exactly PROUD at the top, sides, nose and tail;
    0.8-0.9 mm on the shoulders). Used only for the outer faces of the red
    accents. A true grown offset (BRepOffset, arc joins) is a valid solid but
    every boolean against it returns nothing, while shrunk offsets are fine."""
    def mk():
        xc, L, H = (XF + XR) / 2, (XF - XR) / 2, DOME[-1][0] - Z_PL
        sx, sy, sz = (L + PROUD) / L, (HW + PROUD) / HW, (H + PROUD) / H
        M = cq.Matrix([[sx, 0, 0, xc * (1 - sx)], [0, sy, 0, 0], [0, 0, sz, Z_PL * (1 - sz)]])
        # transform a fresh loft: GTransform segfaults on a shape that has already been meshed
        fresh = cq.Solid.makeLoft([section_wire(*s) for s in DOME], False)
        return fresh.transformGeometry(M)
    return cached("dome_grown", _key(PROUD, "scaled"), mk)


@lru_cache(None)
def body_out(fz):
    return fuse(tray_out(fz), dome_out())


def stadium_yz(hw, r, zc, grow=0.0):
    return hull2(circle2((-(hw - r), zc), r + grow), circle2((hw - r, zc), r + grow))


# ------------------------------------------------------------------ electronics placement
def lens_front_x():
    return outline_x(CAM_Y) + LENS_PROUD


def cam_pcb_x(P):
    return lens_front_x() - P.cam.holder_h - P.cam.lens_h


def pi_x0(P):
    """Pi PCB origin x (local x = 0, the PCIe end). Ports front sits 0.5 mm
    behind the camera boards' rear components."""
    c = P.cam
    cam_back = cam_pcb_x(P) - c.pcb_t - c.back_h
    return cam_back - 0.5 - (P.pi.L + P.pi.port_overhang)


def pi_M(P):
    return T(pi_x0(P), PI_Y0, floor_top(P) + PI_STANDOFF)


def pi_holes(P):
    p = P.pi
    x0 = pi_x0(P)
    return [(x0 + hx, PI_Y0 + hy) for hx in (p.hole_inset, p.hole_inset + p.hole_dx)
            for hy in (p.hole_inset, p.hole_inset + p.hole_dy)]


def cam_M(P, side):
    """Camera frame (C.ov9281): lens axis +z -> B +x; board turned 90 deg so the
    21 mm hole pitch is vertical and the hole rows sit outboard (clear of the
    OLED): board y -> B +y (left) / -y (right), board x -> B -z / +z."""
    M = np.eye(4)
    if side > 0:
        M[:3, 0], M[:3, 1] = (0, 0, -1), (0, 1, 0)
    else:
        M[:3, 0], M[:3, 1] = (0, 0, 1), (0, -1, 0)
    M[:3, 2] = np.cross(M[:3, 0], M[:3, 1])
    return T(cam_pcb_x(P), side * CAM_Y, EYE_Z) @ M


def oled_glass_x(P):
    return outline_x(17.25) - FACE_T - FACE_GAP


def oled_M(P):
    """C.oled13 frame: looking +z -> B +x, PCB x -> B -y, y -> B +z."""
    R = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)
    return T(oled_glass_x(P), 0.0, EYE_Z) @ R


def tof_sensor_z(P):
    return floor_top(P) + P.tof.sensor_x     # board bottom edge on the floor


def tof_M(P, where):
    """C.vl53 frame (sensor on the PCB front face, looking +z, board x -> B +z)."""
    z = tof_sensor_z(P)
    if where == "L":
        y = HW - WALL
        R = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], float)
        return T(0.0, y, z) @ R
    if where == "R":
        y = -(HW - WALL)
        R = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], float)
        return T(0.0, y, z) @ R
    x = rear_inner_x()
    R = np.array([[0, 0, -1, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1]], float)
    return T(x, 0.0, z) @ R


def rear_inner_x():
    """Inner face of the rear wall across the rear ToF board (|y| <= 9)."""
    p = outline_poly(-WALL)
    ln = sg.LineString([(-80, 0), (0, 0)])
    xs = [pt[0] for pt in p.exterior.intersection(ln).coords]
    return min(xs)


def bat_box(P):
    b = BAT
    x1 = cam_pcb_x(P) - P.cam.pcb_t - P.cam.back_h - 0.6
    z0 = floor_top(P)
    return (x1 - b["L"], x1, BAT_Y0, BAT_Y0 + b["W"], z0, z0 + b["H"])


def battery_holder(P):
    x0, x1, y0, y1, z0, z1 = bat_box(P)
    hold = cut(box(x0, x1, y0, y1, z0, z1), box(x0 + 5, x1 - 5, y0 + 1.2, y1 - 1.2, z0 + 1.2, z1 + 1))
    yc, zc = (y0 + y1) / 2, z0 + 1.2 + 9.3
    cell = cyl(9.25, ((x0 + x1) / 2 - 32.5, yc, zc), ((x0 + x1) / 2 + 32.5, yc, zc))
    return hold, cell


# ------------------------------------------------------------------ hanger (pod frame P)
def hanger(P):
    """C-bracket that hangs one pod under the floor. Arms = old hip_bracket
    (yaw horn on the upper arm, 623ZZ in the lower arm); thick web, no ears."""
    s, f, p, h = P.servo, P.fit, P.pod, P.horn
    ua0, ua1 = P.upper_arm_z
    la0, la1 = P.lower_arm_z
    web = box(HX0, HX1, -HHW, HHW, la0, ua1)
    # arms end in a full-width (26 mm) round so the whole -y face is flat for printing on its side
    up = extrude(hull2(rect2(HX0, -8.0, -HHW, HHW), circle2((0, 0), HHW)), "xy", ua0, ua1)
    lo = extrude(hull2(rect2(HX0, -12.0, -HHW, HHW), circle2((0, 0), HHW)), "xy", la0, la1)
    g = p.gusset
    gus = extrude(sg.Polygon([(HX1 - 0.5, ua0 + 0.5), (HX1 + g, ua0 + 0.5), (HX1 - 0.5, ua0 - g)]), "xz", -HHW, HHW)
    body = fuse(web, up, lo, gus)
    up_dir = (0, 1)   # printed lying on its -y face
    tools = [
        extrude(teardrop2((0, 0), 3.0, up_dir), "xy", ua0 - 1, ua1 + 1),
        *[extrude(slot2((-r, 0), f.m2_clear / 2, 1.0, 0), "xy", ua0 - 1, ua1 + 1) for r in h.hole_r],
        extrude(teardrop2((0, 0), f.bearing_d / 2, up_dir), "xy", la0 - 0.1, la0 + P.bearing.B),
        extrude(teardrop2((0, 0), f.lip_hole / 2, up_dir), "xy", la0 + P.bearing.B - 0.1, la1 + 0.1),
        # heat-set inserts (M3 x 4) in the web top
        *[extrude(teardrop2((INS_X, yy), P.ins.m3_short_d / 2, up_dir), "xy", ua1 - 6.0, ua1 + 1)
          for yy in (-INS_Y, INS_Y)],
        # servo-cable window through the web
        extrude(rect2(-5.0, 5.0, la1 + 4.0, 20.0), "yz", HX0 - 1, HX1 + 1),
    ]
    return cut(body, *tools)


def hanger_points(P):
    """Pod-frame points: two insert axes on the web top; cable slot centre."""
    ua1 = P.upper_arm_z[1]
    return dict(ins=[(INS_X, -INS_Y, ua1), (INS_X, INS_Y, ua1)],
                slot=(0.5 * (SLOT_X[0] + SLOT_X[1]), 0.0, ua1),
                horn=[(-r, 0.0, ua1) for r in P.horn.hole_r])


CSK_DK, CSK_SEAT_R = 6.0, 3.25        # M3 countersunk head (ISO 10642) and its 90 deg seat in the floor
CSK_SINK = CSK_SEAT_R - CSK_DK / 2     # the head top sits this far below the floor top


def csk_screw(d=3.0, L=8.0, dk=CSK_DK):
    """ISO 10642 countersunk socket screw: origin at the head top, shank along -z, L incl. the head."""
    k = (dk - d) / 2
    head = cq.Solid.makeCone(dk / 2, d / 2 * 0.98, k, cq.Vector(0, 0, 0), cq.Vector(0, 0, -1))
    return fuse(head, cyl(d / 2 * 0.98, (0, 0, -k + 0.01), (0, 0, -L)))


def hanger_fasteners(P):
    """(shape, M in P, kind): inserts in the web top, M3x8 countersunk screws from inside the
    tray. Flush heads: the battery holder sits on the floor over the LF/LR screws and the
    Pi 5 is only 5.5 mm above the RF/RR ones."""
    out = []
    for (x, y, z) in hanger_points(P)["ins"]:
        out.append((C.insert(4.6, P.ins.m3_short_L), T(x, y, z), "M3_insert_short"))
        out.append((csk_screw(3, 8), T(x, y, z + FLOOR_T - CSK_SINK), "M3x8_csk"))
    return out


def _rib_segments(a0, a1, b0, b1, pts, r=4.3, min_len=4.0):
    """x-segments of the rib [a0, a1] x [b0, b1] that stay r clear of the hanger screw axes
    (6 mm head + room for the 2 mm hex key)."""
    segs = [(a0, a1)]
    for (sx, sy) in pts:
        dy = max(b0 - sy, 0.0, sy - b1)
        if dy >= r:
            continue
        hw = math.sqrt(r * r - dy * dy)
        segs = [s for (s0, s1) in segs for s in ((s0, min(s1, sx - hw)), (max(s0, sx + hw), s1))
                if s[1] - s[0] >= min_len]
    return segs


# ------------------------------------------------------------------ tray (grey)
def _to_B(P, leg, pts):
    M = pod_M(P, leg)
    return [tuple((M @ np.array([x, y, z, 1.0]))[:3]) for (x, y, z) in pts]


def floor_features(P):
    """B-frame xy of: hanger screw holes, horn-screw clearance holes, cable slots (centre, angle)."""
    scr, horn, slots = [], [], []
    for leg in P.LEGS:
        hp = hanger_points(P)
        scr += [p[:2] for p in _to_B(P, leg, hp["ins"])]
        horn += [p[:2] for p in _to_B(P, leg, hp["horn"])]
        (sx, sy, _), = _to_B(P, leg, [hp["slot"]])
        slots.append(((sx, sy), P.yaw_axis(leg)[1]))
    return scr, horn, slots


def tof_window_tools(P, where, depth_out=6.0):
    """Window + red-frame recess cutters for one ToF board (in B)."""
    M = tof_M(P, where)
    # local: sensor at origin, board x -> B z, board y -> along wall, z -> outward normal
    win = extrude(hull2(circle2((-1.2, -2.6), 2.2), circle2((-1.2, 2.6), 2.2), circle2((1.2, -2.6), 2.2),
                        circle2((1.2, 2.6), 2.2)), "xy", -3.0, depth_out)
    rec = extrude(hull2(*[circle2((sx * 4.5, sy * 9.0), 3.0) for sx in (-1, 1) for sy in (-1, 1)]),
                  "xy", WALL - 1.0, depth_out)
    return place(win, M), place(rec, M)


def tof_frame(P, where):
    """Red frame around a ToF window (sits in a 1 mm recess, 0.8 proud)."""
    M = tof_M(P, where)
    ring = hull2(*[circle2((sx * 4.5, sy * 9.0), 2.8) for sx in (-1, 1) for sy in (-1, 1)]).difference(
        hull2(*[circle2((sx * 1.4, sy * 3.0), 2.6) for sx in (-1, 1) for sy in (-1, 1)]))
    # wall outer face sits at local z = WALL; frame from 1 mm into the wall to 0.8 proud
    return place(extrude(ring, "xy", WALL - 1.0 + 0.0, WALL + 0.8), M)


def tray(P):
    fz, ft = floor_z(P), floor_top(P)
    outer = tray_out(fz)
    pocket = prism_from_wire(wire_at(ft, -WALL), ft, Z_PL + 1)
    body = outer.cut(pocket)
    adds, tools = [], []
    # ---- Pi standoffs (M2.5 self-tap, pilot 2.2)
    for (x, y) in pi_holes(P):
        adds.append(cyl(2.75, (x, y, ft - 0.5), (x, y, ft + PI_STANDOFF)))
        tools.append(cyl(P.fit.m25_pilot / 2, (x, y, ft - 2.0), (x, y, ft + PI_STANDOFF + 1)))
    # ---- battery pocket: 3 mm ribs around the holder (held down with VHB tape; the dome
    #      inner surface sits ~2 mm above it, so it cannot come out)
    x0, x1, y0, y1, z0, z1 = bat_box(P)
    scr_xy = floor_features(P)[0]
    for (a0, a1, b0, b1) in ((x0 + 6, x1 - 6, y0 - 1.9, y0 - 0.3), (x0 + 6, x1 - 6, y1 + 0.3, y1 + 1.9),
                             (x0 - 1.9, x0 - 0.3, y0 + 3, y1 - 3), (x1 + 0.3, x1 + 1.9, y0 + 3, y1 - 3)):
        for (s0, s1) in _rib_segments(a0, a1, b0, b1, scr_xy, min_len=min(4.0, a1 - a0)):
            adds.append(box(s0, s1, b0, b1, ft - 0.5, ft + 3.0))
    # ---- ToF guides (card slots: the board drops in from above) + windows + red-frame recesses
    t = P.tof
    for w in ("L", "R", "B"):
        M = tof_M(P, w)
        for sy in (-1, 1):
            blk = box(-t.sensor_x - 0.01, -t.sensor_x + t.w, sy * (t.h / 2 + 0.3), sy * (t.h / 2 + 2.3),
                      -t.t - 2.5, 0.2)
            lip = box(-t.sensor_x - 0.01, -t.sensor_x + t.w, sy * (t.h / 2 - 0.4), sy * (t.h / 2 + 2.3),
                      -t.t - 2.5, -t.t - 0.15)
            adds.append(place(fuse(blk, lip), M))
        win, rec = tof_window_tools(P, w)
        tools += [win, rec]
    # ---- dimples for the dome's snap bumps (0.15 mm around a seated bump)
    for c in snap_centres():
        tools.append(cq.Solid.makeSphere(SNAP_R + 0.15, V(*c), angleDegrees1=-90, angleDegrees2=90))
    # ---- hanger screws, horn-screw clearance, cable slots
    scr, horn, slots = floor_features(P)
    for (x, y) in scr:
        tools.append(cyl(P.fit.m3_clear / 2, (x, y, fz - 1), (x, y, ft + 1)))
        r0 = CSK_SEAT_R + 0.5                          # 90 deg seat, starts 0.5 above the floor top
        tools.append(cq.Solid.makeCone(r0, P.fit.m3_clear / 2, r0 - P.fit.m3_clear / 2,
                                       cq.Vector(x, y, ft + 0.5), cq.Vector(0, 0, -1)))
    for (x, y) in horn:
        tools.append(cyl(2.3, (x, y, fz - 1), (x, y, ft + 1)))
    for (x, y), a in slots:
        sl = extrude(slot2((0, 0), 2.0, SLOT_HW - 2.0, 90.0), "xy", fz - 1, ft + 1)
        tools.append(place(sl, T(x, y, 0) @ Rz(a)))
    # ---- face: lower half of the stadium notch + OLED drop-in notch through the floor
    tools.append(extrude(stadium_yz(FACE_HW, FACE_R, EYE_Z), "yz", 20.0, 70.0))
    og = oled_glass_x(P)
    o = P.oled
    tools.append(box(og - 1.6 - 1.6 - 1.2, outline_x(o.w / 2 + 0.5) - WALL, -(o.w / 2 + 0.5), o.w / 2 + 0.5,
                     EYE_Z - o.view_cy - 0.1, ft + 0.01))     # OLED stands on the 0.8 mm pocket floor
    # ---- face-module locating pins (printed upright with the floor)
    for (x, y) in face_pins(P):
        adds.append(cyl(PIN_R, (x, y, ft - 0.01), (x, y, ft + PIN_H)))
    body = fuse(body, *adds)
    body = cut(body, *tools)
    # keep everything inside the outer skin (guides/rails were drawn generously)
    return body.intersect(outer)


def face_pins(P):
    """Two 2.8 mm locating pins on the floor top, into blind holes in the
    face's feet. The face is then trapped by the tray notch below and the dome
    above and needs no screws (the floor here is full of hanger holes; the
    pins keep >= 2 mm of wall to the LF/RF horn-screw pockets)."""
    x = cam_pcb_x(P) + 2.3
    return [(x, -20.0), (x, 20.0)]


PIN_R, PIN_H = 1.4, 2.2


# ------------------------------------------------------------------ face module (black)
def face_module(P):
    """Curved stadium face (flush with the skin) + OLED guides + two camera
    frames on posts + feet screwed to the floor. The dome lifts off past it."""
    fz, ft = floor_z(P), floor_top(P)
    full = body_out(fz)
    stad = extrude(stadium_yz(FACE_HW, FACE_R, EYE_Z, -FACE_GAP), "yz", 20.0, 70.0)
    plate = full.intersect(stad).cut(full.translate(V(-FACE_T, 0, 0)))
    o, c = P.oled, P.cam
    og = oled_glass_x(P)
    xc = cam_pcb_x(P)                       # camera PCB front face
    inner, rings, tools = [], [], []
    hw_w, zt = o.view_w / 2 + 0.4, EYE_Z + o.view_h / 2 + 0.4
    tools.append(box(30.0, 70.0, -hw_w, hw_w, EYE_Z - o.view_h / 2 - 0.4, zt))
    # 45 deg chamfer behind the window top: no 32 mm bridge when the face prints upright
    # (it only uncovers more of the OLED's black glass border)
    xf = outline_x(0.0) + 0.3
    tools.append(extrude(sg.Polygon([(xf, zt), (xf - 4.0, zt + 4.0), (45.0, zt + 4.0), (45.0, zt - 0.5), (xf, zt - 0.5)]),
                         "xz", -hw_w, hw_w))
    for sd in (-1, 1):
        y = sd * CAM_Y
        xo = outline_x(y)
        rings.append(cyl(9.5, (xo - 1.5, y, EYE_Z), (xo + 1.0, y, EYE_Z)))
        tools.append(cyl(c.lens_d / 2 + 0.25, (20.0, y, EYE_Z), (80.0, y, EYE_Z)))
        Mc = cam_M(P, sd)
        holes = [(Mc @ np.array([hx, hy, 0.0, 1.0]))[:3] for (hx, hy) in C.cam_holes(P)]
        ys = sorted({round(abs(h[1]), 3) for h in holes})
        y_in, y_out = sd * ys[0], sd * ys[-1]
        zs = sorted({round(h[2], 3) for h in holes})
        # C-frame in front of the board (opening clears the 14 mm lens holder); rounded
        # corners around the screw bosses keep the top-outer corner clear of the dome
        fr = extrude(hull2(*[circle2((h[1], h[2]), 2.3) for h in holes]), "yz", xc, xc + 2.0)
        opening = box(xc - 1, xc + 3, y - sd * 7.4 - sd * 20, y + sd * 7.4, EYE_Z - 7.4, EYE_Z + 7.4)
        inner.append(cut(fr, opening))
        for h in holes:
            inner.append(cyl(2.3, h, h + np.array([3.0, 0, 0])))     # 3 mm of thread for the M2 screws
            tools.append(cyl(P.fit.m2_pilot / 2, h - np.array([1.0, 0, 0]), h + np.array([5.0, 0, 0])))
        # two posts from the frame to the face plate (beside the OLED)
        for z in zs:
            inner.append(cyl(2.3, (xc + 1.0, y_in, z), (outline_x(y_in) - 0.5, y_in, z)))
        # foot: the frame's lower bar carried down to the floor, a blind hole for the tray pin
        x_p, y_p = face_pins(P)[0 if sd < 0 else 1]
        inner.append(box(xc, xc + 5.5, y_in - sd * 3.6, y_out + sd * 2.3, ft, zs[0]))
        tools.append(cyl(PIN_R + 0.25, (x_p, y_p, ft - 1.0), (x_p, y_p, ft + PIN_H + 0.4)))
    # OLED side guides (U-channels): the module drops in from above
    pcb_back = og - 1.6 - 1.6
    yb = o.w / 2 + 0.3
    zb0, zb1 = EYE_Z - o.view_cy - 0.3, EYE_Z - o.view_cy + o.h + 0.3
    x_wall = outline_x(yb + 1.8) - WALL - 0.3        # inner face of the tray's front wall beside the guide
    z_open = EYE_Z - FACE_R + 0.3                    # the tray wall ends here (bottom of the face opening)
    for sd in (-1, 1):
        g = fuse(box(pcb_back - 2.0, min(outline_x(yb) - 1.0, x_wall), sd * (yb - 1.0), sd * (yb + 1.8), ft, z_open),
                 box(pcb_back - 2.0, outline_x(yb) - 1.0, sd * (yb - 1.0), sd * (yb + 1.8), z_open - 0.01,
                     min(zb1, EYE_Z + FACE_R)))
        slot = box(pcb_back - 0.15, og + 0.4, sd * (yb - 1.2), sd * yb, zb0, zb1 + 1)
        inner.append(cut(g, slot))
    body = fuse(plate, fuse(*inner).intersect(full), *rings)
    return cut(body, *tools)


# ------------------------------------------------------------------ dome (white) + red accents
SLITS = [(117.6, -34.0, 10.0), (122.2, -30.0, 6.0)]          # (z, x0, x1) side vents, both sides
STRIP = (-31.0, 27.0, 4.0)                                     # top strip x0, x1, half width
REAR_BAR = (116.2, 120.2, 19.0)                                # z0, z1, half width


@lru_cache(None)
def _dome_tm():
    return man_to_trimesh(man_dome(0.0))


def surface_hit(o, d):
    """First hit of the ray o + s d (s > 0) with the outer dome surface."""
    loc, _, _ = _dome_tm().ray.intersects_location([o], [d])
    if not len(loc):
        raise ValueError(f"ray {o} {d} misses the dome")
    return loc[np.argmin(np.linalg.norm(loc - o, axis=1))]


@lru_cache(None)
def shoulder_vents():
    """Triangular vents on the front shoulders: (centre on the surface, outward dir, u, v, side)."""
    out = []
    for sd in (-1, 1):
        d = np.array([0.42, sd * 0.55, 0.72])
        d /= np.linalg.norm(d)
        c = surface_hit(np.array([36.0, sd * 31.0, 127.0]) - 15 * d, d)
        u = np.cross([0, 0, 1], d)
        u /= np.linalg.norm(u)
        v = np.cross(d, u)
        out.append((c, d, u, v, sd))
    return out


@lru_cache(None)
def rear_vents():
    """Elongated hexagonal vents on the rear corners of the dome (as in the reference)."""
    out = []
    for sd in (-1, 1):
        d = np.array([-0.55, sd * 0.70, 0.45])
        d /= np.linalg.norm(d)
        c = surface_hit(np.array([-41.0, sd * 34.0, 124.0]) - 15 * d, d)
        u = np.cross([0, 0, 1], d)
        u /= np.linalg.norm(u)
        v = np.cross(d, u)
        out.append((c, d, u, v, sd))
    return out


def _hex(grow=0.0):
    # pointed top: the opening prints without support when the dome stands open side down
    p = sg.Polygon([(0.0, 7.0), (3.4, 4.0), (3.4, -4.5), (0.0, -7.0), (-3.4, -4.5), (-3.4, 4.0)])
    return p.buffer(grow, join_style=1) if grow else p


def _prism_dir(poly2, c, d, u, v, a0, a1):
    """Extrude a 2-D polygon drawn in (u, v) at centre c along d from a0 to a1."""
    s = extrude(poly2, "xy", a0, a1)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = u, v, d, c
    return place(s, M)


def _tri(scale=1.0, grow=0.0):
    # pointing back-inward like the reference (apex towards the rear)
    pts = [(-9.0, -7.0), (9.0, -7.0), (0.0, 9.0)]
    p = sg.Polygon([(x * scale, y * scale) for x, y in pts])
    return p.buffer(grow, join_style=1) if grow else p


def _strip_fp(grow=0.0):
    x0, x1, w = STRIP
    return extrude(hull2(circle2((x0 + w, 0), w + grow), circle2((x1 - w, 0), w + grow)), "xy", 118, 150)


def _bar_fp(grow=0.0):
    z0, z1, hw = REAR_BAR
    r = (z1 - z0) / 2
    return extrude(hull2(circle2((-hw + r, z0 + r), r + grow), circle2((hw - r, z0 + r), r + grow)), "yz", -70, -40)


RECESS = 1.1         # depth of the accent recesses in the white dome
ACC_IN = 1.0         # accents reach this far below the dome surface (0.1 mm glue gap)
FLANGE_GAP = 0.1     # vent flange sits this far inside the dome wall


def shell_tools(P):
    """Through-cuts of the dome: face notch, side slits, vent openings, and the
    bottom band that the parting-line chamfer ring replaces."""
    tools = [extrude(stadium_yz(FACE_HW, FACE_R, EYE_Z), "yz", 20.0, 70.0)]
    for z, x0, x1 in SLITS:
        # three segments per slit: ~12 mm bridges print cleanly in PETG, one 40 mm bridge does not
        n, post = 3, 2.4
        L = (x1 - x0 - (n - 1) * post) / n
        for k in range(n):
            a = x0 + k * (L + post)
            sl = extrude(hull2(circle2((a + 1.4, z), 1.4), circle2((a + L - 1.4, z), 1.4)), "xz", -60, 60)
            tools.append(sl.cut(box(-40, 40, -40, 40, 100, 140)))
    for c, dd, u, v, sd in shoulder_vents():
        tools.append(_prism_dir(_tri(grow=0.2), c, dd, u, v, -8, 8))
    for c, dd, u, v, sd in rear_vents():
        tools.append(_prism_dir(_hex(grow=0.2), c, dd, u, v, -8, 8))
    tools.append(box(-80, 80, -60, 60, Z_PL - 5, Z_PL + CH))
    return tools


def parting_ring():
    """45 deg chamfer ring at the parting line (shadow line, no flat overhang when
    the dome prints open side down) + a locating lip 3.2 mm inside the tray wall."""
    zc = Z_PL + CH
    w_in = wire_at(0.0, -(WALL + 0.25 + 1.4))
    cone = cq.Solid.makeLoft([wire_at(Z_PL, -CH), wire_at(zc + 0.6, 0.0)], True)
    cham = cone.cut(prism_from_wire(w_in.translate(V(0, 0, Z_PL - 1)), Z_PL - 1, zc + 2))
    lip = prism_from_wire(wire_at(Z_PL - 3.2, -CH), Z_PL - 3.2, Z_PL + 0.01, w_in.translate(V(0, 0, Z_PL - 3.2)))
    # only the face stadium is cut away: beside it the ring carries the dome's front
    # corners down to the bed when the dome prints open side down
    return fuse(cham, lip).cut(extrude(stadium_yz(FACE_HW, FACE_R, EYE_Z), "yz", 20.0, 70.0))


# Snap bumps: the dome's lip carries six small bumps that click into dimples in the tray wall
# (0.2 mm interference while it slides in, 0.15 mm clearance once seated). Sides at x = +-30,
# rear at y = +-22 (clear of the ToF windows in the middle of each wall).
SNAP_R, SNAP_H, SNAP_DZ = 0.9, 0.45, 1.6       # bump radius, height above the lip, centre above the lip bottom


@lru_cache(None)
def snap_points():
    """(xy on the lip's outer face, outward unit normal) for each bump."""
    poly, inner = outline_poly(-CH), outline_poly(-CH - 0.5)
    hits = []
    for x in (30.0, -30.0):
        hits += list(poly.exterior.intersection(sg.LineString([(x, -100), (x, 100)])).geoms)
    for y in (22.0, -22.0):
        g = list(poly.exterior.intersection(sg.LineString([(-100, y), (100, y)])).geoms)
        hits.append(min(g, key=lambda q: q.x))
    out = []
    for q in hits:
        r = inner.exterior.interpolate(inner.exterior.project(q))
        n = np.array([q.x - r.x, q.y - r.y])
        out.append((np.array([q.x, q.y]), n / np.linalg.norm(n)))
    return out


def snap_centres():
    z = Z_PL - 3.2 + SNAP_DZ
    return [np.array([p[0] - n[0] * (SNAP_R - SNAP_H), p[1] - n[1] * (SNAP_R - SNAP_H), z]) for p, n in snap_points()]


def shell_brep(P):
    """B-rep dome for STEP export only (without the shallow accent recesses,
    which are cut in the mesh stage). Slow: several minutes."""
    bumps = [cq.Solid.makeSphere(SNAP_R, V(*c), angleDegrees1=-90, angleDegrees2=90) for c in snap_centres()]
    return fuse(cut(dome_hollow(), *shell_tools(P)), parting_ring(), *bumps)


# ------------------------------------------------------------------ mesh stage
# Booleans between the lofted dome and its offsets are unreliable in OCCT here
# (grown offsets break every later boolean; cuts against shrunk offsets come
# back unchanged after minutes). The white dome and the red accents that hug it
# are therefore finished as meshes with manifold3d, from tessellated offsets.
MESH_PARTS = ("shell", "strip", "rear_bar", "vent_L", "vent_R", "rvent_L", "rvent_R")
MESH_TOL = (0.015, 0.08)


def _man(shape):
    """Manifold from a B-rep using absolute deflection (mm). BRepMesh now and then leaves a
    crack between the faces of an offset solid; another tessellation tolerance nearly always
    closes it."""
    from meshing import shape_to_trimesh, to_manifold
    err = None
    for tol, ang in (MESH_TOL, (0.012, 0.07), (0.02, 0.08), (0.01, 0.06), (0.025, 0.1)):
        try:
            return to_manifold(shape_to_trimesh(shape, tol, ang, absolute=True))
        except ValueError as e:
            err = e
    raise err


@lru_cache(None)
def man_dome(t):
    """Manifold of the dome moved t mm along its normal (t = PROUD: scaled copy). If OCCT
    cannot offset to exactly t, the nearest good offset mesh is moved the last fraction of a
    millimetre along its vertex normals (exact enough on this smooth, convex dome)."""
    if t == PROUD:
        return _man(dome_grown())
    if t == 0:
        return _man(dome_out())
    try:
        return _man(dome_off(t))
    except RuntimeError:
        from meshing import to_manifold
        near = min((-1.0, -2.0, -3.0), key=lambda s: abs(s - t))
        tm = man_to_trimesh(man_dome(near))
        tm = trimesh_offset(tm, t - near)
        return to_manifold(tm)


def trimesh_offset(tm, dt):
    import trimesh
    v = tm.vertices + dt * tm.vertex_normals
    return trimesh.Trimesh(v, tm.faces.copy(), process=False)


def man_to_trimesh(man):
    import trimesh
    mm = man.to_mesh()
    # keep manifold3d's topology as is: trimesh's vertex merging would pinch the odd
    # coincident vertex pair into a non-manifold point (outward normals are already consistent)
    return trimesh.Trimesh(np.asarray(mm.vert_properties)[:, :3].astype(float), np.asarray(mm.tri_verts),
                           process=False)


def shell_man(P):
    m = man_dome(0.0) - man_dome(-SHELL_T)
    for t in shell_tools(P):
        m = m - _man(t)
    m = m + _man(parting_ring())
    import manifold3d as mf
    for c in snap_centres():                           # snap bumps on the lip
        m = m + mf.Manifold.sphere(SNAP_R, 48).translate(list(map(float, c)))
    for fp in (_strip_fp(0.2), _bar_fp(0.2)):          # 1.1 mm recesses for the red strip and rear bar
        m = m - (_man(fp) - man_dome(-RECESS))
    return m


def strip_man(P):
    """Red strip along the top centreline: 1 mm in its recess, 0.8 proud."""
    return (man_dome(PROUD) ^ _man(_strip_fp())) - man_dome(-ACC_IN)


def rear_bar_man(P):
    """Red bar across the back, above the parting line."""
    return (man_dome(PROUD) ^ _man(_bar_fp())) - man_dome(-ACC_IN)


def vent_man(P, side, rear=False):
    """Red vent insert: fills its opening (0.8 proud), a 0.9 mm flange under the
    dome wall, through-slots. Glued from inside. Front shoulders: triangles with
    three slots; rear corners: elongated hexagons with two slots."""
    c, d, u, v, sd = [s for s in (rear_vents() if rear else shoulder_vents()) if s[4] == side][0]
    shape = _hex if rear else _tri
    fill = man_dome(PROUD) ^ _man(_prism_dir(shape(), c, d, u, v, -5, 8))
    flange = man_dome(-(SHELL_T + FLANGE_GAP)) ^ _man(_prism_dir(shape(grow=1.6), c, d, u, v, -5, 8))
    body = (fill + flange) - man_dome(-(SHELL_T + 1.0))
    body = body ^ _man(box(-200, 200, -200, 200, Z_PL + CH + 1.0, 300))   # never below the parting ring
    body = body - (_inner_keepout() ^ man_dome(-SHELL_T))   # trim the inside part around the electronics
    if rear:
        slots = [sg.box(uu - 0.7, -4.0, uu + 0.7, 4.0) for uu in (-1.3, 1.3)]
    else:
        slots = [sg.box(uu - 0.9, -4.5, uu + 0.9, 3.5 - 1.6 * abs(uu)) for uu in (-4.2, 0.0, 4.2)]
    for s in slots:
        body = body - _man(_prism_dir(s, c, d, u, v, -10, 10))
    return body


@lru_cache(None)
def _inner_keepout(g=0.7):
    """Internal parts that come close to the dome (face module, cameras, OLED, Pi 5, battery
    holder + cell), grown by about g mm (union of shifted copies). The vent inserts' flanges
    are trimmed against it where they reach into the cavity."""
    from meshing import shape_to_trimesh, to_manifold
    P = load()
    items = [(face_module(P), np.eye(4))]
    items += [(s, M) for n, (s, M, kind) in body_components(P).items()
              if n in ("pi5", "oled", "cam_L", "cam_R", "bat_holder", "cell")]
    out = None
    for s, M in items:
        m = to_manifold(shape_to_trimesh(s, 0.1, 0.3)).transform(np.asarray(M, float)[:3, :4])
        for dv in ((0, 0, 0), (g, 0, 0), (-g, 0, 0), (0, g, 0), (0, -g, 0), (0, 0, g), (0, 0, -g)):
            mm = m.translate(list(map(float, dv)))
            out = mm if out is None else out + mm
    return out


def mesh_part(P, name):
    f = {"shell": shell_man, "strip": strip_man, "rear_bar": rear_bar_man,
         "vent_L": lambda P: vent_man(P, 1), "vent_R": lambda P: vent_man(P, -1),
         "rvent_L": lambda P: vent_man(P, 1, rear=True), "rvent_R": lambda P: vent_man(P, -1, rear=True)}[name]
    return man_to_trimesh(f(P))


# ------------------------------------------------------------------ registry
def body_parts(P):
    """name -> shape (B frame)."""
    parts = {"tray": tray(P), "face": face_module(P)}
    parts.update({n: None for n in MESH_PARTS})        # mesh-only (see mesh_part)
    for w in ("L", "R", "B"):
        parts[f"tof_frame_{w}"] = tof_frame(P, w)
    return parts


def body_components(P):
    """name -> (shape, M, kind)."""
    hold, cell = battery_holder(P)
    out = {
        "pi5": (C.pi5(P), pi_M(P), "pi5"),
        "oled": (C.oled13(P), oled_M(P), "oled"),
        "cam_L": (C.ov9281(P), cam_M(P, 1), "cam"),
        "cam_R": (C.ov9281(P), cam_M(P, -1), "cam"),
        "bat_holder": (hold, np.eye(4), "bat_holder"),
        "cell": (cell, np.eye(4), "cell_18650"),
    }
    for w in ("L", "R", "B"):
        out[f"tof_{w}"] = (C.vl53(P), tof_M(P, w), "tof")
    return out


def body_fasteners(P):
    """(shape, M, kind) in B."""
    ft = floor_top(P)
    out = []
    for (x, y) in pi_holes(P):
        out.append((C.socket_screw(2.5, 8, 4.5, 2.5), T(x, y, ft + PI_STANDOFF + P.pi.pcb_t), "M2.5x8_socket"))
    return out
