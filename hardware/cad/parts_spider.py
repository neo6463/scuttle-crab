"""SCUTTLE v3 — Agile 6-leg spider leg system for the v2 compact beetle body.

Reuses the v2 dome shell, face module, electronics, red body accents, and
hip yaw-axis layout (body_v2.LAYOUT) unchanged.  Replaces the bulky v2
hangers and crab legs with sleek, lightweight, high-arched 2-DOF spider legs
powered by 12x TowerPro MG90S servos:

  body (tray_v3) --(3x M3x8 csk)--> hip_mount (static, holds upright Yaw MG90S)
       --(yaw horn on coxa_cap + 623ZZ bearing in coxa lower arm)--> coxa + coxa_cap
       (coxa holds the vertical-body Lift MG90S, shaft horizontal +Y at z_L=9.0)
       --(lift horn on femur_horn + 623ZZ bearing in femur_pivot)--> leg
       leg = femur_horn + femur_pivot + spider_tibia (+ knee_accent) + TPU foot_cap

Every joint is double-supported (horn on one side, 623ZZ ball bearing on the
opposite coaxial side), and every printed part prints flat/on-side with zero
supports.
"""
from __future__ import annotations

import math

import cadquery as cq
import numpy as np
import shapely.geometry as sg
from cadquery import Vector as V

import body_v2 as B
import components as C
from geom import (
    Rx, Ry, Rz, T,
    box, circle2, cut, cyl, extrude, fuse, hexprism, hull2, place, rect2,
    rot_about, slot2, teardrop2, union2,
)

KNEE_NUT_SINK = 2.5    # depth of nyloc hex pocket in femur_pivot (outer face)
CLEVIS_CB_DEPTH = 2.5  # depth of M3 socket-head counterbore in femur_horn

# Tray-to-hip_mount interface in Pod frame P
INS_PTS_V3 = ((-26.0, -6.0), (-26.0, 6.0), (-13.0, 0.0))  # 3x M3x4 short inserts in triangle
SLOT_X_V3 = -34.5                                          # servo-cable slot centre X in P
SLOT_HW_V3 = 4.5                                           # cable slot half-length along P-Y

# Coxa_cap to coxa interface in Pod frame P (on -Y back rail, clear of tibia & cable)
CAP_BOLT_PTS = ((20.5, -13.6), (30.0, -13.6))


class SpiderParams(B.ParamsV2):
    """v3 Spider kinematic parameters with v2 body/hip-layout compatibility."""

    @property
    def upper_arm_z(self):
        # Anchors body_v2.floor_z(P) = Z0 + upper_arm_z[1] = 57.5 + 36.1 = 93.600 mm
        # so tray_v3 aligns identically with the v2 dome shell and face module.
        return (30.8, 36.1)

    @property
    def lower_arm_z(self):
        top = -self.pod.yaw_floor - self.fit.rot_gap
        return (top - self.pod.arm_t, top)

    @property
    def lift_y_b(self) -> float:
        """Lift servo case-bottom Y in P, symmetric for femur_horn & femur_pivot."""
        s, h, f, p = self.servo, self.horn, self.fit, self.pod
        plate_in_h = (s.H_total + 0.1) - h.arm_t
        plate_out_h = plate_in_h + p.femur_t
        plate_in_p = -(f.rot_gap + p.back_plate + f.rot_gap)
        plate_out_p = plate_in_p - p.femur_t
        return -0.5 * (plate_out_h + plate_out_p)

    @property
    def femur_y(self):
        s, h, f, p = self.servo, self.horn, self.fit, self.pod
        yb = self.lift_y_b
        h_in = yb + (s.H_total + 0.1) - h.arm_t
        h_out = h_in + p.femur_t
        p_in = yb - (f.rot_gap + p.back_plate + f.rot_gap)
        p_out = p_in - p.femur_t
        return (h_in, h_out), (p_in, p_out)


def load() -> SpiderParams:
    P = B.load()
    P.__class__ = SpiderParams
    P.pod.c = 28.0
    P.pod.z_L = 9.0
    P.pod.foot = (22.0, -66.5)
    P.pod.knee = (44.0, 24.0)
    P.pod.yaw_floor = 4.5
    P.pod.arm_t = 5.0
    P.pod.back_plate = 4.5
    P.pod.femur_t = 5.0
    P.pod.tibia_t = 7.0
    P.pod.cap_wall = 1.6
    P.pod.cap_sole = 2.5
    P.pod.cap_len = 14.0
    P.pod.yaw_min = -70.0
    P.pod.yaw_max = 70.0
    P.pod.lift_min = -30.0
    P.pod.lift_max = 68.0
    return P


# ------------------------------------------------------------------ transforms


def yaw_servo_T(P):
    """Static upright Yaw MG90S at Pod origin (0, 0, 0), shaft +Z, case along -X."""
    return np.eye(4)


def lift_servo_T(P):
    """Vertical-body Lift MG90S in coxa frame P: shaft along +Y at (c=27, y_b, z_L=9),
    long 22.8 mm case extending UPWARD (z=2.9..25.7, cable exit at top z=25.7..28.7)."""
    return T(P.pod.c, P.lift_y_b, P.pod.z_L) @ Rx(-90) @ Rz(90)


def yaw_horn_T(P):
    """Yaw horn fixed under coxa_cap, arm pointing radially outward (+X)."""
    return T(0.0, 0.0, P.servo.H_total + 0.1)


def lift_horn_T(P):
    """Lift horn on lift spline, horizontal arm pointing +X in Lift frame L."""
    (h_in, _), _ = P.femur_y
    horn_top = h_in + P.horn.arm_t
    return T(P.pod.c, horn_top, P.pod.z_L) @ Rx(-90)


def lift_rot(P, alpha_deg):
    """Rotation about the lift axis (c, 0, z_L) in P; +alpha raises the foot."""
    return rot_about((P.pod.c, 0.0, P.pod.z_L), (0.0, 1.0, 0.0), -alpha_deg)


def clevis_bolts(P):
    """Two horizontal M3 clamping bolt centres (x, z) in Lift frame L."""
    return (31.5, 4.8), (31.5, -4.8)


# ------------------------------------------------------------------ hip_mount (static, P frame)


def hip_mount(P):
    """Slimmed static spider hip mount bolted under tray_v3 (3x M3x8 csk into M3x4 inserts).
    Holds the upright Yaw MG90S and provides the coaxial lower M3 pivot insert.
    Printed lying on its -Y face with zero supports."""
    s, f, p, I = P.servo, P.fit, P.pod, P.ins
    x0, x1, xc = C.servo_frame_x(P)
    w = s.W / 2.0
    ua0, ua1 = P.upper_arm_z  # (30.8, 36.1)
    zb = -p.yaw_floor         # -4.5

    # Top mounting flange flush with tray floor underside (z = 36.1)
    flange_2d = hull2(
        circle2((-26.8, -6.5), 3.4), circle2((-26.8, 6.5), 3.4),
        circle2((-12.7, -3.4), 3.4), circle2((-12.7, 3.4), 3.4),
    )
    flange = extrude(flange_2d, "xy", 29.8, ua1)

    # Inboard structural web (hollowed later for cable + weight reduction)
    web = box(-30.0, -21.8, -9.9, 9.9, zb, 30.0)

    # Servo cradle side walls (2.0 mm thick, between z = -4.5 and 18.5)
    y_in = w + f.servo        # 6.4
    y_out = y_in + 2.0        # 8.4
    side_p = box(-21.8, 9.8, y_in, y_out, zb, s.H_tab)
    side_m = box(-21.8, 9.8, -y_out, -y_in, zb, s.H_tab)

    # Bottom pivot floor under yaw servo (z = -4.5 .. 0.0)
    bot_2d = sg.Polygon([
        (-21.8, -y_out), (6.5, -y_out), (11.5, -4.4),
        (11.5, 4.4), (6.5, y_out), (-21.8, y_out),
    ])
    bot_floor = extrude(bot_2d, "xy", zb, 0.0)

    # Inboard servo tab ledge + compact outer servo tab post (overlaps side walls to avoid corner edge)
    tab_in = box(-21.8, x0 - f.servo, -y_out, y_out, 0.0, s.H_tab)
    tab_out_2d = sg.Polygon([
        (x1 + f.servo - 0.5, -6.6), (11.5, -4.3), (11.5, 4.3), (x1 + f.servo - 0.5, 6.6),
    ])
    tab_out = extrude(tab_out_2d, "xy", 0.0, s.H_tab)

    gus_in = extrude(sg.Polygon([(-21.9, 29.8), (-16.0, 29.8), (-21.9, 23.9)]), "xz", -y_out, y_out)

    body = fuse(flange, web, side_p, side_m, bot_floor, tab_in, tab_out, gus_in)

    up_dir = (0.0, 1.0)
    tools = [
        # Yaw servo pocket (open top above 18.5)
        box(x0 - f.servo, x1 + f.servo, -y_in, y_in, -0.01, s.H_tab + 1.0),
        # Yaw tab pilot slots (vertical along Z)
        *[extrude(slot2((xc + sx * s.hole_pitch / 2.0, 0.0), f.m2_pilot / 2.0, 0.6), "xy",
                  s.H_tab - 8.5, s.H_tab + 1.0) for sx in (-1, 1)],
        # Vertical screwdriver access hole through top flange over inboard yaw tab screw (-19.2, 0)
        extrude(teardrop2((xc - s.hole_pitch / 2.0, 0.0), 2.3, up_dir), "xy", 22.0, ua1 + 1.0),
        # 3x M3x4 short heat-set inserts + M3x8 screw shank clearance
        *[extrude(teardrop2((ix, iy), I.m3_short_d / 2.0, up_dir), "xy", ua1 - I.m3_short_L - 0.5, ua1 + 1.0)
          for (ix, iy) in INS_PTS_V3],
        *[extrude(teardrop2((ix, iy), f.m3_clear / 2.0, up_dir), "xy", ua1 - 6.5, ua1 + 1.0)
          for (ix, iy) in INS_PTS_V3],
        # Bottom pivot M3x4 insert (from z = -4.5 up 4.3 mm)
        extrude(teardrop2((0.0, 0.0), I.m3_short_d / 2.0, up_dir), "xy", zb - 0.5, zb + I.m3_short_L + 0.3),
        # Tall central cable + lightening window through inboard web (keeps twin 4.7 mm side pillars)
        extrude(rect2(-5.2, 5.2, 0.5, 25.0), "yz", -31.0, x0 - f.servo + 0.5),
    ]
    return cut(body, *tools)


def hip_mount_points(P):
    ua1 = P.upper_arm_z[1]
    return dict(
        ins=[(x, y, ua1) for (x, y) in INS_PTS_V3],
        slot=(SLOT_X_V3, 0.0, ua1),
    )


def hip_mount_fasteners(P):
    """3x M3x4 inserts in hip_mount + 3x M3x8 CSK screws from inside tray_v3."""
    ua1 = P.upper_arm_z[1]
    out = []
    for (x, y) in INS_PTS_V3:
        out.append((C.insert(4.6, P.ins.m3_short_L), T(x, y, ua1), "M3_insert_short"))
        out.append((B.csk_screw(3, 8), T(x, y, ua1 + B.FLOOR_T - B.CSK_SINK), "M3x8_csk"))
    return out


# ------------------------------------------------------------------ coxa_cap (coxa group, P frame)


def coxa_cap(P):
    """Rotating upper yaw-horn bridge (z = 30.8..35.3 in P).
    Clamps onto yaw_horn (+X) with 2x M2x6 screws and angles back to the -Y
    rail of coxa (y = -13.6) with 2x M3x8 CSK screws, staying completely clear
    of spider_tibia (y = +-3.5) at all lift angles. Prints flat on top face."""
    f, h = P.fit, P.horn
    z0, z1 = 30.8, 35.3
    (b0x, b0y), (b1x, b1y) = CAP_BOLT_PTS

    # Slim horn hub (x <= 17.5 around y=0) + angled bridge into -Y rail pad
    hub = hull2(circle2((0.0, 0.0), 6.8), circle2((15.5, 0.0), 4.0))
    bridge = hull2(circle2((12.0, -1.0), 3.6), circle2((b0x, b0y), 3.8))
    pad = hull2(circle2((b0x, b0y), 3.8), circle2((b1x, b1y), 3.8))
    body = extrude(union2(hub, bridge, pad), "xy", z0, z1)

    horn_outline = hull2(
        circle2((0.0, 0.0), max(h.w_root, h.hub_d) / 2.0 + 0.25),
        circle2((h.arm_len - h.w_tip / 2.0, 0.0), h.w_tip / 2.0 + 0.25),
    )
    r_csk_top = B.CSK_SEAT_R + 0.25
    tools = [
        cyl(3.0, (0.0, 0.0, z0 - 1.0), (0.0, 0.0, z1 + 1.0)),
        extrude(horn_outline, "xy", z0 - 0.1, z0 + h.arm_t + 0.05),
        *[extrude(slot2((r, 0.0), f.m2_clear / 2.0, 0.4, 0.0), "xy", z0 - 1.0, z1 + 1.0) for r in h.hole_r],
        extrude(slot2((12.0, 0.0), 2.1, 2.4, 0.0), "xy", z1 - 1.6, z1 + 1.0),
        *[cyl(f.m3_clear / 2.0, (bx, by, z0 - 1.0), (bx, by, z1 + 1.0)) for (bx, by) in CAP_BOLT_PTS],
        *[cq.Solid.makeCone(r_csk_top, f.m3_clear / 2.0, r_csk_top - f.m3_clear / 2.0,
                            V(bx, by, z1 + 0.25), V(0, 0, -1)) for (bx, by) in CAP_BOLT_PTS],
    ]
    return cut(body, *tools)


# ------------------------------------------------------------------ coxa (coxa group, P frame)


def coxa(P):
    """Compact spider shoulder rotating in yaw (P frame).
    Holds the lower 623ZZ yaw bearing and the upright Lift MG90S servo
    (shaft at z_L = 9.0, case extending up to 25.7). Prints upright, zero supports."""
    s, f, p, I = P.servo, P.fit, P.pod, P.ins
    la0, la1 = P.lower_arm_z                 # (-10.0, -5.0)
    yb = P.lift_y_b                          # -12.65
    y_back0 = yb - f.rot_gap - p.back_plate  # -17.65
    y_back1 = yb - f.rot_gap                 # -13.15
    y_tab = yb + s.H_tab                     # +5.85

    # Lift servo pocket in P (shaft along +Y at (c=28, z_L=9), case upward z=2.9..25.7)
    sx0, sx1 = p.c - s.W / 2.0, p.c + s.W / 2.0         # 21.9 .. 34.1
    sz0, sz1 = p.z_L - s.e_shaft, p.z_L + (s.L - s.e_shaft)  # 2.9 .. 25.7
    szc = 0.5 * (sz0 + sz1)                             # 14.3
    px0, px1 = sx0 - f.servo, sx1 + f.servo             # 21.6 .. 34.4
    pz0, pz1 = sz0 - f.servo, sz1 + f.servo             # 2.6 .. 26.0
    wx0, wx1 = 19.2, 36.6                               # slim 2.4 mm / 2.2 mm X walls

    # 1. Slim lower bearing arm (z = -10.0..-5.0)
    arm_2d = hull2(circle2((0.0, 0.0), 8.2), circle2((23.0, -3.0), 5.5), circle2((32.5, -3.0), 4.0))
    lo_arm = extrude(arm_2d, "xy", la0, la1)

    # 2. Back wall (y = -17.65..-13.15) with 45-deg self-supporting bottom chamfer
    back_wall = extrude(
        sg.Polygon([(wx0, la0 + 4.5), (wx1, la0 + 4.5), (wx1, 30.8), (wx0, 30.8)]),
        "xz", y_back0, y_back1 + 0.01,
    )
    back_cham = extrude(
        sg.Polygon([(y_back0, la0 + 4.5), (y_back1 + 0.01, la0), (y_back1 + 0.01, la0 + 4.5)]),
        "yz", wx0, wx1,
    )

    # 3. Side walls wrapping servo X sides (y = -13.15..+3.2)
    side_in = box(wx0, px0 + 0.05, y_back1 - 0.05, 3.2, la0, 30.8)
    side_out = box(px1 - 0.05, wx1, y_back1 - 0.05, 3.2, la0, 30.8)

    # 4. Top -Y cap rail above servo back wall (z = 26.2..30.8, y = -17.4..-9.8) for coxa_cap bolts
    (b0x, b0y), (b1x, b1y) = CAP_BOLT_PTS
    top_rail = extrude(hull2(circle2((b0x, b0y), 3.8), circle2((b1x, b1y), 3.8)), "xy", 26.2, 30.8)

    # 5. Upper & lower lift-servo tab posts (bridged between side_in and side_out)
    post_top = box(21.4, 34.6, -4.0, y_tab, 25.8, 30.8)
    post_bot = box(21.4, 34.6, -4.0, y_tab, la0, 2.8)

    body = fuse(lo_arm, back_wall, back_cham, side_in, side_out, top_rail, post_top, post_bot)

    up_z = (0.0, 1.0)
    tools = [
        # Lower 623ZZ bearing pocket + lip hole
        cyl(f.bearing_d / 2.0, (0.0, 0.0, la0 - 0.1), (0.0, 0.0, la0 + P.bearing.B)),
        cyl(f.lip_hole / 2.0, (0.0, 0.0, la0 + P.bearing.B - 0.1), (0.0, 0.0, la1 + 0.1)),
        # Lift servo cavity (open on +Y side)
        box(px0, px1, yb - f.rot_gap, y_tab + 10.0, pz0, pz1),
        # Lift servo tab pilot slots (along -Y at z = 0.4 and z = 28.2)
        *[extrude(slot2((p.c, szc + sz * s.hole_pitch / 2.0), f.m2_pilot / 2.0, 0.5, 90.0), "xz",
                  y_tab - 7.5, y_tab + 1.0) for sz in (-1, 1)],
        # Coaxial M3x4 insert in back wall for lift bearing pivot (z_L = 9.0)
        extrude(teardrop2((p.c, p.z_L), I.m3_short_d / 2.0, up_z), "xz",
                y_back0 - 0.2, y_back0 + I.m3_short_L + 0.4),
        # 2x M3x4 inserts in top -Y rail for coxa_cap bolts + shank clearance
        *[cyl(I.m3_short_d / 2.0, (bx, by, 30.8 - I.m3_short_L - 0.5), (bx, by, 31.2))
          for (bx, by) in CAP_BOLT_PTS],
        *[cyl(f.m3_clear / 2.0, (bx, by, 26.0), (bx, by, 31.2)) for (bx, by) in CAP_BOLT_PTS],
        # Top cable exit channel (servo cable exits z=25.7..28.7, y=-8.65, exits inboard past wx0)
        box(wx0 - 1.0, 31.5, -10.2, -5.0, pz1 - 0.4, 31.2),
        # Back-wall lightening window above lift pivot (z = 16.5..24.5, clear of inserts & pivot boss)
        extrude(hull2(circle2((25.0, 20.5), 2.8), circle2((31.0, 20.5), 2.8)), "xz", y_back0 - 1.0, y_back1 + 1.0),
    ]
    return cut(body, *tools)


# ------------------------------------------------------------------ femur clevis (L frame)


def femur_profile(P):
    b1, b2 = clevis_bolts(P)
    return hull2(circle2((0.0, 0.0), 8.2), circle2(b1, 5.4), circle2(b2, 5.4))


def femur_horn(P):
    """Horizontal horn-side clevis cheek in Lift frame L (y = h_in..h_out). Prints flat, zero supports."""
    p, f, h = P.pod, P.fit, P.horn
    (h_in, h_out), _ = P.femur_y
    b1, b2 = clevis_bolts(P)
    plate = extrude(femur_profile(P), "xz", h_in, h_out)
    bosses = [cyl(4.2, (k[0], h_in + 0.01, k[1]), (k[0], p.tibia_t / 2.0, k[1])) for k in (b1, b2)]
    part = fuse(plate, *bosses)

    horn_outline = hull2(
        circle2((0.0, 0.0), max(h.w_root, h.hub_d) / 2.0 + 0.25),
        circle2((h.arm_len - h.w_tip / 2.0, 0.0), h.w_tip / 2.0 + 0.25),
    )
    tools = [
        cyl(3.0, (0.0, h_in - 1.0, 0.0), (0.0, h_out + 1.0, 0.0)),
        extrude(horn_outline, "xz", h_in - 0.1, h_in + h.arm_t + 0.05),
        *[extrude(slot2((r, 0.0), f.m2_clear / 2.0, 0.4, 0.0), "xz",
                  h_in - 1.0, h_out + 1.0) for r in h.hole_r],
        *[cyl(f.m3_clear / 2.0, (k[0], p.tibia_t / 2.0 - 1.0, k[1]), (k[0], h_out + 1.0, k[1])) for k in (b1, b2)],
        *[cyl(3.0, (k[0], h_out - CLEVIS_CB_DEPTH, k[1]), (k[0], h_out + 1.0, k[1])) for k in (b1, b2)],
    ]
    return cut(part, *tools)


def femur_pivot(P):
    """Horizontal bearing-side clevis cheek in Lift frame L (y = p_out..p_in). Prints flat, zero supports."""
    p, f, b = P.pod, P.fit, P.bearing
    _, (p_in, p_out) = P.femur_y
    b1, b2 = clevis_bolts(P)
    plate = extrude(femur_profile(P), "xz", p_out, p_in)
    bosses = [cyl(4.2, (k[0], p_in - 0.01, k[1]), (k[0], -p.tibia_t / 2.0, k[1])) for k in (b1, b2)]
    part = fuse(plate, *bosses)
    # Weight-saving triangular pocket in central web between bearing and clamping bolts
    web_hole = sg.Polygon([(9.5, 0.0), (24.0, 3.8), (24.0, -3.8)])
    tools = [
        cyl(f.bearing_d / 2.0, (0.0, p_out - 0.1, 0.0), (0.0, p_out + b.B, 0.0)),
        cyl(f.lip_hole / 2.0, (0.0, p_out + b.B - 0.1, 0.0), (0.0, p_in + 0.1, 0.0)),
        extrude(web_hole, "xz", p_out - 1.0, p_in + 1.0),
        *[cyl(f.m3_clear / 2.0, (k[0], -p.tibia_t / 2.0 + 1.0, k[1]), (k[0], p_out - 1.0, k[1])) for k in (b1, b2)],
        *[hexprism(5.7, (k[0], p_out - 0.1, k[1]), (k[0], p_out + KNEE_NUT_SINK, k[1]), rot=0.0)
          for k in (b1, b2)],
    ]
    return cut(part, *tools)


# ------------------------------------------------------------------ spider_tibia & knee_accent (L frame)


def _ankle_axis(P):
    """Straight ankle direction from (28.5, -51.5) down to foot (22.0, -66.5)."""
    A = np.array([28.5, -51.5], float)
    F = np.array(P.pod.foot, float)
    u = (F - A) / np.linalg.norm(F - A)
    n = np.array([-u[1], u[0]])
    E = F - u * P.pod.cap_sole
    return A, F, u, n, E


def _knee_chevron_2d(grow=0.0):
    """Sleek red chevron accent polygon on the spider knee crest in Lift XZ."""
    p = sg.Polygon([(37.0, 17.5), (44.0, 22.8), (47.2, 15.0), (42.5, 16.5)])
    return p.buffer(grow, join_style=2) if grow else p


def spider_tibia(P):
    """Sculpted slim high-arched spider femur+tibia monolith in Lift frame L (y = +-3.5).
    Root points stay >= 24.0 mm from O=(0,0) so it sweeps cleanly past coxa at +75 deg.
    Includes truss lightening slots and dual-side knee accent recesses. Prints flat, zero supports."""
    p, f = P.pod, P.fit
    b1, b2 = clevis_bolts(P)
    A, F, u, n, E = _ankle_axis(P)
    ht = p.tibia_t / 2.0  # 3.5

    # Root clevis pad around horizontal bolts (28.0, +-5.2)
    root = hull2(circle2(b1, 5.4), circle2(b2, 5.4))

    # Swept spider femur arch rising to bold knee crest K=(44, 24)
    femur_segs = [
        hull2(circle2(b1, 5.4), circle2(b2, 5.4), circle2((37.5, 14.0), 5.2)),
        hull2(circle2((37.5, 14.0), 5.2), circle2((44.0, 24.0), 5.8)),
    ]

    # Graceful outward-bowed tapered spider tibia down to ankle A
    arch_nodes = [
        ((44.0, 24.0), 5.8),
        ((49.0, 5.0), 4.9),
        ((47.5, -14.0), 4.4),
        ((40.0, -36.0), 3.8),
        (tuple(A), 3.5),
    ]
    tibia_segs = [hull2(circle2(c0, r0), circle2(c1, r1))
                  for (c0, r0), (c1, r1) in zip(arch_nodes[:-1], arch_nodes[1:])]

    # Straight ankle tenon for TPU foot_cap (width 7.0 mm = +-3.5 mm along n)
    w_ank = 3.5
    E2 = A - u * 1.0
    ankle = sg.Polygon([E2 + n * w_ank, E + n * w_ank, E - n * w_ank, E2 - n * w_ank])

    outline = union2(root, *femur_segs, *tibia_segs, ankle)
    part = extrude(outline, "xz", -ht, ht)

    # Truss lightening slots + bolt holes + keep >= 24.0 mm clearance arc from O=(0,0)
    truss_fem = hull2(circle2((33.5, 5.5), 1.6), circle2((38.0, 13.0), 1.4))
    truss_tib1 = hull2(circle2((45.5, 5.5), 1.6), circle2((45.0, -11.0), 1.5))
    truss_tib2 = hull2(circle2((43.0, -19.0), 1.3), circle2((37.5, -34.0), 1.1))
    chev_rec = _knee_chevron_2d(grow=0.1)

    tools = [
        # Trim any root inner edge closer than 25.2 mm to O=(0,0) (clears coxa at +68 deg)
        cyl(25.2, (0.0, -ht - 1.0, 0.0), (0.0, ht + 1.0, 0.0)),
        *[cyl(f.m3_clear / 2.0, (k[0], -ht - 1.0, k[1]), (k[0], ht + 1.0, k[1])) for k in (b1, b2)],
        extrude(truss_fem, "xz", -ht - 1.0, ht + 1.0),
        extrude(truss_tib1, "xz", -ht - 1.0, ht + 1.0),
        extrude(truss_tib2, "xz", -ht - 1.0, ht + 1.0),
        extrude(chev_rec, "xz", ht - 0.8, ht + 0.5),
        extrude(chev_rec, "xz", -ht - 0.5, -ht + 0.8),
    ]
    return cut(part, *tools)


def knee_accent(P):
    """Red PETG knee chevron insert (2 per leg, 1.1 mm thick: 0.7 in recess + 0.4 proud)."""
    ht = P.pod.tibia_t / 2.0
    return extrude(_knee_chevron_2d(), "xz", ht - 0.7, ht + 0.4)


def foot_cap(P):
    """Sleek domed TPU claw boot over the tapered spider ankle. Prints upright sole-down."""
    p = P.pod
    A, F, u, n, E = _ankle_axis(P)
    w = p.cap_wall
    hb = 3.5                  # half-width of ankle tenon along n
    hy = p.tibia_t / 2.0      # 3.5
    H = p.cap_sole + p.cap_len
    ch = 2.4                  # generous chamfered toe tip for smooth floor & stair rolling
    prof_b = sg.Polygon([(-hb - w + ch, 0.0), (hb + w - ch, 0.0), (hb + w, ch),
                         (hb + w, H), (-hb - w, H), (-hb - w, ch)])
    prof_y = sg.Polygon([(-hy - w + ch, 0.0), (hy + w - ch, 0.0), (hy + w, ch),
                         (hy + w, H), (-hy - w, H), (-hy - w, ch)])
    s1 = extrude(prof_b, "xz", -hy - w - 1.0, hy + w + 1.0)
    s2 = extrude(prof_y, "yz", -hb - w - 1.0, hb + w + 1.0)
    outer = s1.intersect(s2)
    cav = box(-hb - 0.15, hb + 0.15, -hy - 0.15, hy + 0.15, p.cap_sole, H + 1.0)
    cap = cut(outer, cav)
    M = np.eye(4)
    M[:3, 0] = (n[0], 0.0, n[1])
    M[:3, 1] = (0.0, 1.0, 0.0)
    M[:3, 2] = (-u[0], 0.0, -u[1])
    M[:3, 3] = (F[0], 0.0, F[1])
    return place(cap, M), cap, M


# ------------------------------------------------------------------ tray_v3 (B frame)


def floor_features_v3(P):
    """B-frame xy of: 18x hip_mount screw holes, 6x cable slots ((x,y), angle)."""
    scr, slots = [], []
    for leg in P.LEGS:
        hp = hip_mount_points(P)
        scr += [p[:2] for p in B._to_B(P, leg, hp["ins"])]
        (sx, sy, _), = B._to_B(P, leg, [hp["slot"]])
        slots.append(((sx, sy), P.yaw_axis(leg)[1]))
    return scr, slots


def tray_v3(P):
    """Updated v2 grey tray: identical shell/face/electronics/ToF layout, with floor
    mounting holes and cable slots adapted for the 6x static spider hip_mounts."""
    fz, ft = B.floor_z(P), B.floor_top(P)
    outer = B.tray_out(fz)
    pocket = B.prism_from_wire(B.wire_at(ft, -B.WALL), ft, B.Z_PL + 1)
    body = outer.cut(pocket)
    adds, tools = [], []

    # Pi 5 standoffs (M2.5 self-tap, pilot 2.2)
    for (x, y) in B.pi_holes(P):
        adds.append(cyl(2.75, (x, y, ft - 0.5), (x, y, ft + B.PI_STANDOFF)))
        tools.append(cyl(P.fit.m25_pilot / 2.0, (x, y, ft - 2.0), (x, y, ft + B.PI_STANDOFF + 1.0)))

    # 18650 battery holder ribs (kept clear of both screw holes and cable slots)
    x0, x1, y0, y1, _, _ = B.bat_box(P)
    scr, slots = floor_features_v3(P)
    slot_pts = [(sx + d * math.cos(math.radians(a + 90.0)), sy + d * math.sin(math.radians(a + 90.0)))
                for (sx, sy), a in slots for d in (-2.5, 0.0, 2.5)]
    clear_pts = scr + slot_pts
    for (a0, a1, b0, b1) in ((x0 + 6, x1 - 6, y0 - 1.9, y0 - 0.3), (x0 + 6, x1 - 6, y1 + 0.3, y1 + 1.9),
                             (x0 - 1.9, x0 - 0.3, y0 + 3, y1 - 3), (x1 + 0.3, x1 + 1.9, y0 + 3, y1 - 3)):
        for (s0, s1) in B._rib_segments(a0, a1, b0, b1, clear_pts, min_len=min(4.0, a1 - a0)):
            adds.append(box(s0, s1, b0, b1, ft - 0.5, ft + 3.0))

    # ToF guides + windows + red-frame recesses
    t = P.tof
    for w in ("L", "R", "B"):
        M = B.tof_M(P, w)
        for sy in (-1, 1):
            blk = box(-t.sensor_x - 0.01, -t.sensor_x + t.w, sy * (t.h / 2.0 + 0.3), sy * (t.h / 2.0 + 2.3),
                      -t.t - 2.5, 0.2)
            lip = box(-t.sensor_x - 0.01, -t.sensor_x + t.w, sy * (t.h / 2.0 - 0.4), sy * (t.h / 2.0 + 2.3),
                      -t.t - 2.5, -t.t - 0.15)
            adds.append(place(fuse(blk, lip), M))
        win, rec = B.tof_window_tools(P, w)
        tools += [win, rec]

    # Snap dimples for the white dome
    for c in B.snap_centres():
        tools.append(cq.Solid.makeSphere(B.SNAP_R + 0.15, V(*c), angleDegrees1=-90, angleDegrees2=90))

    # 18x M3x8 CSK hip_mount screws + 6x servo-cable slots
    for (x, y) in scr:
        tools.append(cyl(P.fit.m3_clear / 2.0, (x, y, fz - 1.0), (x, y, ft + 1.0)))
        r0 = B.CSK_SEAT_R + 0.5
        tools.append(cq.Solid.makeCone(r0, P.fit.m3_clear / 2.0, r0 - P.fit.m3_clear / 2.0,
                                       V(x, y, ft + 0.5), V(0, 0, -1)))
    for (x, y), a in slots:
        sl = extrude(slot2((0.0, 0.0), 2.0, SLOT_HW_V3 - 2.0, 90.0), "xy", fz - 1.0, ft + 1.0)
        tools.append(place(sl, T(x, y, 0.0) @ Rz(a)))

    # Face stadium notch + OLED drop-in notch + face locating pins
    tools.append(extrude(B.stadium_yz(B.FACE_HW, B.FACE_R, B.EYE_Z), "yz", 20.0, 70.0))
    og = B.oled_glass_x(P)
    o = P.oled
    tools.append(box(og - 1.6 - 1.6 - 1.2, B.outline_x(o.w / 2.0 + 0.5) - B.WALL, -(o.w / 2.0 + 0.5),
                     o.w / 2.0 + 0.5, B.EYE_Z - o.view_cy - 0.1, ft + 0.01))
    for (x, y) in B.face_pins(P):
        adds.append(cyl(B.PIN_R, (x, y, ft - 0.01), (x, y, ft + B.PIN_H)))

    body = fuse(body, *adds)
    body = cut(body, *tools)
    return body.intersect(outer)


# ------------------------------------------------------------------ pod registries


def pod_parts(P):
    """Return dict name -> (shape_in_group_frame, group)."""
    cap_placed, _, _ = foot_cap(P)
    return {
        "hip_mount": (hip_mount(P), "static"),
        "coxa_cap": (coxa_cap(P), "coxa"),
        "coxa": (coxa(P), "coxa"),
        "femur_horn": (femur_horn(P), "leg"),
        "femur_pivot": (femur_pivot(P), "leg"),
        "spider_tibia": (spider_tibia(P), "leg"),
        "knee_accent": (knee_accent(P), "leg"),
        "foot_cap": (cap_placed, "leg"),
    }


def pod_components(P):
    """Purchased parts of one spider pod: name -> (shape, M_in_group_frame, group, kind)."""
    p = P.pod
    servo = C.mg90s(P)
    hornS = C.horn(P)
    brg = C.bearing623(P)
    la0, _ = P.lower_arm_z
    _, (p_in, p_out) = P.femur_y
    return {
        "yaw_servo": (servo, yaw_servo_T(P), "static", "MG90S"),
        "lift_servo": (servo, lift_servo_T(P), "coxa", "MG90S"),
        "yaw_horn": (hornS, yaw_horn_T(P), "coxa", "horn"),
        "lift_horn": (hornS, T(-p.c, 0.0, -p.z_L) @ lift_horn_T(P), "leg", "horn"),
        "yaw_bearing": (brg, T(0.0, 0.0, la0), "coxa", "623ZZ"),
        "lift_bearing": (brg, T(0.0, p_out, 0.0) @ Rx(-90), "leg", "623ZZ"),
    }


def pod_fasteners(P):
    """Fasteners of one spider pod: list of (shape, M, group, kind)."""
    p, s = P.pod, P.servo
    la0, _ = P.lower_arm_z
    (h_in, h_out), (p_in, p_out) = P.femur_y
    _, _, xc = C.servo_frame_x(P)
    out = []

    # 1. Tray -> hip_mount (3x M3_insert_short + 3x M3x8_csk)
    for (sh, M, kind) in hip_mount_fasteners(P):
        out.append((sh, M, "static", kind))

    # 2. Yaw servo tabs -> hip_mount (2x M2x8_self_tap, vertical downward into tabs)
    for sx in (-1, 1):
        out.append((C.pan_screw(2, 8), T(xc + sx * s.hole_pitch / 2.0, 0.0, s.H_tab + s.t_tab),
                    "static", "M2x8_self_tap"))

    # 3. Yaw bottom pivot: M3x10_button + shim + 623ZZ + spacer + M3_insert_short
    out.append((C.button_screw(3, 10), T(0.0, 0.0, la0 - 0.5) @ Rx(180), "coxa", "M3x10_button"))
    out.append((C.shim(), T(0.0, 0.0, la0 - 0.5), "coxa", "shim_3x5x0.5"))
    out.append((C.spacer(L=1.5), T(0.0, 0.0, la0 + P.bearing.B), "coxa", "spacer_3x5x1.5"))
    out.append((C.insert(4.6, P.ins.m3_short_L), T(0.0, 0.0, -p.yaw_floor + P.ins.m3_short_L),
                "static", "M3_insert_short"))

    # 4. Yaw horn -> coxa_cap (2x M2x6_self_tap seated at z=33.7)
    for r in P.horn.hole_r:
        out.append((C.pan_screw(2, 6), T(r, 0.0, 33.7), "coxa", "M2x6_self_tap"))

    # 5. Coxa_cap -> coxa (2x M3x8_csk into 2x M3_insert_short on -Y rail)
    for (bx, by) in CAP_BOLT_PTS:
        out.append((C.insert(4.6, P.ins.m3_short_L), T(bx, by, 30.8), "coxa", "M3_insert_short"))
        out.append((B.csk_screw(3, 8), T(bx, by, 35.3 - B.CSK_SINK), "coxa", "M3x8_csk"))

    # 6. Lift servo tabs -> coxa (2x M2x8_self_tap along -Y at z = 0.4 and 28.2)
    szc = p.z_L - xc   # 9.0 - (-5.3) = 14.3
    y_tab = P.lift_y_b + s.H_tab
    for sz in (-1, 1):
        out.append((C.pan_screw(2, 8), T(p.c, y_tab + s.t_tab, szc + sz * s.hole_pitch / 2.0) @ Rx(-90),
                    "coxa", "M2x8_self_tap"))

    # 7. Lift pivot: M3x10_button + shim + 623ZZ + spacer + M3_insert_short
    y_back0 = P.lift_y_b - P.fit.rot_gap - p.back_plate
    out.append((C.button_screw(3, 10), T(p.c, p_out - 0.5, p.z_L) @ Rx(90), "coxa", "M3x10_button"))
    out.append((C.shim(), T(p.c, p_out - 0.5, p.z_L) @ Rx(-90), "coxa", "shim_3x5x0.5"))
    out.append((C.spacer(L=1.5), T(p.c, p_out + P.bearing.B, p.z_L) @ Rx(-90), "coxa", "spacer_3x5x1.5"))
    out.append((C.insert(4.6, P.ins.m3_short_L), T(p.c, y_back0, p.z_L) @ Rx(90),
                "coxa", "M3_insert_short"))

    # 8. Lift horn -> femur_horn (2x M2x8_self_tap along horizontal +X in L)
    for r in P.horn.hole_r:
        out.append((C.pan_screw(2, 8), T(r, h_out, 0.0) @ Rx(-90), "leg", "M2x8_self_tap"))

    # 9. Clevis clamping bolts: 2x M3x45_socket (counterbored 2.5 mm in femur_horn) + 2x M3_nyloc
    for k in clevis_bolts(P):
        out.append((C.socket_screw(3, 45), T(k[0], h_out - CLEVIS_CB_DEPTH, k[1]) @ Rx(-90),
                    "leg", "M3x45_socket"))
        out.append((C.nyloc(), T(k[0], p_out + KNEE_NUT_SINK, k[1]) @ Rx(90), "leg", "M3_nyloc"))

    return out
