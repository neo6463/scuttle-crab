"""Leg-pod parts.  All six pods are identical (rotated copies, no mirrored
parts), so one spare pod fits any socket.

Kinematic chain (2 active DOF):
  body --(bolted)--> hip_bracket  (static C-frame)
       --(yaw servo horn on upper arm  +  623 bearing in lower arm)--> coxa
       (coxa carries the yaw servo body AND the lift servo)
       --(lift horn on femur_horn plate + 623 bearing in femur_pivot plate)--> leg
       leg = femur_horn + femur_pivot + tibia (+ TPU foot cap), rigid.

Both joints are double supported (horn on one side, ball bearing on the
other, coaxial), so no servo output shaft carries a bending moment and no
printed part acts as a pivot.
"""
from __future__ import annotations

import math

import numpy as np
import shapely.geometry as sg

import components as C
from geom import (box, cyl, extrude, fuse, cut, hull2, union2, circle2, rect2, slot2, teardrop2,
                  hexprism, T, Rx, Ry, Rz, rot_about)

KNEE_NUT_SINK = 2.6   # depth of the nyloc hex pocket in femur_pivot

# ------------------------------------------------------------ transforms


def yaw_servo_T(P):
    return np.eye(4)                      # servo frame == pod frame


def lift_servo_T(P):
    """Lift servo: shaft along +y (P), case along -x from the shaft."""
    return T(P.pod.c, P.lift_y_b, P.pod.z_L) @ Rx(-90)


def yaw_horn_T(P):
    """Horn fixed under the bracket upper arm, arm pointing inwards (-x)."""
    return T(0, 0, P.upper_arm_z[0]) @ Rz(180)


def knee_dir_deg(P):
    kx, kz = P.pod.knee
    return math.degrees(math.atan2(kz, kx))


def lift_horn_T(P):
    """Horn on the lift spline, arm pointing along the femur to the knee."""
    h_in, _ = P.femur_y[0]
    horn_top = h_in + P.horn.arm_t
    return T(P.pod.c, horn_top, P.pod.z_L) @ Ry(-knee_dir_deg(P)) @ Rx(-90)


def L_to_P():
    """Leg parts are modelled in the lift frame L (origin on the lift axis)."""
    return None


def lift_rot(P, alpha_deg):
    """Leg rotation about the lift axis; +alpha raises the foot."""
    return rot_about((P.pod.c, 0, P.pod.z_L), (0, 1, 0), -alpha_deg)


def knee_bolts(P):
    K = np.array(P.pod.knee, float)
    d = np.array(P.pod.knee_bolt_off, float)
    return K + d * np.array([-1, 1]), K + d * np.array([1, -1])


# ------------------------------------------------------------ hip bracket


def hip_bracket(P):
    s, f, p, h = P.servo, P.fit, P.pod, P.horn
    ua0, ua1 = P.upper_arm_z
    la0, la1 = P.lower_arm_z
    wz0, wz1 = P.web_z
    hw = p.width / 2
    xw1 = p.web_x_in
    xw0 = xw1 - p.web_t
    web = box(xw0, xw1, -hw, hw, wz0, wz1)
    up = extrude(hull2(rect2(xw1 - 0.5, -8.0, -hw, hw), circle2((0, 0), p.upper_arm_r)), "xy", ua0, ua1)
    lo = extrude(hull2(rect2(xw1 - 0.5, -12.0, -hw, hw), circle2((0, 0), p.lower_arm_r)), "xy", la0, la1)
    g = p.gusset
    gus = extrude(sg.Polygon([(xw1 - 0.5, ua0 + 0.5), (xw1 + g, ua0 + 0.5), (xw1 - 0.5, ua0 - g)]), "xz", -hw, hw)
    body = fuse(web, up, lo, gus)
    up_dir = (0, 1)  # printed lying on its -y face: holes along z/x get a +y roof
    tools = [
        # yaw horn: centre-screw access, two screw slots (horn points -x)
        extrude(teardrop2((0, 0), 3.0, up_dir), "xy", ua0 - 1, ua1 + 1),
        *[extrude(slot2((-r, 0), f.m2_clear / 2, 1.0, 0), "xy", ua0 - 1, ua1 + 1) for r in h.hole_r],
        # 623 bearing pocket from below + lip hole
        extrude(teardrop2((0, 0), f.bearing_d / 2, up_dir), "xy", la0 - 0.1, la0 + P.bearing.B),
        extrude(teardrop2((0, 0), f.lip_hole / 2, up_dir), "xy", la0 + P.bearing.B - 0.1, la1 + 0.1),
        # ear bolts (M3, into heat-set inserts in the body)
        *[extrude(circle2((yy, zz), f.m3_clear / 2), "yz", xw0 - 1, xw1 + 1)
          for yy in (-p.ear_bolt_y, p.ear_bolt_y)
          for zz in (0.5 * (ua1 + wz1), 0.5 * (la0 + wz0))],
        # web lightening window (between lower arm and connector)
        extrude(rect2(-9.0, 9.0, la1 + 3.0, p.conn_z - P.conn.h / 2 - 3.0), "yz", xw0 - 1, xw1 + 1),
        # blind-mate connector window
        extrude(rect2(-(P.conn.w / 2 + 0.15), P.conn.w / 2 + 0.15, p.conn_z - P.conn.h / 2 - 0.15,
                      p.conn_z + P.conn.h / 2 + 0.15), "yz", xw0 - 1, xw1 + 1),
    ]
    return cut(body, *tools)


def bracket_bolt_points(P):
    """(point on web inner face, direction) for the four M3 ear bolts, P frame."""
    p = P.pod
    ua0, ua1 = P.upper_arm_z
    la0, la1 = P.lower_arm_z
    wz0, wz1 = P.web_z
    pts = []
    for yy in (-p.ear_bolt_y, p.ear_bolt_y):
        for zz in (0.5 * (ua1 + wz1), 0.5 * (la0 + wz0)):
            pts.append((p.web_x_in, yy, zz))
    return pts


# ------------------------------------------------------------------ coxa


def coxa_numbers(P):
    s, f, p = P.servo, P.fit, P.pod
    x0, x1, xc = C.servo_frame_x(P)
    w = s.W / 2
    d = {}
    d["bx0"] = xc - s.L_tabs / 2 - f.tab - p.ledge_extra
    d["bx1"] = p.yaw_block_out
    d["by"] = w + f.servo + p.yaw_wall
    yb = P.lift_y_b
    d["yb"] = yb
    d["lx0"], d["lx1"], d["lxc"] = p.c + x0, p.c + x1, p.c + xc
    d["cx0"], d["cx1"] = d["lx0"] - f.servo, d["lx1"] + f.servo
    d["wx0"], d["wx1"] = d["cx0"] - p.lift_wall, d["cx1"] + p.lift_wall
    d["y_tab"] = yb + s.H_tab
    d["y_back0"] = yb - f.rot_gap - p.back_plate
    d["ztop"] = p.z_L + w + f.servo + p.lift_wall
    d["zbot"] = -p.yaw_floor
    d["tip_out"] = d["lxc"] + s.L_tabs / 2
    return d


def coxa(P):
    s, f, p, I = P.servo, P.fit, P.pod, P.ins
    x0, x1, xc = C.servo_frame_x(P)
    w = s.W / 2
    d = coxa_numbers(P)
    bx0, bx1, by = d["bx0"], d["bx1"], d["by"]
    zb, zt = d["zbot"], d["ztop"]
    # ---- yaw block (holds yaw servo vertically, tabs on the rim)
    yaw_blk = box(bx0, bx1, -by, by, zb, s.H_tab)
    # cable shelf + lip along the -y side (lift-servo lead runs here)
    shelf = box(bx0, bx1, -13.0, -by + 0.01, zb, 0.0)
    lip = box(bx0, bx1, -13.0, -11.4, 0.0, 4.0)
    # ---- lift box (open-top tray around the lift servo)
    lbox = box(d["wx0"], d["wx1"], d["y_back0"], d["y_tab"], zb, zt)
    post_in = box(bx1 - 0.01, d["cx0"] + 0.01, d["y_tab"] - p.tab_post_y, d["y_tab"], zb, zt)
    # outer tab post: only +-4.5 mm around the screw (tibia sweeps past it),
    # 45 deg chamfer underneath so it prints without support
    px0, px1 = d["wx1"] - 0.01, d["tip_out"] + 0.6
    pz0, pz1 = p.z_L - 4.5, p.z_L + 4.5
    post_out = extrude(sg.Polygon([(px0, pz0 - (px1 - px0)), (px1, pz0), (px1, pz1), (px0, pz1)]), "xz",
                       d["y_tab"] - p.tab_post_y, d["y_tab"])
    bridge = box(bx1 - 0.01, d["wx0"] + 0.01, d["y_back0"], min(by, d["y_tab"]), zb, zt)
    body = fuse(yaw_blk, shelf, lip, lbox, post_in, post_out, bridge)

    tools = [
        # yaw servo pocket
        box(x0 - f.servo, x1 + f.servo, -(w + f.servo), w + f.servo, 0.0, s.H_tab + 1),
        # yaw tab pilot slots (vertical)
        *[extrude(slot2((xc + sx * s.hole_pitch / 2, 0), f.m2_pilot / 2, 0.6), "xy", s.H_tab - 9, s.H_tab + 1)
          for sx in (-1, 1)],
        # yaw cable hole through the inner end wall
        box(bx0 - 1, x0 - f.servo + 0.5, -2.6, 2.6, 0.0, s.cable_exit_z + 2.5),
        # M3 short heat-set insert for the yaw pivot bolt (from below)
        cyl(I.m3_short_d / 2, (0, 0, zb - 0.1), (0, 0, zb + I.m3_short_L + 0.5)),
        # lift servo cavity (open top, through the tab plate = U window)
        box(d["cx0"], d["cx1"], d["yb"] - f.rot_gap, d["y_tab"] + 30, p.z_L - w - f.servo, zt + 1),
        # lift tab pilot slots (along -y)
        *[extrude(slot2((d["lxc"] + sx * s.hole_pitch / 2, p.z_L), f.m2_pilot / 2, 0.6), "xz",
                  d["y_tab"] - 9, d["y_tab"] + 1) for sx in (-1, 1)],
        # M3 short insert in the back plate, coaxial with the lift shaft
        cyl(I.m3_short_d / 2, (p.c, d["y_back0"] - 0.1, p.z_L), (p.c, d["y_back0"] + I.m3_short_L + 0.5, p.z_L)),
        # lift-servo cable notch (open to the top), feeds the side channel
        box(bx1, d["cx0"] + 0.5, d["yb"] + 1.5, d["yb"] + 5.0, 0.0, zt + 1),
        box(bx1 - 0.5, d["cx0"] + 0.5, -11.4, -8.8, 0.0, zt + 1),
        # 45 deg chamfer on the outer-bottom edge: tibia clearance at full leg-down
        extrude(sg.Polygon([(d["wx1"] + 0.1, zb - 0.1), (d["wx1"] - 6.0, zb - 0.1), (d["wx1"] + 0.1, zb + 6.1)]),
                "xz", d["y_back0"] - 1, d["y_tab"] + 1),
    ]
    return cut(body, *tools)


# ------------------------------------------------------------- leg parts


def femur_profile(P):
    p = P.pod
    k1, k2 = knee_bolts(P)
    return hull2(circle2((0, 0), p.femur_hub_r), circle2(k1, p.femur_knee_r), circle2(k2, p.femur_knee_r))


def femur_horn(P):
    """Horn-side femur plate (lift frame L). Inner face sits on the horn."""
    p, f, h = P.pod, P.fit, P.horn
    (h_in, h_out), _ = P.femur_y
    k1, k2 = knee_bolts(P)
    plate = extrude(femur_profile(P), "xz", h_in, h_out)
    bosses = [cyl(p.knee_boss_d / 2, (k[0], h_in + 0.01, k[1]), (k[0], p.tibia_t / 2, k[1])) for k in (k1, k2)]
    part = fuse(plate, *bosses)
    a = math.radians(knee_dir_deg(P))
    ux, uz = math.cos(a), math.sin(a)
    horn_outline = hull2(circle2((0, 0), max(h.w_root, h.hub_d) / 2 + 0.2),
                         circle2(((h.arm_len - h.w_tip / 2) * ux, (h.arm_len - h.w_tip / 2) * uz), h.w_tip / 2 + 0.2))
    tools = [
        cyl(3.0, (0, h_in - 1, 0), (0, h_out + 1, 0)),                            # centre-screw access
        extrude(horn_outline, "xz", h_in - 0.1, h_in + h.arm_t + 0.1),            # horn recess
        *[extrude(slot2((r * ux, r * uz), f.m2_clear / 2, 1.0, knee_dir_deg(P)), "xz", h_in - 1, h_out + 1)
          for r in h.hole_r],
        *[cyl(f.m3_clear / 2, (k[0], p.tibia_t / 2 - 1, k[1]), (k[0], h_out + 1, k[1])) for k in (k1, k2)],
    ]
    return cut(part, *tools)


def femur_pivot(P):
    """Bearing-side femur plate (lift frame L)."""
    p, f, b = P.pod, P.fit, P.bearing
    _, (p_in, p_out) = P.femur_y
    k1, k2 = knee_bolts(P)
    plate = extrude(femur_profile(P), "xz", p_out, p_in)
    bosses = [cyl(p.knee_boss_d / 2, (k[0], p_in - 0.01, k[1]), (k[0], -p.tibia_t / 2, k[1])) for k in (k1, k2)]
    part = fuse(plate, *bosses)
    tools = [
        cyl(f.bearing_d / 2, (0, p_out - 0.1, 0), (0, p_out + b.B, 0)),
        cyl(f.lip_hole / 2, (0, p_out + b.B - 0.1, 0), (0, p_in + 0.1, 0)),
        *[cyl(f.m3_clear / 2, (k[0], -p.tibia_t / 2 + 1, k[1]), (k[0], p_out - 1, k[1])) for k in (k1, k2)],
        # nyloc hex pockets on the outer face
        *[hexprism(5.7, (k[0], p_out - 0.1, k[1]), (k[0], p_out + KNEE_NUT_SINK, k[1]), rot=0.0) for k in (k1, k2)],
    ]
    return cut(part, *tools)


def tibia_axis(P):
    p = P.pod
    K = np.array(p.knee, float)
    F = np.array(p.foot, float)
    u = (F - K) / np.linalg.norm(F - K)          # points down the tibia
    n = np.array([-u[1], u[0]])                   # in-plane normal
    E = F - u * p.cap_sole                        # tibia end face centre
    return K, F, u, n, E


def tibia(P):
    p, f = P.pod, P.fit
    K, F, u, n, E = tibia_axis(P)
    k1, k2 = knee_bolts(P)
    E2 = E - u * (p.cap_len + 2.0)
    wt, wb = p.tibia_w_top / 2, p.tibia_w_bot / 2
    beam = sg.Polygon([K + n * wt, E2 + n * wb, E + n * wb, E - n * wb, E2 - n * wb, K - n * wt])
    pad = hull2(circle2(k1, 7.5), circle2(k2, 7.5))
    outline = union2(beam, pad)
    part = extrude(outline, "xz", -p.tibia_t / 2, p.tibia_t / 2)
    tools = [cyl(f.m3_clear / 2, (k[0], -10, k[1]), (k[0], 10, k[1])) for k in (k1, k2)]
    # lightening slot in the upper tibia
    a = K + u * 14.0
    b = K + u * 38.0
    tools.append(extrude(hull2(circle2(a, 2.6), circle2(b, 2.0)), "xz", -10, 10))
    return cut(part, *tools)


def foot_cap(P):
    """TPU boot over the tibia end. Built in a frame A (a along -u, b along
    n, y) and mapped into L.  Sole centre = contact point F."""
    p = P.pod
    K, F, u, n, E = tibia_axis(P)
    w = p.cap_wall
    hb, hy = p.tibia_w_bot / 2, p.tibia_t / 2
    H = p.cap_sole + p.cap_len
    ch = 1.8
    prof_b = sg.Polygon([(-hb - w + ch, 0), (hb + w - ch, 0), (hb + w, ch), (hb + w, H), (-hb - w, H), (-hb - w, ch)])
    prof_y = sg.Polygon([(-hy - w + ch, 0), (hy + w - ch, 0), (hy + w, ch), (hy + w, H), (-hy - w, H), (-hy - w, ch)])
    s1 = extrude(prof_b, "xz", -hy - w - 1, hy + w + 1)       # (b, a) profile, along y
    s2 = extrude(prof_y, "yz", -hb - w - 1, hb + w + 1)       # (y, a) profile, along b
    outer = s1.intersect(s2)
    cav = box(-hb - 0.15, hb + 0.15, -hy - 0.15, hy + 0.15, p.cap_sole, H + 1)
    cap = cut(outer, cav)
    M = np.eye(4)
    M[:3, 0] = (n[0], 0, n[1])
    M[:3, 1] = (0, 1, 0)
    M[:3, 2] = (-u[0], 0, -u[1])
    M[:3, 3] = (F[0], 0, F[1])
    from geom import place
    return place(cap, M), cap, M


# ------------------------------------------------------- pod assembly


def pod_parts(P):
    """Return dict name -> (shape_in_own_frame, group) where group is
    'static' (P frame), 'coxa' (P frame, rotates with yaw) or 'leg'
    (L frame, rotates with yaw and lift)."""
    cap_placed, _, _ = foot_cap(P)
    return {
        "hip_bracket": (hip_bracket(P), "static"),
        "coxa": (coxa(P), "coxa"),
        "femur_horn": (femur_horn(P), "leg"),
        "femur_pivot": (femur_pivot(P), "leg"),
        "tibia": (tibia(P), "leg"),
        "foot_cap": (cap_placed, "leg"),
    }


def pod_components(P):
    """Purchased parts of one pod: name -> (shape, M_in_group_frame, group, kind)."""
    s, p = P.servo, P.pod
    out = {}
    servo = C.mg90s(P)
    hornS = C.horn(P)
    brg = C.bearing623(P)
    out["yaw_servo"] = (servo, yaw_servo_T(P), "coxa", "MG90S")
    out["lift_servo"] = (servo, lift_servo_T(P), "coxa", "MG90S")
    out["yaw_horn"] = (hornS, yaw_horn_T(P), "static", "horn")
    # lift horn moves with the leg: express in L frame
    out["lift_horn"] = (hornS, T(-p.c, 0, -p.z_L) @ lift_horn_T(P), "leg", "horn")
    la0, la1 = P.lower_arm_z
    out["yaw_bearing"] = (brg, T(0, 0, la0), "static", "623ZZ")
    _, (p_in, p_out) = P.femur_y
    out["lift_bearing"] = (brg, T(0, p_out, 0) @ Rx(-90), "leg", "623ZZ")
    # connector (pod side, male) in the bracket web window, mating face on web outer face
    xw0 = p.web_x_in - p.web_t
    out["pod_connector"] = (C.connector_2x3(P, male=True), T(xw0, 0, p.conn_z), "static", "dupont_2x3")
    return out


def pod_fasteners(P):
    """Fasteners of one pod: list of (shape, M, group, kind)."""
    p, s = P.pod, P.servo
    out = []
    la0, la1 = P.lower_arm_z
    # yaw pivot: button M3x10 from below, shim, (bearing), spacer, short insert in coxa floor
    out.append((C.button_screw(3, 10), T(0, 0, la0 - 0.5) @ Rx(180), "coxa", "M3x10_button"))
    out.append((C.shim(), T(0, 0, la0 - 0.5), "coxa", "shim_3x5x0.5"))
    out.append((C.spacer(L=1.5), T(0, 0, la0 + P.bearing.B), "coxa", "spacer_3x5x1.5"))
    out.append((C.insert(4.6, P.ins.m3_short_L), T(0, 0, -p.yaw_floor + P.ins.m3_short_L), "coxa", "M3_insert_short"))
    # lift pivot: inner race clamped to the coxa back plate -> hardware moves with the coxa
    _, (p_in, p_out) = P.femur_y
    out.append((C.button_screw(3, 10), T(p.c, p_out - 0.5, p.z_L) @ Rx(90), "coxa", "M3x10_button"))
    out.append((C.shim(), T(p.c, p_out - 0.5, p.z_L) @ Rx(-90), "coxa", "shim_3x5x0.5"))
    out.append((C.spacer(L=1.5), T(p.c, p_out + P.bearing.B, p.z_L) @ Rx(-90), "coxa", "spacer_3x5x1.5"))
    d = coxa_numbers(P)
    out.append((C.insert(4.6, P.ins.m3_short_L), T(p.c, d["y_back0"], p.z_L) @ Rx(90), "coxa", "M3_insert_short"))
    # knee: 2x M3x50 socket + nyloc (nut sunk 2.6 mm into a hex pocket)
    (h_in, h_out), _ = P.femur_y
    for k in knee_bolts(P):
        out.append((C.socket_screw(3, 50), T(k[0], h_out, k[1]) @ Rx(-90), "leg", "M3x50_socket"))
        out.append((C.nyloc(), T(k[0], p_out + KNEE_NUT_SINK, k[1]) @ Rx(90), "leg", "M3_nyloc"))
    # bracket ear bolts (heads on web inner face, shank -x into body inserts)
    for pt in bracket_bolt_points(P):
        out.append((C.socket_screw(3, 10), T(*pt) @ Ry(90), "static", "M3x10_socket"))
    # servo tab screws (self tapping M2x8) and horn screws
    x0, x1, xc = C.servo_frame_x(P)
    for sx in (-1, 1):
        out.append((C.pan_screw(2, 8), T(xc + sx * s.hole_pitch / 2, 0, s.H_tab + s.t_tab), "coxa", "M2x8_self_tap"))
        out.append((C.pan_screw(2, 8), T(d["lxc"] + sx * s.hole_pitch / 2, d["y_tab"] + s.t_tab, p.z_L) @ Rx(-90),
                    "coxa", "M2x8_self_tap"))
    ua0, ua1 = P.upper_arm_z
    for r in P.horn.hole_r:
        out.append((C.pan_screw(2, 8), T(-r, 0, ua1), "static", "M2x8_self_tap"))
    a = math.radians(knee_dir_deg(P))
    for r in P.horn.hole_r:
        out.append((C.pan_screw(2, 8), T(r * math.cos(a), h_out, r * math.sin(a)) @ Rx(-90), "leg", "M2x8_self_tap"))
    return out
