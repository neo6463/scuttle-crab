"""Body parts (all modelled directly in the body frame B):

  chassis      octagonal tub: 6 pod sockets (locating recess, 4 M3 insert
               columns, blind-mate connector sleeve), battery bay + rear door,
               ToF / OLED mounts in the front wall, Pi port window, switch,
               side / floor vents, deck posts, lid bosses
  deck         electronics deck: Pi 5 standoffs, PCA9685 tray, cable holes
  lid          flat lid: cooler vents, camera FFC slots, eye-bar holes
  eye_bar      stereo camera bar ("crab eyes"), 70 mm baseline, 10 deg down
  oled_clamp   frame that clamps the OLED module by its outline
  battery_door rear door of the battery bay
  socket_cover blanking plate for a socket whose pod has been removed
"""
from __future__ import annotations

import math

import numpy as np
import shapely.geometry as sg

import components as C
from geom import (box, cyl, cone, extrude, fuse, cut, hull2, union2, circle2, rect2, slot2, teardrop2,
                  place, apply, T, Rx, Ry, Rz)

# ------------------------------------------------------------- helpers


def octagon(P, inset=0.0, round_r=3.0):
    """Body outline; vertical corners rounded (r=3), facets stay flat for the sockets."""
    b = P.body
    hx, hy = b.L / 2, b.W / 2
    d = b.facet / math.sqrt(2)
    pts = [(hx, -hy + d), (hx, hy - d), (hx - d, hy), (-hx + d, hy), (-hx, hy - d),
           (-hx, -hy + d), (-hx + d, -hy), (hx - d, -hy)]
    poly = sg.Polygon(pts)
    if round_r:
        poly = poly.buffer(-round_r, join_style=2).buffer(round_r, resolution=4)
    if inset:
        poly = poly.buffer(-inset, join_style=2)
    return poly.simplify(0.01)


def chamfer_at_z(solid, z, d):
    """Chamfer every edge lying in the plane Z = z (outer rim of a prism)."""
    edges = [e for e in solid.Edges()
             if abs(e.startPoint().z - z) < 1e-4 and abs(e.endPoint().z - z) < 1e-4]
    try:
        return solid.chamfer(d, None, edges)
    except Exception:
        return solid


def pod_M(P, leg):
    """Pod frame P of `leg` in B."""
    (x, y), ang = P.yaw_axis(leg)
    return T(x, y, P.Z0) @ Rz(ang)


def frame(o, xd, yd, zd):
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = xd, yd, zd, o
    return M


def x_in(P):
    """|X| of the inner face of the front / rear wall."""
    return P.body.L / 2 - P.body.wall


def y_in(P):
    return P.body.W / 2 - P.body.wall


def face_x(P):
    """P-frame x of the octagon facet face (outer surface) at a socket."""
    return -P.socket_to_yaw


def wall_boss(c_yz, r, x0, x1):
    """Horizontal boss on a wall whose normal is X: teardrop (tip down) so
    the underside is 45 deg and prints without support."""
    return extrude(teardrop2(c_yz, r, (0, -1)), "yz", x0, x1)


# ------------------------------------------------------ sensor poses (B)


def tof_poses(P):
    b, t = P.body, P.tof
    out = {}
    a = math.radians(b.tof_centre_pitch)
    zc = np.array([math.cos(a), 0, -math.sin(a)])
    yc = np.array([math.sin(a), 0, math.cos(a)])
    defs = {"tof_C": (np.cross(yc, zc), yc, zc, 0.0)}
    for name, s in (("tof_L", 1), ("tof_R", -1)):
        g = math.radians(b.tof_side_yaw) * s
        zd = np.array([math.cos(g), math.sin(g), 0])
        yd = np.array([0, 0, 1.0])
        defs[name] = (np.cross(yd, zd), yd, zd, s * b.tof_side_y)
    for name, (xd, yd, zd, y0) in defs.items():
        R = np.column_stack([xd, yd, zd])
        corners = [R @ np.array([x, y, 0.0]) for x in (-t.sensor_x, t.w - t.sensor_x)
                   for y in (-t.sensor_y, t.h - t.sensor_y)]
        ox = x_in(P) - 1.0 - max(c[0] for c in corners)
        out[name] = frame((ox, y0, b.tof_z), xd, yd, zd)
    return out


def tof_hole_pts(P):
    return [np.array([x, y, 0.0]) for (x, y) in C.vl53_holes(P)]


def oled_pose(P):
    o = P.oled
    z_view = P.body.oled_z0 + o.view_cy
    glass_front = P.body.L / 2 - (P.body.wall - 1.6)   # glass (1.6) sits in the wall window
    return frame((glass_front, 0, z_view), (0, 1, 0), (0, 0, 1), (1, 0, 0))


def cam_frame(P):
    """Camera-plate frame (origin on the bar centre line at lens height, on the
    camera PCB front-face plane; z = optical axis, x = +Y)."""
    b = P.body
    a = math.radians(b.cam_pitch_down)
    zd = np.array([math.cos(a), 0, -math.sin(a)])
    yd = np.array([math.sin(a), 0, math.cos(a)])
    z_lens = P.lid_z[1] + b.eyebar_h
    return frame((b.eyebar_x, 0, z_lens), np.cross(yd, zd), yd, zd)


def cam_poses(P):
    M0 = cam_frame(P)
    h = P.body.cam_baseline / 2
    return {"cam_L": M0 @ T(h, 0, 0), "cam_R": M0 @ T(-h, 0, 0)}


def electronics_poses(P):
    b = P.body
    zf = P.floor_top
    d0, d1 = P.deck_z
    out = {}
    out["pi5"] = T(b.pi_x0 + P.pi.L, P.pi.W / 2, P.pi_z) @ Rz(180)
    out["pca9685"] = T(b.pca_x0 + P.pca.W, -P.pca.L / 2, d1) @ Rz(90)
    out["battery"] = T(b.batt_x0, -P.batt.W / 2, zf)
    out["ubec"] = T(b.ubec_xy[0], b.ubec_xy[1], zf)
    out["pi_buck"] = T(b.buck_xy[0], b.buck_xy[1], zf)
    out["switch"] = T(-x_in(P), 0, b.switch_z) @ Ry(-90) @ Rz(90)
    out["oled"] = oled_pose(P)
    out.update(tof_poses(P))
    out.update(cam_poses(P))
    return out


def pi_holes_B(P):
    p = P.pi
    M = electronics_poses(P)["pi5"]
    pts = [(hx, hy, 0) for hx in (p.hole_inset, p.hole_inset + p.hole_dx)
           for hy in (p.hole_inset, p.hole_inset + p.hole_dy)]
    return apply(M, pts)


def deck_posts(P):
    (fx, fy), (rx, ry) = P.body.deck_post_front, P.body.deck_post_rear
    return [(fx, fy), (fx, -fy), (rx, ry), (rx, -ry)]


def lid_bosses(P):
    x, y = P.body.lid_boss_xy
    return [(x, y), (x, -y), (-x, y), (-x, -y)]


def socket_bolt_pts_P(P):
    """Insert positions (P frame) of one socket."""
    p = P.pod
    ua0, ua1 = P.upper_arm_z
    la0, la1 = P.lower_arm_z
    wz0, wz1 = P.web_z
    return [(yy, zz) for yy in (-p.ear_bolt_y, p.ear_bolt_y)
            for zz in (0.5 * (ua1 + wz1), 0.5 * (la0 + wz0))]


# ------------------------------------------------------------ chassis


def chassis(P):
    b, p, f, I = P.body, P.pod, P.fit, P.ins
    z0, z1 = P.tub_z
    zf = P.floor_top
    outer = extrude(octagon(P), "xy", z0, z1)
    inner = extrude(octagon(P, b.wall), "xy", zf, z1 + 1)
    shell = cut(chamfer_at_z(outer, z0, 0.8), inner)
    adds, tools = [], []
    fx = face_x(P)                         # facet face, P frame
    x_rec = -(-p.web_x_in + p.web_t)       # recess floor (web outer face), P frame
    x_inw = fx - b.wall                    # wall inner face, P frame
    hw = p.width / 2
    wz0, wz1 = P.web_z

    # ---------------- pod sockets
    for leg in P.LEGS:
        M = pod_M(P, leg)
        # insert bosses: bottom pair grows from the floor, top pair hangs from the
        # rim with a 45 deg cone underneath (no support needed)
        zlo, zhi = zf - P.Z0 - 0.01, z1 - P.Z0
        z_bot = min(zz for (_, zz) in socket_bolt_pts_P(P))
        z_top = max(zz for (_, zz) in socket_bolt_pts_P(P))
        r = b.col_r
        for s in (-1, 1):
            cx, cy = fx - b.col_depth, s * (p.ear_bolt_y + 1.0)
            adds.append(place(cyl(r, (cx, cy, zlo), (cx, cy, z_bot + r + 0.5)), M))
            adds.append(place(cyl(r, (cx, cy, z_top - r - 0.5), (cx, cy, zhi)), M))
            adds.append(place(cone(0.01, r, (cx, cy, z_top - 2 * r - 0.5), (cx, cy, z_top - r - 0.49)), M))
        # connector sleeve + 45 deg gusset underneath
        cw, chh = P.conn.w / 2 + 0.15, P.conn.h / 2 + 0.15
        sx0, sx1 = x_inw - b.sleeve_len, x_inw + 1.0
        zb, zt = p.conn_z - chh - 1.6, p.conn_z + chh + 1.6
        sl = box(sx0, sx1, -(cw + 1.6), cw + 1.6, zb, zt)
        gus = extrude(sg.Polygon([(sx1, zb + 0.01), (sx0, zb + 0.01), (sx1, zb - (sx1 - sx0))]), "xz",
                      -(cw + 1.6), cw + 1.6)
        adds.append(place(fuse(sl, gus), M))
        # cuts: locating recess, 4 insert holes, connector window
        tl = [box(x_rec, fx + 1.0, -(hw + 0.2), hw + 0.2, wz0 - 0.2, wz1 + 0.2)]
        for (yy, zz) in socket_bolt_pts_P(P):
            tl.append(cyl(I.m3_long_d / 2, (x_rec + 0.1, yy, zz), (x_rec - (I.m3_long_L + 0.5), yy, zz)))
        tl.append(box(sx0 - 1, fx + 1, -cw, cw, p.conn_z - chh, p.conn_z + chh))
        tools += [place(t_, M) for t_ in tl]

    # ---------------- ToF mounts (front wall)
    t = P.tof
    pads = []
    for name, M in tof_poses(P).items():
        xl, xh = -t.sensor_x - 1.5, t.w - t.sensor_x + 1.5
        top = t.h - t.sensor_y + 1.0
        if name == "tof_C":
            o = M[:3, 3]
            zd, yd = M[:3, 2], M[:3, 1]
            base = o + 1.6 * zd
            s_f = (zf - 0.01 - base[2]) / yd[2]
            A = base + s_f * yd
            Bp = base + top * yd
            prof = sg.Polygon([(A[0], A[2]), (b.L / 2 + 1, A[2]), (b.L / 2 + 1, Bp[2]), (Bp[0], Bp[2])])
            blk = extrude(prof, "xz", o[1] + xl, o[1] + xh)
        else:
            pts = [apply(M, [(x, 0, z)])[0] for (x, z) in ((xl, 1.6), (xh, 1.6), (xh, 30), (xl, 30))]
            prof = sg.Polygon([(q[0], q[1]) for q in pts])
            blk = extrude(prof, "xy", zf - 0.01, b.tof_z + top)
        adds.append(blk.intersect(outer))
        for hp in tof_hole_pts(P):
            pads.append(place(cyl(2.3, (hp[0], hp[1], 0.0), (hp[0], hp[1], 1.65)), M))
            tools.append(place(cyl(f.m2_pilot / 2, (hp[0], hp[1], -0.5), (hp[0], hp[1], 6.0)), M))
        tools.append(place(cone(3.2, 3.2 + 30 * math.tan(math.radians(20)), (0, 0, -0.3), (0, 0, 30)), M))

    # ---------------- OLED window + clamp bosses
    o = P.oled
    Mo = oled_pose(P)
    zv = Mo[2, 3]
    xin = x_in(P)
    tools.append(box(xin - 0.5, b.L / 2 + 1, -(34.5 / 2 + 0.3), 34.5 / 2 + 0.3, zv - 11.5 - 0.3, zv + 11.5 + 0.3))
    pcb_back = xin - 1.6
    for s in (-1, 1):
        adds.append(wall_boss((s * OLED_BOSS_Y, zv + OLED_BOSS_DZ), 3.5, pcb_back, xin + 0.5))
        tools.append(cyl(f.m2_pilot / 2, (pcb_back - 0.5, s * OLED_BOSS_Y, zv + OLED_BOSS_DZ),
                         (xin + 1.4, s * OLED_BOSS_Y, zv + OLED_BOSS_DZ)))

    # ---------------- rear wall: battery slot, door inserts, Pi window, switch
    tools.append(box(-b.L / 2 - 1, -xin + 0.5, -(P.batt.W / 2 + 1.0), P.batt.W / 2 + 1.0, zf - 0.01, zf + P.batt.H + 1.0))
    for s in (-1, 1):
        # boss runs 1 mm into the rear deck post (no tangent 'kissing' edge -> manifold mesh)
        adds.append(wall_boss((s * b.door_screw_y, zf + P.batt.H / 2 + 1), 4.0, -xin - 0.5, -xin + 7.0))
        tools.append(cyl(I.m3_long_d / 2, (-b.L / 2 - 0.1, s * b.door_screw_y, zf + P.batt.H / 2 + 1),
                         (-b.L / 2 + I.m3_long_L + 0.5, s * b.door_screw_y, zf + P.batt.H / 2 + 1)))
    pz = P.pi_z
    tools.append(box(-b.L / 2 - 1, -xin + 0.5, -28.0, 28.0, pz + 0.5, pz + P.pi.pcb_t + P.pi.top_h + 1.0))
    tools.append(cyl(3.1, (-b.L / 2 - 1, 0, b.switch_z), (-xin + 1, 0, b.switch_z)))

    # ---------------- deck posts and lid bosses
    for (x, y) in deck_posts(P):
        adds.append(cyl(b.post_d / 2, (x, y, zf - 0.01), (x, y, P.deck_z[0])))
        tools.append(cyl(I.m3_long_d / 2, (x, y, P.deck_z[0] + 0.1), (x, y, P.deck_z[0] - I.m3_long_L - 0.5)))
    for (x, y) in lid_bosses(P):
        adds.append(cyl(4.0, (x, y, z1 - 10), (x, y, z1)))
        adds.append(cone(0.01, 4.0, (x, y, z1 - 14), (x, y, z1 - 10 + 0.01)))
        tools.append(cyl(I.m3_long_d / 2, (x, y, z1 + 0.1), (x, y, z1 - I.m3_long_L - 0.5)))

    # ---------------- battery rails
    bw = P.batt.W / 2
    for s in (-1, 1):
        adds.append(box(-64.0, b.batt_bay[1], s * (bw + 0.6), s * (bw + 2.6), zf - 0.01, zf + 5.0))

    # ---------------- vents
    for sx in (-1, 1):
        for xv in (22.0, 28.0, 34.0, 40.0):
            for sy in (-1, 1):
                tools.append(box(sx * xv - b.vent_slot / 2, sx * xv + b.vent_slot / 2, sy * (y_in(P) - 0.5),
                                 sy * (b.W / 2 + 1), 70.0, 92.0))
    for sy in (-1, 1):
        for yv in (26.0, 32.0, 38.0, 44.0):
            tools.append(box(8.0, 38.0, sy * yv - b.vent_slot / 2, sy * yv + b.vent_slot / 2, z0 - 1, zf + 0.5))

    body = fuse(shell, *adds, *pads)
    return cut(body, *tools)


OLED_BOSS_Y = 21.5
OLED_BOSS_DZ = -4.0


# ------------------------------------------------------------- deck


def deck(P):
    b, f, I = P.body, P.fit, P.ins
    d0, d1 = P.deck_z
    outline = octagon(P, b.wall + 0.6).intersection(rect2(b.deck_x[0], b.deck_x[1], -100, 100))
    keep = []
    for leg in P.LEGS:
        M = pod_M(P, leg)
        fx = face_x(P)
        pts = apply(M, [(fx - b.wall - b.sleeve_len - 1.4, -15.5, 0), (fx + 5, -15.5, 0),
                        (fx + 5, 15.5, 0), (fx - b.wall - b.sleeve_len - 1.4, 15.5, 0)])
        keep.append(sg.Polygon([(q[0], q[1]) for q in pts]))
    outline = outline.difference(union2(*keep))
    plate = extrude(outline, "xy", d0, d1)
    adds = []
    for (x, y, _) in pi_holes_B(P):
        adds.append(cyl(3.0, (x, y, d1 - 0.01), (x, y, P.pi_z)))
    # PCA9685 tray rim
    pc = P.pca
    x0, x1 = b.pca_x0 - 0.4, b.pca_x0 + pc.W + 0.4
    y0, y1 = -pc.L / 2 - 0.4, pc.L / 2 + 0.4
    rim = extrude(rect2(x0 - 1.6, x1 + 1.6, y0 - 1.6, y1 + 1.6).difference(rect2(x0, x1, y0, y1)), "xy", d1 - 0.01, d1 + 2.0)
    adds.append(rim)
    part = fuse(plate, *adds)
    tools = []
    for (x, y, _) in pi_holes_B(P):
        tools.append(cyl(I.m25_d / 2, (x, y, P.pi_z + 0.1), (x, y, P.pi_z - I.m25_L - 0.5)))
    for (x, y) in deck_posts(P):
        tools.append(cyl(f.m3_clear / 2, (x, y, d0 - 1), (x, y, d1 + 3)))
    # zip-tie slots for the PCA9685 (ties run along X outside the header block)
    for yy in (-pc.L / 2 + 5.0, pc.L / 2 - 3.0):
        for xx in (x0 - 4.5, x1 + 4.5):
            tools.append(box(xx - 1.2, xx + 1.2, yy - 2.2, yy + 2.2, d0 - 1, d1 + 3))
    # cable pass-throughs: power (rear, both sides), front sensor harness
    for sy in (-1, 1):
        tools.append(extrude(slot2((-52.0, sy * 36.0), 5.0, 9.0, 0), "xy", d0 - 1, d1 + 3))
        tools.append(extrude(slot2((58.0, sy * 14.0), 3.5, 5.0, 90), "xy", d0 - 1, d1 + 3))
    # vent / lightening slots under the Pi
    for xx in (-35.0, -25.0, -15.0, -5.0):
        tools.append(extrude(slot2((xx, 0.0), 2.5, 12.0, 90), "xy", d0 - 1, d1 + 3))
    return cut(part, *tools)


# --------------------------------------------------------------- lid


def lid(P):
    b, f = P.body, P.fit
    l0, l1 = P.lid_z
    plate = chamfer_at_z(extrude(octagon(P), "xy", l0, l1), l1, 1.2)
    # locating lips (front, rear, sides), clear of the lid bosses and socket columns
    xi, yi = x_in(P), y_in(P)
    lips = []
    for s in (-1, 1):
        lips.append(box(s * (xi - 0.3), s * (xi - 2.3), -18, 18, l0 - 3, l0 + 0.01))
        lips.append(box(18, 45, s * (yi - 0.3), s * (yi - 2.3), l0 - 3, l0 + 0.01))
        lips.append(box(-45, -18, s * (yi - 0.3), s * (yi - 2.3), l0 - 3, l0 + 0.01))
    part = fuse(plate, *lips)
    tools = []
    for (x, y) in lid_bosses(P):
        tools.append(cyl(f.m3_clear / 2, (x, y, l0 - 1), (x, y, l1 + 1)))
    # cooler intake vents
    for xx in (-41.0, -34.0, -27.0, -20.0, -13.0, -6.0, 1.0, 8.0):
        tools.append(extrude(slot2((xx, 0.0), 1.5, 15.0, 90), "xy", l0 - 4, l1 + 1))
    # eye bar screws + FFC slots
    for (x, y) in eyebar_screws(P):
        tools.append(cyl(f.m3_clear / 2, (x, y, l0 - 4), (x, y, l1 + 1)))
    for s in (-1, 1):
        tools.append(extrude(ffc_slot2(P, s), "xy", l0 - 4, l1 + 1))
    return cut(part, *tools)


def eyebar_screws(P):
    return [(EYEBAR_FOOT[0] + 4.0, 16.0), (EYEBAR_FOOT[0] + 4.0, -16.0)]


EYEBAR_FOOT = (42.0, 66.0)   # X range of the eye-bar foot


def ffc_slot2(P, s):
    h = P.body.cam_baseline / 2
    return rect2(48.0, 52.0, s * h - 9.5, s * h + 9.5)


# ------------------------------------------------------------ eye bar


def eye_bar(P):
    b, c, f = P.body, P.cam, P.fit
    l1 = P.lid_z[1]
    M0 = cam_frame(P)
    h = b.cam_baseline / 2
    ft = b.eyebar_foot_t
    # plate (in the camera-plate frame, z from 1 (pads 0..1) to 1 + t)
    z_lens = M0[2, 3]
    y_bot = -(z_lens - (l1 + ft) + 1.5) / math.cos(math.radians(b.cam_pitch_down))
    outline = union2(hull2(circle2((-h, 0), 16.0), circle2((h, 0), 16.0)),
                     rect2(-h - 16.0, h + 16.0, y_bot, 0.0))
    plate = place(extrude(outline, "xy", 1.0, 1.0 + b.eyebar_t), M0)
    foot2 = rect2(EYEBAR_FOOT[0], EYEBAR_FOOT[1], -(h + 16.0), h + 16.0).intersection(octagon(P, 1.0))
    foot = extrude(foot2, "xy", l1, l1 + ft)
    # trim the plate bottom flush with the lid top
    plate = cut(plate, box(0, 120, -80, 80, l1 - 30, l1 + 0.01))
    # gussets behind the plate (between the cameras)
    gus = []
    for yy in (-10.0, 10.0):
        q0 = apply(M0, [(0, y_bot + 2.0, 1.0)])[0]
        q1 = apply(M0, [(0, 2.0, 1.0)])[0]
        poly = sg.Polygon([(EYEBAR_FOOT[0] + 0.5, l1 + ft - 0.01), (q0[0] + 0.8, l1 + ft - 0.01), (q1[0] + 0.8, q1[2])])
        gus.append(extrude(poly, "xz", yy - 2.0, yy + 2.0))
    pads = []
    for s in (-1, 1):
        for (hx, hy) in C.cam_holes(P):
            pads.append(place(cyl(2.3, (s * h + hx, hy, 0.0), (s * h + hx, hy, 1.05)), M0))
    part = fuse(plate, foot, *gus, *pads)
    tools = []
    for s in (-1, 1):
        # lens-holder window (square, holder passes through the plate)
        tools.append(place(box(s * h - c.holder / 2 - 0.4, s * h + c.holder / 2 + 0.4, -c.holder / 2 - 0.4,
                               c.holder / 2 + 0.4, -1, 10), M0))
        for (hx, hy) in C.cam_holes(P):
            tools.append(place(cyl(f.m2_pilot / 2, (s * h + hx, hy, -0.5), (s * h + hx, hy, 1.0 + b.eyebar_t - 1.0)), M0))
        tools.append(extrude(ffc_slot2(P, s), "xy", l1 - 1, l1 + ft + 1))
    for (x, y) in eyebar_screws(P):
        tools.append(cyl(f.m3_clear / 2, (x, y, l1 - 1), (x, y, l1 + ft + 1)))
    return cut(part, *tools)


# --------------------------------------------------------- small parts


def oled_clamp(P):
    o = P.oled
    Mo = oled_pose(P)
    zv = Mo[2, 3]
    xin = x_in(P)
    pcb_back = xin - 1.6
    z0 = P.body.oled_z0
    outline = rect2(-(OLED_BOSS_Y + 3.5), OLED_BOSS_Y + 3.5, z0 - 1.0, z0 + o.h - 5.5)
    outline = outline.difference(rect2(-13.5, 13.5, z0 + 3.0, z0 + o.h + 2))
    part = extrude(outline, "yz", pcb_back - 3.0, pcb_back)
    tools = [cyl(P.fit.m2_clear / 2, (pcb_back - 4, s * OLED_BOSS_Y, zv + OLED_BOSS_DZ),
                 (pcb_back + 1, s * OLED_BOSS_Y, zv + OLED_BOSS_DZ)) for s in (-1, 1)]
    return cut(part, *tools)


def battery_door(P):
    b, f = P.body, P.fit
    zf = P.floor_top
    zc = zf + P.batt.H / 2 + 1
    xo = -b.L / 2
    plate = box(xo - 2.5, xo, -(b.door_screw_y + 5), b.door_screw_y + 5, P.tub_z[0] + 0.5, zf + P.batt.H + 4.0)
    lip = box(xo - 0.01, xo + 2.0, -(P.batt.W / 2 + 0.7), P.batt.W / 2 + 0.7, zf + 0.3, zf + P.batt.H + 0.7)
    part = fuse(plate, lip)
    tools = [cyl(f.m3_clear / 2, (xo - 3.5, s * b.door_screw_y, zc), (xo + 1, s * b.door_screw_y, zc)) for s in (-1, 1)]
    tools.append(box(xo - 3.5, xo - 1.2, -8, 8, zf + P.batt.H + 1.0, zf + P.batt.H + 4.5))   # finger notch
    return cut(part, *tools)


def socket_cover(P):
    """Blanking plate, P frame (sits in the socket recess, same 4 bolts)."""
    p, f = P.pod, P.fit
    xw0 = p.web_x_in - p.web_t
    wz0, wz1 = P.web_z
    hw = p.width / 2
    plate = box(xw0, xw0 + 3.0, -hw, hw, wz0, wz1)
    bosses = [cyl(4.0, (xw0 + 2.99, yy, zz), (xw0 + 5.0, yy, zz)) for (yy, zz) in socket_bolt_pts_P(P)]
    part = fuse(plate, *bosses)
    tools = [cyl(f.m3_clear / 2, (xw0 - 1, yy, zz), (xw0 + 6, yy, zz)) for (yy, zz) in socket_bolt_pts_P(P)]
    return cut(part, *tools)


def body_parts(P):
    """name -> shape in B (socket_cover is returned in the P frame)."""
    return {
        "chassis": chassis(P),
        "deck": deck(P),
        "lid": lid(P),
        "eye_bar": eye_bar(P),
        "oled_clamp": oled_clamp(P),
        "battery_door": battery_door(P),
        "socket_cover": socket_cover(P),
    }


def body_components(P):
    """Purchased parts in B: name -> (shape, M, kind)."""
    E = electronics_poses(P)
    out = {
        "pi5": (C.pi5(P), E["pi5"], "Raspberry Pi 5 + Active Cooler"),
        "pca9685": (C.pca9685(P), E["pca9685"], "PCA9685 16-ch servo driver"),
        "battery": (C.blockpart(P.batt.L, P.batt.W, P.batt.H), E["battery"], "2S LiPo"),
        "ubec": (C.blockpart(P.ubec.L, P.ubec.W, P.ubec.H), E["ubec"], "6 V UBEC"),
        "pi_buck": (C.blockpart(P.buck.L, P.buck.W, P.buck.H), E["pi_buck"], "5.1 V buck"),
        "switch": (C.toggle_switch(), E["switch"], "toggle switch"),
        "oled": (C.oled13(P), E["oled"], "1.3in OLED"),
    }
    for k in ("tof_C", "tof_L", "tof_R"):
        out[k] = (C.vl53(P), E[k], "VL53L1X carrier")
    for k in ("cam_L", "cam_R"):
        out[k] = (C.ov9281(P), E[k], "OV9281 camera")
    fem = C.connector_2x3(P, male=False)
    for leg in P.LEGS:
        M = pod_M(P, leg) @ T(P.pod.web_x_in - P.pod.web_t, 0, P.pod.conn_z) @ Rz(180)
        out[f"conn_{leg}"] = (fem, M, "dupont_2x3_female")
    return out


def body_fasteners(P):
    """(shape, M in B, kind) for the body hardware."""
    b, I = P.body, P.ins
    out = []
    z1 = P.tub_z[1]
    l0, l1 = P.lid_z
    for (x, y) in lid_bosses(P):
        out.append((C.button_screw(3, 8), T(x, y, l1), "M3x8_button"))
        out.append((C.insert(4.6, I.m3_long_L), T(x, y, z1), "M3_insert"))
    d0, d1 = P.deck_z
    for (x, y) in deck_posts(P):
        out.append((C.button_screw(3, 8), T(x, y, d1), "M3x8_button"))
        out.append((C.insert(4.6, I.m3_long_L), T(x, y, d0), "M3_insert"))
    for (x, y, _) in pi_holes_B(P):
        out.append((C.button_screw(2.5, 5), T(x, y, P.pi_z + P.pi.pcb_t), "M2.5x5_button"))
        out.append((C.insert(3.5, I.m25_L, 2.5), T(x, y, P.pi_z), "M2.5_insert"))
    for (x, y) in eyebar_screws(P):
        out.append((C.socket_screw(3, 12), T(x, y, l1 + b.eyebar_foot_t), "M3x12_socket"))
        out.append((C.nyloc(), T(x, y, l0) @ Rx(180), "M3_nyloc"))
    zc = P.floor_top + P.batt.H / 2 + 1
    for s in (-1, 1):
        out.append((C.button_screw(3, 8), T(-b.L / 2 - 2.5, s * b.door_screw_y, zc) @ Ry(-90), "M3x8_button"))
        out.append((C.insert(4.6, I.m3_long_L), T(-b.L / 2, s * b.door_screw_y, zc) @ Ry(-90), "M3_insert"))
    # socket inserts (24) - pods bolt into these
    for leg in P.LEGS:
        M = pod_M(P, leg)
        x_rec = P.pod.web_x_in - P.pod.web_t
        for (yy, zz) in socket_bolt_pts_P(P):
            out.append((C.insert(4.6, I.m3_long_L), M @ T(x_rec, yy, zz) @ Ry(90), "M3_insert"))
    # sensor screws
    E = electronics_poses(P)
    for k in ("tof_C", "tof_L", "tof_R"):
        for hp in tof_hole_pts(P):
            out.append((C.pan_screw(2, 5), E[k] @ T(hp[0], hp[1], -P.tof.t) @ Rx(180), "M2x5_self_tap"))
    for k in ("cam_L", "cam_R"):
        for (hx, hy) in C.cam_holes(P):
            out.append((C.pan_screw(2, 5), E[k] @ T(hx, hy, -P.cam.pcb_t) @ Rx(180), "M2x5_self_tap"))
    Mo = oled_pose(P)
    zv = Mo[2, 3]
    for s in (-1, 1):
        out.append((C.pan_screw(2, 6), T(x_in(P) - 1.6 - 3.0, s * OLED_BOSS_Y, zv + OLED_BOSS_DZ) @ Ry(-90), "M2x6_self_tap"))
    return out
