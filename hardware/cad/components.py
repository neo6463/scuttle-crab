"""Envelope models of purchased parts (servos, boards, sensors, fasteners).

These are *keep-out envelopes*, deliberately a little conservative, used for
fit/interference checks, the STEP assembly and the renders.  All dimensions
come from params.py (see SOURCES there for provenance and confidence).
"""
from __future__ import annotations

import math

import numpy as np

from geom import box, cyl, extrude, fuse, cut, hull2, circle2, rect2, place, Rx, Ry, Rz, T, hexprism, cone

# ------------------------------------------------------------------ servo


def servo_frame_x(P):
    """Helper numbers in the servo frame S: shaft axis at origin on the case
    bottom plane, case along -x, width along y, shaft along +z."""
    s = P.servo
    x0, x1 = -(s.L - s.e_shaft), s.e_shaft
    xc = 0.5 * (x0 + x1)
    return x0, x1, xc


def mg90s(P, with_cable=True):
    s = P.servo
    x0, x1, xc = servo_frame_x(P)
    w = s.W / 2
    lower = box(x0, x1, -w, w, 0, s.H_tab)
    tabs = box(xc - s.L_tabs / 2, xc + s.L_tabs / 2, -w, w, s.H_tab, s.H_tab + s.t_tab)
    for sx in (-1, 1):
        tabs = cut(tabs, cyl(s.hole_d / 2, (xc + sx * s.hole_pitch / 2, 0, s.H_tab - 1), (xc + sx * s.hole_pitch / 2, 0, s.H_tab + s.t_tab + 1)))
    upper = box(x0, x1, -w, w, s.H_tab + s.t_tab, s.H_cover)
    boss = cyl(s.boss_d / 2, (0, 0, s.H_cover - 0.01), (0, 0, s.H_boss))
    spline = cyl(s.spline_d / 2, (0, 0, s.H_boss - 0.01), (0, 0, s.H_total))
    parts = [lower, tabs, upper, boss, spline]
    if with_cable:
        parts.append(box(x0 - 3.0, x0 + 0.01, -1.8, 1.8, s.cable_exit_z - 0.65, s.cable_exit_z + 0.65))
    return fuse(*parts)


def horn(P):
    """Single-arm horn, frame: shaft axis at origin, horn TOP face at z=0,
    arm pointing +x, hub below."""
    h = P.horn
    outline = hull2(circle2((0, 0), h.w_root / 2), circle2((h.arm_len - h.w_tip / 2, 0), h.w_tip / 2))
    arm = extrude(outline, "xy", -h.arm_t, 0)
    hub = cyl(h.hub_d / 2, (0, 0, -h.arm_t - h.hub_h), (0, 0, -h.arm_t + 0.01))
    out = fuse(arm, hub)
    # spline bore (servo spline ends 0.1 below the horn top) + screw hole
    out = cut(out, cyl(P.servo.spline_d / 2 + 0.05, (0, 0, -h.arm_t - h.hub_h - 0.1), (0, 0, -0.1)),
              cyl(1.1, (0, 0, -5), (0, 0, 1)))
    return out


def bearing623(P):
    b = P.bearing
    return cut(cyl(b.D / 2, (0, 0, 0), (0, 0, b.B)), cyl(b.d / 2, (0, 0, -1), (0, 0, b.B + 1)))


# ----------------------------------------------------------- electronics


def pi5(P):
    """Raspberry Pi 5 + Active Cooler. Frame: PCB bottom-left corner at
    origin (drawing orientation: GPIO along +y edge, USB/RJ45 at +x edge),
    PCB bottom face at z=0."""
    p = P.pi
    pcb = box(0, p.L, 0, p.W, 0, p.pcb_t)
    for hx in (p.hole_inset, p.hole_inset + p.hole_dx):
        for hy in (p.hole_inset, p.hole_inset + p.hole_dy):
            pcb = cut(pcb, cyl(p.hole_d / 2, (hx, hy, -1), (hx, hy, p.pcb_t + 1)))
    zt = p.pcb_t
    ports = box(p.L - 21.5, p.L + p.port_overhang, 2.0, p.W - 2.0, zt, zt + p.top_h)
    gpio = box(7.1, 58.1, p.W - 6.2, p.W - 1.0, zt, zt + 8.5)
    cooler = box(1.0, 1.0 + p.cooler_L, 7.0, 7.0 + p.cooler_W, zt, zt + p.cooler_h)
    hdmi = box(20.0, 45.0, -1.5, 6.0, zt, zt + 3.6)
    usbc = box(7.0, 16.0, -1.5, 6.0, zt, zt + 3.3)
    under = box(5.0, p.L - 5.0, 7.0, p.W - 7.0, -p.bottom_h, 0.01)   # clear of the M2.5 standoffs
    return fuse(pcb, ports, gpio, cooler, hdmi, usbc, under)


def ov9281(P):
    """Camera: frame origin on the lens axis at the PCB FRONT face, optical
    axis +z, board x along hole pitch (21), y along 12.5 pitch."""
    c = P.cam
    x0, y0 = -c.lens_cx, -c.lens_cy
    pcb = box(x0, x0 + c.bw, y0, y0 + c.bh, -c.pcb_t, 0)
    for hx in (c.hole_inset, c.hole_inset + c.hole_dx):
        for hy in (c.bh - c.hole_inset, c.bh - c.hole_inset - c.hole_dy):
            pcb = cut(pcb, cyl(c.hole_d / 2, (x0 + hx, y0 + hy, -3), (x0 + hx, y0 + hy, 1)))
    hold = box(-c.holder / 2, c.holder / 2, -c.holder / 2, c.holder / 2, 0, c.holder_h)
    lens = cyl(c.lens_d / 2, (0, 0, c.holder_h - 0.01), (0, 0, c.holder_h + c.lens_h))
    back = box(x0 + 3, x0 + c.bw - 3, y0 + 2, y0 + c.bh - 4, -c.pcb_t - c.back_h, -c.pcb_t + 0.01)
    return fuse(pcb, hold, lens, back)


def cam_holes(P):
    """Hole centres (x, y) in the camera frame."""
    c = P.cam
    x0, y0 = -c.lens_cx, -c.lens_cy
    return [(x0 + hx, y0 + hy) for hx in (c.hole_inset, c.hole_inset + c.hole_dx)
            for hy in (c.bh - c.hole_inset, c.bh - c.hole_inset - c.hole_dy)]


def vl53(P):
    """ToF carrier: origin at sensor centre on PCB FRONT face, looking +z,
    board x to the right, y up (holes on the right edge)."""
    t = P.tof
    x0, y0 = -t.sensor_x, -t.sensor_y
    pcb = box(x0, x0 + t.w, y0, y0 + t.h, -t.t, 0)
    for hy in (t.hole_edge, t.h - t.hole_edge):
        hx = t.w - t.hole_edge
        pcb = cut(pcb, cyl(t.hole_d / 2, (x0 + hx, y0 + hy, -3), (x0 + hx, y0 + hy, 1)))
    chip = box(-2.45, 2.45, -1.25, 1.25, 0, 1.6)
    hdr = box(x0 + 0.1, x0 + 2.6, y0 + 0.5, y0 + t.h - 0.5, -t.t - t.header_h, -t.t + 0.01)
    return fuse(pcb, chip, hdr)


def vl53_holes(P):
    t = P.tof
    x0, y0 = -t.sensor_x, -t.sensor_y
    return [(x0 + t.w - t.hole_edge, y0 + hy) for hy in (t.hole_edge, t.h - t.hole_edge)]


def oled13(P):
    """OLED: origin at viewing-area centre on the GLASS front face, looking
    +z; PCB x across, y up."""
    o = P.oled
    pcb_y0 = -o.view_cy
    glass_t = 1.6
    pcb = box(-o.w / 2, o.w / 2, pcb_y0, pcb_y0 + o.h, -glass_t - 1.6, -glass_t)
    glass = box(-34.5 / 2, 34.5 / 2, -11.5, 11.5, -glass_t, 0)
    pins = box(-6.0, 6.0, pcb_y0 + o.h - 4.0, pcb_y0 + o.h - 1.0, -glass_t - 1.6 - o.pins_h, -glass_t - 1.6 + 0.01)
    return fuse(pcb, glass, pins)


def pca9685(P):
    """Origin at board bottom-left corner, board bottom face z=0."""
    c = P.pca
    pcb = box(0, c.L, 0, c.W, 0, c.t)
    parts = box(1.5, c.L - 1.5, 1.5, c.W - 1.5, c.t, c.parts_h)
    hdr = box(15.0, 56.0, 1.0, 10.0, c.t, c.t + c.header_h)
    return fuse(pcb, parts, hdr)


def blockpart(L, W, H):
    return box(0, L, 0, W, 0, H)


def connector_2x3(P, male=True):
    """Dupont 2x3 housing, mating direction -x (towards the body).
    Origin at the mating face centre; housing extends +x."""
    c = P.conn
    body = box(0, c.L, -c.w / 2, c.w / 2, -c.h / 2, c.h / 2)
    if male:
        pins = box(-c.mate, 0.01, -c.w / 2 + 1.0, c.w / 2 - 1.0, -c.h / 2 + 1.0, c.h / 2 - 1.0)
        body = fuse(body, pins)
    else:   # socket contacts: pocket that receives the male pin block
        body = cut(body, box(-0.1, c.mate + 0.5, -c.w / 2 + 0.9, c.w / 2 - 0.9, -c.h / 2 + 0.9, c.h / 2 - 0.9))
    return body


def toggle_switch():
    body = box(-6.5, 6.5, -4.0, 4.0, -11.0, 0)
    bush = cyl(3.0, (0, 0, 0), (0, 0, 7.0))
    lever = cyl(1.2, (0, 0, 7.0), (0, 0, 17.0))
    return fuse(body, bush, lever)


# ------------------------------------------------------------- fasteners


def socket_screw(d, L, head_d=None, head_h=None):
    """ISO 4762 socket head, origin under the head, shank along -z."""
    head_d = head_d or 1.83 * d
    head_h = head_h or d
    return fuse(cyl(head_d / 2, (0, 0, 0), (0, 0, head_h)), cyl(d / 2 * 0.98, (0, 0, 0.01), (0, 0, -L)))


def button_screw(d, L):
    head_d, head_h = 1.9 * d, 0.55 * d
    return fuse(cyl(head_d / 2, (0, 0, 0), (0, 0, head_h)), cyl(d / 2 * 0.98, (0, 0, 0.01), (0, 0, -L)))


def pan_screw(d, L):
    return fuse(cyl(0.9 * d, (0, 0, 0), (0, 0, 0.65 * d)), cyl(d / 2 * 0.9, (0, 0, 0.01), (0, 0, -L)))


def nyloc(d=3.0):
    af = 5.5 if d == 3.0 else 1.8 * d
    return cut(hexprism(af, (0, 0, 0), (0, 0, 4.0)), cyl(d / 2, (0, 0, -1), (0, 0, 5)))


def insert(od=4.6, L=5.7, d=3.0):
    return cut(cyl(od / 2, (0, 0, 0), (0, 0, -L)), cyl(d / 2, (0, 0, 1), (0, 0, -L - 1)))


def shim(d=3.0, D=5.0, t=0.5):
    return cut(cyl(D / 2, (0, 0, 0), (0, 0, t)), cyl(d / 2 + 0.1, (0, 0, -1), (0, 0, t + 1)))


def spacer(d=3.0, D=5.0, L=1.5):
    return cut(cyl(D / 2, (0, 0, 0), (0, 0, L)), cyl(d / 2 + 0.1, (0, 0, -1), (0, 0, L + 1)))


# Nominal masses (g) of purchased parts used for the weight budget.
MASS = {
    "MG90S": None,  # from params
    "horn": 0.4,
    "623ZZ": None,
    "M3x10_socket": 0.95, "M3x8_socket": 0.85, "M3x10_button": 0.85,
    "M3x50_socket": 3.15, "M3_nyloc": 0.35, "M3_insert": 0.35,
    "M3_insert_short": 0.25, "M2x8_self_tap": 0.25, "M2x6_self_tap": 0.2,
    "M2.5x6": 0.25, "M2.5_insert": 0.2, "shim_3x5x0.5": 0.05, "spacer_3x5x1.5": 0.15,
    "dupont_2x3": 0.6, "dupont_2x3_female": 0.6, "toggle_switch": 4.0,
    "M3x8_button": 0.75, "M2.5x5_button": 0.2, "M3x12_socket": 1.1, "M2x5_self_tap": 0.15,
}
