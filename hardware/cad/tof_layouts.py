"""Compare VL53 ToF sensor layouts (3 sensors) on the SCUTTLE body.

  A  current        : all three on the front wall (centre pitched 25 deg down, two at +-35 deg yaw), z = 47 mm
  B  rear + sides   : one rear, one left, one right, nothing on the face (mounted high, pitched up)
  B0 rear + sides   : the same, but at the current low height and horizontal (why height matters)
  C  hybrid         : front centre pitched down (ground / cliff) + left + right (high, pitched up)

Metrics per sensor / layout
  * leg occlusion: share of the gait cycle in which the robot's own legs (CAD meshes, posed through the
    selected tripod and 4-leg gaits) block > 2 % of the field of view (17 x 17 rays out to 400 mm, exact
    ray-triangle tests against the posed meshes);
  * floor range: horizontal distance at which the floor enters the cone (a VL53L1X returns one distance
    for its whole cone, so beyond that range the floor return can mask an obstacle);
  * azimuth coverage around the robot (cameras + ToF) for a 120 mm tall obstacle at 0.3 / 0.6 / 1.0 m;
  * near-ground strip ahead of the front feet (x 140..260 mm, |y| <= 40 mm) - cliff / step detection.

Writes analysis/tof_layout_comparison.{png,csv,json}.
"""
from __future__ import annotations

import csv
import json
import math
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "analysis")

import numpy as np
import trimesh

import assembly as A
import checks as CK
import params
import parts_body as PB
import parts_pod as PP
from geom import T, Rz

# VL53L1X receiver field of view: 27 deg *diagonal* (ST DS12385) over the square 16 x 16 SPAD array, so the
# window is a square pyramid, +-9.6 deg to each side (module mounted square to the wall: edges horizontal/vertical).
DIAG_HALF = math.radians(13.5)
TAN_S = math.tan(DIAG_HALF) / math.sqrt(2)
HALF = math.atan(TAN_S)            # 9.64 deg: half-angle to the side / bottom edge of the window
TOF_RANGE = 1300.0                 # mm, short-distance mode (best ambient immunity)
OBST_H = 120.0                     # mm, obstacle height used for coverage
CAMS = {"75 x 47 deg lens (Arducam B0165)": (75.0, 46.8), "110 x 90 deg lens (wide M12)": (110.0, 90.0)}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def axis(yaw_deg, pitch_up_deg):
    y, p = math.radians(yaw_deg), math.radians(pitch_up_deg)
    return unit([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), math.sin(p)])


def layouts(P):
    tp = PB.tof_poses(P)
    cur = {k.replace("tof_", ""): (tp[k][:3, 3].copy(), tp[k][:3, 2].copy(), "ground" if k == "tof_C" else "obstacle")
           for k in tp}
    hx = P.body.L / 2                  # front / rear wall outer face |x|
    hy = P.body.W / 2                  # side wall outer face |y|
    z_hi, pitch = 92.0, 8.0            # high mount: below the lid, clear of the bracket ears; 8 deg up
    side_x = 40.0                      # just behind the front corner facet, clear of the middle leg (sweep: 1 % occlusion)
    # rear: beside the power switch (y 0, z 95) and above the Pi port window (top z 86)
    hi = {"rear": (np.array([-hx + 1.0, 18.0, 94.0]), axis(180, pitch), "obstacle"),
          "left": (np.array([side_x, hy - 1.0, z_hi]), axis(90, pitch), "obstacle"),
          "right": (np.array([side_x, -hy + 1.0, z_hi]), axis(-90, pitch), "obstacle")}
    lo = {"rear": (np.array([-hx + 1.0, 0.0, 47.0]), axis(180, 0), "obstacle"),
          "left": (np.array([side_x, hy - 1.0, 47.0]), axis(90, 0), "obstacle"),
          "right": (np.array([side_x, -hy + 1.0, 47.0]), axis(-90, 0), "obstacle")}
    return {
        "A": ("A  current: 3 x front", cur),
        "B": ("B  rear + left + right (high, 8° up)", hi),
        "B0": ("B0 rear + left + right (low, level)", lo),
        "C": ("C  front-down + left + right", {"front-down": cur["C"], "left": hi["left"], "right": hi["right"]}),
    }


def sensor_frame(a):
    """(forward, right, up) of a sensor whose window edges are horizontal / vertical."""
    a = unit(a)
    up = np.array([0.0, 0.0, 1.0]) - a[2] * a
    up = unit(up) if np.linalg.norm(up) > 1e-6 else unit(np.cross(a, [0.0, 1.0, 0.0]))
    return a, np.cross(a, up), up


def cone_rays(a, n=17):
    """n x n rays spread evenly (in tangent space) over the square field of view around a."""
    a, r, u = sensor_frame(a)
    g = np.linspace(-TAN_S, TAN_S, n)
    X, Y = np.meshgrid(g, g)
    v = a[None] + X.reshape(-1, 1) * r[None] + Y.reshape(-1, 1) * u[None]
    return v / np.linalg.norm(v, axis=1)[:, None]


def in_fov(S, a, X):
    f_, r, u = sensor_frame(a)
    v = X - S
    f = v @ f_
    return f > 1e-6 and abs(v @ r) <= f * TAN_S and abs(v @ u) <= f * TAN_S


def floor_range(S, a):
    """Horizontal distance from the sensor at which the lowest ray of the cone meets the floor."""
    pitch = math.asin(max(-1.0, min(1.0, a[2])))
    dep = HALF - pitch
    return math.inf if dep <= 0 else S[2] / math.tan(dep)


class Group:
    """Triangles of one pod part group (pod frame) with per-triangle bounding spheres for culling,
    plus a few surface points for the top-view plot."""

    def __init__(self, m, n_pts):
        mesh = m.to_mesh()
        V = np.asarray(mesh.vert_properties)[:, :3].astype(float)
        F = np.asarray(mesh.tri_verts)
        self.tris = V[F]                                              # (n, 3, 3)
        self.c = self.tris.mean(1)
        self.r = np.linalg.norm(self.tris - self.c[:, None, :], axis=2).max(1)
        tm = trimesh.Trimesh(V, F, process=False)
        self.pts = np.asarray(trimesh.sample.sample_surface_even(tm, n_pts, seed=1)[0])


def apply(M, pts):
    return pts @ M[:3, :3].T + M[:3, 3]


def leg_angles(g, smp):
    """Joint angles of every leg over the cycle; swing legs: linear yaw + 35 deg lift bump
    (same reconstruction as checks.gait_clearance)."""
    n = len(smp)
    th = {l: np.full(n, np.nan) for l in g.legs}
    al = {l: np.full(n, np.nan) for l in g.legs}
    for i, s in enumerate(smp):
        for l, r in s["legs"].items():
            th[l][i], al[l][i] = r["th"], r["al"]
    for l in g.legs:
        t, a = th[l], al[l]
        idx = np.arange(n)
        good = ~np.isnan(t)
        t2 = np.interp(idx, idx[good], t[good], period=n)
        a2 = np.interp(idx, idx[good], a[good], period=n)
        bump = np.zeros(n)
        sw = np.where(~good)[0]
        if len(sw):
            runs, cur = [], [sw[0]]
            for k in sw[1:]:
                if k == cur[-1] + 1:
                    cur.append(k)
                else:
                    runs.append(cur)
                    cur = [k]
            runs.append(cur)
            for rr in runs:
                for j, k in enumerate(rr):
                    bump[k] = 35.0 * math.sin(math.pi * (j + 1) / (len(rr) + 1))
        th[l], al[l] = t2, a2 + bump
    return th, al


def rays_hit(O, D, tri, rng, chunk=3000):
    """Moller-Trumbore: which of the rays O + t*D (D unit, (m,3)) hit any triangle (k,3,3) at 0 < t < rng."""
    hit = np.zeros(len(D), bool)
    for k0 in range(0, len(tri), chunk):
        tr = tri[k0:k0 + chunk]
        v0 = tr[:, 0]
        e1, e2 = tr[:, 1] - v0, tr[:, 2] - v0                          # (k,3)
        p = np.cross(D[:, None, :], e2[None, :, :])                     # (m,k,3)
        det = np.einsum("kj,mkj->mk", e1, p)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        sv = O - v0                                                     # (k,3)
        u = np.einsum("kj,mkj->mk", sv, p) * inv
        q = np.cross(sv, e1)                                            # (k,3)
        w = (D @ q.T) * inv                                             # (m,k)
        t = (e2 * q).sum(1)[None, :] * inv
        hit |= (ok & (u >= 0) & (w >= 0) & (u + w <= 1) & (t > 1e-6) & (t < rng)).any(1)
    return hit


def occlusion(S, a, frame, groups, rays, rng=400.0):
    """Share of the cone's rays (out to rng) that hit the robot's own pods, by exact ray-triangle tests."""
    hit = np.zeros(len(rays), bool)
    for gk, M in frame:
        g = groups[gk]
        R, t = M[:3, :3], M[:3, 3]
        v = g.c @ R.T + t - S
        d = np.linalg.norm(v, axis=1)
        dd = np.maximum(d, 1e-9)
        ang = np.arccos(np.clip((v @ a) / dd, -1.0, 1.0))
        lim = DIAG_HALF + np.arcsin(np.clip(g.r / dd, 0.0, 1.0))      # conservative: window corner
        keep = (d - g.r < rng) & ((ang <= lim) | (d <= g.r))
        if keep.any():
            hit |= rays_hit(S, rays, g.tris[keep] @ R.T + t, rng)
    return float(hit.mean())


def frame_points(frame, groups):
    return np.vstack([apply(M, groups[gk].pts) for gk, M in frame])


def cameras(P):
    out = []
    for k, M in PB.cam_poses(P).items():
        R = M[:3, :3]
        # optical axis = the frame axis pointing forward
        ax = max((R[:, i] * s for i in range(3) for s in (1, -1)), key=lambda v: v[0])
        out.append((M[:3, 3].copy(), unit(ax)))
    return out


def cam_sees(cams, X, hfov, vfov):
    """Both cameras (stereo) see point X."""
    for C, ax in cams:
        v = X - C
        yaw_ax, yaw_v = math.atan2(ax[1], ax[0]), math.atan2(v[1], v[0])
        dyaw = (yaw_v - yaw_ax + math.pi) % (2 * math.pi) - math.pi
        el_ax = math.asin(ax[2])
        el_v = math.atan2(v[2], math.hypot(v[0], v[1]))
        if abs(dyaw) > math.radians(hfov / 2) or abs(el_v - el_ax) > math.radians(vfov / 2):
            return False
    return True


def in_cone(S, a, X):
    v = X - S
    return in_fov(S, a, X) and math.hypot(v[0], v[1]) <= TOF_RANGE


def tof_sees(S, a, kind, X):
    v = X - S
    if not in_fov(S, a, X):
        return False
    hd = math.hypot(v[0], v[1])
    if hd > TOF_RANGE:
        return False
    if kind == "obstacle":
        return hd < floor_range(S, a)
    # ground-looking sensor: sees the point only if it is nearer than where its rays meet the floor
    return X[2] >= 0 and hd < floor_range(S, a)


def coverage(sensors, cams, hfov, vfov, R_ring, step=1.0):
    phis = np.arange(-180.0, 180.0, step)
    cov_cam, cov_any = np.zeros(len(phis), bool), np.zeros(len(phis), bool)
    zs = np.arange(5.0, OBST_H + 0.1, 5.0)
    for i, ph in enumerate(phis):
        x, y = R_ring * math.cos(math.radians(ph)), R_ring * math.sin(math.radians(ph))
        pts = [np.array([x, y, z]) for z in zs]
        c = any(cam_sees(cams, X, hfov, vfov) for X in pts)
        t = any(tof_sees(S, a, kind, X) for (S, a, kind) in sensors.values() for X in pts)
        cov_cam[i], cov_any[i] = c, c or t
    return phis, cov_cam, cov_any


def blind_arcs(phis, cov):
    arcs, start = [], None
    n = len(phis)
    k0 = int(np.argmax(cov)) if cov.any() else 0   # start the scan on a covered direction
    for j in range(n + 1):
        k = (k0 + j) % n
        if not cov[k] and start is None:
            start = phis[k]
        if (cov[k] or j == n) and start is not None:
            end = phis[(k - 1) % n]
            arcs.append((start, end, ((end - start) % 360.0) + 1.0))
            start = None
    return arcs


def strip_seen(sensors, cams, hfov, vfov):
    """Share of the ground strip ahead of the front feet (x 140..260, |y| <= 40) seen by a ToF / cameras."""
    xs, ys = np.arange(140.0, 261.0, 5.0), np.arange(-40.0, 41.0, 5.0)
    n = tof = cam = 0
    for x in xs:
        for y in ys:
            X = np.array([x, y, 0.0])
            n += 1
            tof += any(kind == "ground" and in_cone(S, a, X) for (S, a, kind) in sensors.values())
            cam += cam_sees(cams, X, hfov, vfov)
    return tof / n, cam / n


def main():
    P = params.load()
    model = A.Model(P)
    MC = A.MeshCache(model.S)
    G = CK.pod_groups_manifolds(model, MC)
    groups = {g: Group(G[g], n) for g, n in (("static", 1500), ("coxa", 2500), ("leg", 2500))}
    print("triangles per pod:", {k: len(v.tris) for k, v in groups.items()})
    poses = build_poses(P)
    cams = cameras(P)
    L = layouts(P)
    if "--sweep" in sys.argv:
        side_sweep(P, poses, groups)
        return
    rows, summ = [], {}
    _main_body(P, poses, groups, cams, L, rows, summ)


def build_poses(P):
    best, _ = pickle.load(open(os.path.join(OUT, ".gait_cache.pkl"), "rb"))
    gaits = {"tripod": best["6 legs - tripod"][0], "4-leg crawl": best["4 legs - crawl (middle pair lost)"][0]}
    poses = {}
    for gname, (g, smp, sm) in gaits.items():
        th, al = leg_angles(g, smp)
        frames = []
        for i in range(0, len(smp), max(1, len(smp) // 72)):
            frame = []
            for l in P.LEGS:
                if l not in g.legs:
                    continue                                   # pod removed (socket cover fitted)
                Mp = PB.pod_M(P, l)
                Mc = Mp @ Rz(th[l][i])
                Ml = Mc @ PP.lift_rot(P, al[l][i]) @ T(P.pod.c, 0, P.pod.z_L)
                frame += [("static", Mp), ("coxa", Mc), ("leg", Ml)]
            frames.append(frame)
        poses[gname] = frames
    return poses


def side_sweep(P, poses, groups):
    """Left side sensor: x position, height and pitch vs. leg occlusion and the lowest obstacle seen."""
    hy = P.body.W / 2
    print("x   z    pitch | occluded % of tripod+4-leg cycle (max % of window) | floor (mm) | lowest obstacle top seen at 0.3 / 0.6 m")
    for z in (92.0,):
        for x in (20.0, 30.0, 40.0):
            for pitch in (0.0, 2.0, 4.0, 6.0, 8.0):
                S = np.array([x, hy - 1.0 if z < 104 else hy - 8.0, z])
                a = axis(90, pitch)
                rays = cone_rays(a)
                fr = [occlusion(S, a, f, groups, rays) for f in poses["tripod"] + poses["4-leg crawl"]]
                low = [S[2] + d * math.tan(math.radians(pitch) - HALF) for d in (300.0 - S[1] + 0, 600.0 - S[1])]
                print(f"{x:3.0f} {z:4.0f} {pitch:5.0f} | {100 * np.mean([f > 0.02 for f in fr]):5.0f} ({100 * max(fr):3.0f})"
                      f"                    | {min(floor_range(S, a), 9999):6.0f}     | {max(low[0], 0):4.0f} / {max(low[1], 0):4.0f} mm")


def _main_body(P, poses, groups, cams, L, rows, summ):
    for key, (title, sensors) in L.items():
        s_out = {}
        for sname, (S, a, kind) in sensors.items():
            rays = cone_rays(a)
            occ = {}
            for gname, frames in poses.items():
                fr = [occlusion(S, a, f, groups, rays) for f in frames]
                occ[gname] = (100.0 * np.mean([f > 0.02 for f in fr]), 100.0 * max(fr))
            fr_ = floor_range(S, a)
            s_out[sname] = dict(pos=np.round(S, 1).tolist(), axis=np.round(a, 3).tolist(), kind=kind,
                                floor_range_mm=None if math.isinf(fr_) else round(fr_), occlusion=occ)
            rows.append(dict(layout=key, sensor=sname, kind=kind, height_mm=round(S[2]),
                             pitch_deg=round(math.degrees(math.asin(a[2])), 1),
                             floor_range_mm="none" if math.isinf(fr_) else round(fr_),
                             tripod_occluded_pct=round(occ["tripod"][0]), tripod_max_blocked_pct=round(occ["tripod"][1]),
                             crawl4_occluded_pct=round(occ["4-leg crawl"][0]),
                             crawl4_max_blocked_pct=round(occ["4-leg crawl"][1])))
        cov = {}
        for lens, (hf, vf) in CAMS.items():
            cov[lens] = {}
            for Rr in (300.0, 600.0, 1000.0):
                phis, cc, ca = coverage(sensors, cams, hf, vf, Rr)
                arcs = blind_arcs(phis, ca)
                cov[lens][int(Rr)] = dict(cameras_only_pct=round(100 * cc.mean()), with_tof_pct=round(100 * ca.mean()),
                                          largest_blind_arc_deg=round(max((a[2] for a in arcs), default=0)),
                                          rear_covered=bool(ca[np.abs(np.abs(phis) - 180) <= 10].any()),
                                          left_covered=bool(ca[np.abs(phis - 90) <= 10].any()),
                                          right_covered=bool(ca[np.abs(phis + 90) <= 10].any()))
            st = strip_seen(sensors, cams, hf, vf)
            cov[lens]["ground_strip_tof_pct"] = round(100 * st[0])
            cov[lens]["ground_strip_cam_pct"] = round(100 * st[1])
        summ[key] = dict(title=title, sensors=s_out, coverage=cov)
        print(key, title)
        for sname, so in s_out.items():
            print(f"   {sname:10s} {so['kind']:8s} floor at {so['floor_range_mm']} mm  occlusion "
                  + "  ".join(f"{g}: {v[0]:.0f}% of cycle (max {v[1]:.0f}% of cone)" for g, v in so['occlusion'].items()))
        for lens, c in cov.items():
            print("   ", lens, {k: v for k, v in c.items()})
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "tof_layout_comparison.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    json.dump(summ, open(os.path.join(OUT, "tof_layout_comparison.json"), "w"), indent=1)
    plot(P, L, cams, summ, frame_points(poses["tripod"][0], groups))


def plot(P, L, cams, summ, legpts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as Poly, Wedge, Patch
    from matplotlib.lines import Line2D
    BLUE, ORANGE, INK, INK2, GREY = "#257de0", "#f47230", "#191919", "#666666", "#bdbdbd"
    hf, vf = CAMS["75 x 47 deg lens (Arducam B0165)"]
    keys = ["A", "B", "C"]
    fig, axs = plt.subplots(1, 3, figsize=(14.5, 5.6))
    b = P.body
    hx, hy, d = b.L / 2, b.W / 2, b.facet / math.sqrt(2)
    octo = [(hx, hy - d), (hx - d, hy), (-hx + d, hy), (-hx, hy - d), (-hx, -hy + d), (-hx + d, -hy), (hx - d, -hy),
            (hx, -hy + d)]
    lim = 650
    for ax, k in zip(axs, keys):
        title, sensors = L[k]
        # cameras (stereo): wedge from the eye-bar centre to 1 m
        cx = np.mean([c[0] for c in cams], axis=0)
        ax.add_patch(Wedge((cx[0], cx[1]), 1000, -hf / 2, hf / 2, facecolor=BLUE, alpha=0.16, edgecolor=BLUE, lw=1.0))
        # legs at neutral stance (top view of the sampled CAD points) and the body
        ax.scatter(legpts[:, 0], legpts[:, 1], s=0.15, color=GREY, rasterized=True)
        ax.add_patch(Poly(octo, closed=True, facecolor="#f4f4f4", edgecolor=INK2, lw=1.2))
        for sname, (S, a, kind) in sensors.items():
            yaw = math.degrees(math.atan2(a[1], a[0]))
            if kind == "ground":
                pitch = -math.asin(a[2])
                r0 = S[2] / math.tan(pitch + HALF)
                r1 = S[2] / math.tan(max(pitch - HALF, 1e-3))
                ax.add_patch(Wedge((S[0], S[1]), r1, yaw - math.degrees(HALF), yaw + math.degrees(HALF), width=r1 - r0, facecolor="none",
                                   edgecolor=ORANGE, hatch="////", lw=1.2))
                ax.annotate("ground / cliff", (S[0] + r1 * 0.9, S[1]), xytext=(S[0] + 330, S[1] - 170), fontsize=8.5,
                            color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
            else:
                r = min(floor_range(S, a), TOF_RANGE)
                ax.add_patch(Wedge((S[0], S[1]), r, yaw - math.degrees(HALF), yaw + math.degrees(HALF), facecolor=ORANGE, alpha=0.30,
                                   edgecolor=ORANGE, lw=1.2))
                if r < 400:
                    ax.annotate(f"floor at {r:.0f} mm", (S[0] + r * math.cos(math.radians(yaw)),
                                                         S[1] + r * math.sin(math.radians(yaw))),
                                xytext=(S[0] + 260 * math.cos(math.radians(yaw)) + 40,
                                        S[1] + 260 * math.sin(math.radians(yaw)) + (60 if a[1] >= 0 else -80)),
                                fontsize=8.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
        # blind directions at 0.6 m (75 deg lens)
        phis, cc, ca = coverage(sensors, cams, hf, vf, 600.0, step=2.0)
        for ph, c in zip(phis, ca):
            if not c:
                ax.add_patch(Wedge((0, 0), 625, ph - 1, ph + 1, width=25, facecolor="#4d4d4d", edgecolor="none"))
        c6 = summ[k]["coverage"]["75 x 47 deg lens (Arducam B0165)"][600]
        ax.set_title(f"{title}\nseen at 0.6 m: {c6['with_tof_pct']} % of directions (cameras alone "
                     f"{c6['cameras_only_pct']} %)", fontsize=10, color=INK, loc="left")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_xticks([-600, -300, 0, 300, 600])
        ax.set_yticks([-600, -300, 0, 300, 600])
        ax.tick_params(labelsize=8, colors=INK2)
        for sp in ax.spines.values():
            sp.set_color(GREY)
        ax.grid(color="#e6e6e6", lw=0.6)
        ax.text(lim - 20, -lim + 25, "front ->", ha="right", fontsize=8.5, color=INK2)
    axs[0].set_ylabel("y (mm), left +", fontsize=9, color=INK2)
    for ax in axs:
        ax.set_xlabel("x (mm), forward +", fontsize=9, color=INK2)
    handles = [Patch(facecolor=BLUE, alpha=0.3, edgecolor=BLUE, label="stereo cameras (75° lens), to 1 m"),
               Patch(facecolor=ORANGE, alpha=0.4, edgecolor=ORANGE, label="ToF obstacle beam, to where the floor enters"),
               Patch(facecolor="none", edgecolor=ORANGE, hatch="////", label="ToF ground footprint (cliff / step)"),
               Patch(facecolor="#4d4d4d", label="blind directions for a 120 mm obstacle at 0.6 m"),
               Line2D([], [], marker="o", ls="", color=GREY, markersize=4, label="legs (tripod gait, CAD)")]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8.5, frameon=False)
    fig.suptitle("Three ways to place the three VL53L1X sensors (top view)", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(os.path.join(OUT, "tof_layout_comparison.png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
