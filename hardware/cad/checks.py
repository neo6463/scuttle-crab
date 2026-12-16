"""Mechanical verification of the SCUTTLE assembly.

1. static interference + near-contact table (standing pose, all purchased parts)
2. full joint-range sweep of every pod against the body (and its own parts)
3. adjacent-leg clearance map (yaw x yaw grid, stance and swing lift)
4. clearance along the selected gaits (if analysis/.gait_cache.pkl exists)
5. printability: overhang / bridge analysis in print orientation, bed fit
Writes analysis/checks_*.csv and analysis/checks_summary.json.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import assembly as A
import params
import parts_body as PB
import parts_pod as PP
from geom import T, Rz, Rx, Ry
from printing import PRINT, print_shape

OUT = os.path.join(os.path.dirname(HERE), "analysis")

# Designed contacts: (substring a, substring b) -> zero-gap is intended
DESIGNED = [
    ("hip_bracket", "yaw_horn"), ("hip_bracket", "yaw_bearing"), ("hip_bracket", "chassis"),
    ("coxa", "yaw_servo"), ("coxa", "lift_servo"), ("femur_horn", "tibia"), ("femur_pivot", "tibia"),
    ("femur_pivot", "lift_bearing"), ("tibia", "foot_cap"), ("pod_connector", "conn_"), ("chassis", "deck"),
    ("chassis", "lid"), ("chassis", "oled_clamp"), ("chassis", "battery_door"), ("chassis", "battery"),
    ("chassis", "ubec"), ("chassis", "pi_buck"), ("chassis", "switch"), ("chassis", "oled"), ("chassis", "tof_"),
    ("deck", "pca9685"), ("deck", "pi5"), ("lid", "eye_bar"), ("eye_bar", "cam_"), ("oled_clamp", "oled"),
    ("femur_horn", "lift_horn"), ("hip_bracket", "pod_connector"), ("chassis", "conn_"), ("socket_cover", "chassis"),
    ("lift_servo", "lift_horn"), ("yaw_servo", "yaw_horn"),
]

QTY = {n: v["qty"] for n, v in PRINT.items()}
MATERIAL = {n: v["mat"] for n, v in PRINT.items()}


# Designed running clearances below 1 mm (rotation gaps, guide fits)
DESIGNED_GAPS = [
    ("coxa", "hip_bracket"), ("coxa", "femur_pivot"), ("hip_bracket", "yaw_servo"), ("femur_horn", "lift_servo"),
    ("chassis", "pod_connector"), ("conn_", "hip_bracket"), ("deck", "tof_C"),
]


def designed_gap(a, b):
    for x, y in DESIGNED_GAPS:
        if (x in a and y in b) or (x in b and y in a):
            return True
    return False


def designed(a, b):
    for x, y in DESIGNED:
        if (x in a and y in b) or (x in b and y in a):
            return True
    return False


def bb(m):
    b = m.bounding_box()
    return np.array(b[:3]), np.array(b[3:])


# ------------------------------------------------------------------ 1


def static_check(model, MC, insts):
    mans = [MC.placed_manifold(it) for it in insts]
    bbs = [bb(m) for m in mans]
    rows = []
    for i, j in itertools.combinations(range(len(insts)), 2):
        (a0, a1), (b0, b1) = bbs[i], bbs[j]
        if np.any(a0 - 1.0 > b1) or np.any(b0 - 1.0 > a1):
            continue
        v = (mans[i] ^ mans[j]).volume()
        g = 0.0 if v > 0.01 else mans[i].min_gap(mans[j], 1.0)
        if v > 0.01 or g < 1.0:
            a, b = insts[i].name, insts[j].name
            if v > 0.01:
                status = "INTERFERENCE"
            elif g < 0.02 and designed(a, b):
                status = "designed contact"
            elif designed_gap(a, b) or designed(a, b):
                status = "designed clearance"
            else:
                status = "close (<1 mm)"
            rows.append(dict(a=a, b=b, overlap_mm3=round(v, 3), gap_mm=round(g, 3), status=status))
    return rows


# ------------------------------------------------------------------ 2/3


def pod_groups_manifolds(model, MC):
    """Moving groups of one pod: coxa group (P frame), leg group (L frame)."""
    import manifold3d as mf
    Lp = T(model.P.pod.c, 0, model.P.pod.z_L)
    Lpi = np.linalg.inv(Lp)
    grp = {"static": [], "coxa": [], "leg": []}
    for n, (s, g) in model.pod_parts.items():
        grp[g].append(MC.manifold(n).transform(np.eye(4)[:3, :4]))
    for n, (s, M, g, kind) in model.pod_comps.items():
        grp[g].append(MC.manifold(kind).transform(M[:3, :4]))
    out = {}
    for g, lst in grp.items():
        u = lst[0]
        for m in lst[1:]:
            u = u + m
        out[g] = u
    return out


def sweep_check(model, MC, yaw_step=10):
    """Each pod swept over its full yaw x lift range against (a) the body
    shell (chassis, lid, battery door) plus the static brackets of the other
    five pods and (b) its own static bracket group."""
    P = model.P
    G = pod_groups_manifolds(model, MC)
    body = None
    for n in ("chassis", "lid", "battery_door"):
        m = MC.manifold(n)
        body = m if body is None else body + m
    statics = {leg: G["static"].transform(PB.pod_M(P, leg)[:3, :4]) for leg in P.LEGS}
    worst = {}
    for leg in P.LEGS:
        env = body
        for o in P.LEGS:
            if o != leg:
                env = env + statics[o]
        Mp = PB.pod_M(P, leg)
        for th in range(int(P.pod.yaw_min), int(P.pod.yaw_max) + 1, yaw_step):
            for al in (P.pod.lift_min, -10.0, 0.0, 20.0, 45.0, P.pod.lift_max):
                Mc = Mp @ Rz(th)
                Ml = Mc @ PP.lift_rot(P, al) @ T(P.pod.c, 0, P.pod.z_L)
                cx = G["coxa"].transform(Mc[:3, :4])
                lg = G["leg"].transform(Ml[:3, :4])
                for nm, m in (("coxa group", cx), ("leg group", lg)):
                    for tgt_name, tgt in (("body + other pods", env), ("own bracket", statics[leg])):
                        v = (m ^ tgt).volume()
                        gap = 0.0 if v > 0.01 else m.min_gap(tgt, 10.0)
                        k = (leg, nm, tgt_name)
                        cur = worst.get(k)
                        if cur is None or gap < cur[0] or v > cur[2]:
                            worst[k] = (gap, (th, al), max(v, cur[2] if cur else 0.0))
    return [dict(leg=k[0], moving=k[1], against=k[2], min_gap_mm=round(v[0], 2), at_yaw_lift=v[1],
                 overlap_mm3=round(v[2], 2)) for k, v in worst.items()]


ADJ = (("LF", "LM"), ("LM", "LR"), ("RF", "RM"), ("RM", "RR"))


def pod_pose_manifold(model, G, leg, th, al):
    P = model.P
    Mp = PB.pod_M(P, leg)
    Mc = Mp @ Rz(th)
    Ml = Mc @ PP.lift_rot(P, al) @ T(P.pod.c, 0, P.pod.z_L)
    return G["coxa"].transform(Mc[:3, :4]) + G["leg"].transform(Ml[:3, :4])


def pair_gap(ma, mb, search=15.0):
    """(gap, overlap) between two manifolds; AABB pre-check for far pairs."""
    a0, a1 = bb(ma)
    b0, b1 = bb(mb)
    sep = np.maximum(0.0, np.maximum(a0 - b1, b0 - a1))
    d = float(np.linalg.norm(sep))
    if d > search:
        return search, 0.0
    v = (ma ^ mb).volume()
    return (0.0 if v > 0.01 else ma.min_gap(mb, search)), v


def adjacent_map(model, MC, step=10):
    """Min gap between neighbouring legs on a yaw grid. Returns rows and,
    per pair, the minimum allowed yaw difference (towards each other)."""
    P = model.P
    G = pod_groups_manifolds(model, MC)
    angs = list(range(int(P.pod.yaw_min), int(P.pod.yaw_max) + 1, step))
    rows = []
    cache = {}

    def get(leg, th, al):
        k = (leg, th, al)
        if k not in cache:
            cache[k] = pod_pose_manifold(model, G, leg, th, al)
        return cache[k]

    for a, b in ADJ:
        for al_a, al_b in ((0.0, 0.0), (35.0, 0.0), (0.0, 35.0)):
            for ta in angs:
                for tb in angs:
                    ma, mbm = get(a, ta, al_a), get(b, tb, al_b)
                    g, v = pair_gap(ma, mbm)
                    rows.append(dict(a=a, b=b, yaw_a=ta, yaw_b=tb, lift_a=al_a, lift_b=al_b, gap_mm=round(g, 2),
                                     overlap_mm3=round(v, 1)))
    return rows


def adjacent_rule(rows):
    """Collision-free if (yaw_front - yaw_rear)*s >= limit; summarise the
    smallest angular separation that keeps >= 2 mm clearance."""
    out = {}
    for (a, b) in ADJ:
        sel = [r for r in rows if r["a"] == a and r["b"] == b]
        bad = [r for r in sel if r["gap_mm"] < 2.0]
        out[f"{a}-{b}"] = dict(n=len(sel), n_below_2mm=len(bad),
                               worst=min(sel, key=lambda r: r["gap_mm"]) if sel else None,
                               combos_below_2mm=[(r["yaw_a"], r["yaw_b"], r["lift_a"], r["lift_b"]) for r in bad][:60])
    return out


# ------------------------------------------------------------------ 4


def gait_clearance(model, MC, cache_path):
    if not os.path.exists(cache_path):
        return None
    with open(cache_path, "rb") as fh:
        best, allc = pickle.load(fh)
    P = model.P
    G = pod_groups_manifolds(model, MC)
    res = {}
    for name, ((g, smp, sm), ok) in best.items():
        n = len(smp)
        th = {l: np.full(n, np.nan) for l in g.legs}
        al = {l: np.full(n, np.nan) for l in g.legs}
        for i, s in enumerate(smp):
            for l, r in s["legs"].items():
                th[l][i], al[l][i] = r["th"], r["al"]
        # fill swing samples: linear yaw, lift bump of +35 deg over the stance-end angle
        for l in g.legs:
            t, a = th[l], al[l]
            idx = np.arange(n)
            good = ~np.isnan(t)
            if good.sum() < 2:
                continue
            t2 = np.interp(idx, idx[good], t[good], period=n)
            a2 = np.interp(idx, idx[good], a[good], period=n)
            bump = np.zeros(n)
            sw = np.where(~good)[0]
            if len(sw):
                # contiguous runs (cyclic)
                runs, cur = [], [sw[0]]
                for k in sw[1:]:
                    if k == cur[-1] + 1:
                        cur.append(k)
                    else:
                        runs.append(cur)
                        cur = [k]
                runs.append(cur)
                for rr in runs:
                    m = len(rr)
                    for j, k in enumerate(rr):
                        bump[k] = 35.0 * math.sin(math.pi * (j + 1) / (m + 1))
            th[l], al[l] = t2, a2 + bump
        worst = (99.0, None)
        for i in range(0, n, max(1, n // 48)):
            for a, b in ADJ:
                if a not in g.legs or b not in g.legs:
                    continue
                ma = pod_pose_manifold(model, G, a, th[a][i], al[a][i])
                mbm = pod_pose_manifold(model, G, b, th[b][i], al[b][i])
                gap, v = pair_gap(ma, mbm)
                if gap < worst[0]:
                    worst = (gap, (a, b, round(float(th[a][i]), 1), round(float(th[b][i]), 1), round(s_phase(smp, i), 3)))
        res[name] = dict(min_gap_mm=round(worst[0], 2), at=worst[1])
    return res


def s_phase(smp, i):
    return smp[i]["phase"]


# ------------------------------------------------------------------ 5


def print_mesh(model, name):
    from meshing import shape_to_trimesh
    m = shape_to_trimesh(print_shape(model, name), 0.02, 0.1)
    m.apply_translation(-m.bounds[0])
    return m


def printability(model, names):
    P = model.P
    rows = []
    for n in names:
        m = print_mesh(model, n)
        fn = m.face_normals
        ctr = m.triangles_center
        area = m.area_faces
        above = ctr[:, 2] > 0.25
        steep = (fn[:, 2] < -math.sin(math.radians(50))) & above          # > 50 deg from vertical (45 deg prints)
        flat = (fn[:, 2] < -0.985) & above                                 # bridges / ceilings
        # bridge spans: connected flat-down regions -> shorter side of their XY bbox
        spans = []   # (span, area, centre) per ceiling region
        if flat.any():
            sub = m.submesh([np.where(flat)[0]], append=True)
            for comp in sub.split(only_watertight=False):
                ext = comp.bounds[1][:2] - comp.bounds[0][:2]
                # top of an opening in a ~2 mm wall: nothing to anchor across the wall thickness,
                # the bridge spans the opening width (the long side)
                span = float(max(ext)) if min(ext) <= 2.6 else float(min(ext))
                spans.append((span, float(comp.area), [round(float(c), 1) for c in comp.bounds.mean(0)]))
        spans.sort(key=lambda t: -t[0])
        ext = m.bounds[1] - m.bounds[0]
        rows.append(dict(part=n, qty=QTY[n], material=MATERIAL[n], print_bbox_mm=[round(float(e), 1) for e in ext],
                         fits_bed=bool(np.all(ext <= [P.printer.bed_x, P.printer.bed_y, P.printer.bed_z])),
                         steep_overhang_mm2=round(float(area[steep & ~flat].sum()), 1),
                         bridge_area_mm2=round(float(area[flat].sum()), 1),
                         max_bridge_span_mm=round(spans[0][0], 1) if spans else 0.0,
                         longest_bridges=[(round(a, 1), round(b, 1), c) for a, b, c in spans[:3]],
                         volume_cm3=round(m.volume / 1000, 2)))
    return rows


def write_csv(rows, path):
    import csv
    if not rows:
        open(path, "w").close()
        return
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, tuple, dict)) else v) for k, v in r.items()})


def main(parts=("static", "sweep", "adjacent", "gait", "print")):
    os.makedirs(OUT, exist_ok=True)
    P = params.load()
    model = A.Model(P)
    MC = A.MeshCache(model.S)
    sp = os.path.join(OUT, "checks_summary.json")
    summary = json.load(open(sp)) if os.path.exists(sp) else {}
    if "static" in parts:
        insts = model.instances(A.stand_pose(P), fasteners=False)
        st = static_check(model, MC, insts)
        write_csv(st, os.path.join(OUT, "checks_static_contacts.csv"))
        summary["static"] = dict(n_instances=len(insts),
                                 interferences=[r for r in st if r["status"] == "INTERFERENCE"],
                                 close_undesigned=[r for r in st if r["status"] == "close (<1 mm)"],
                                 designed_contacts=sum(r["status"] == "designed contact" for r in st),
                                 designed_clearances=sorted({(r["a"].split("/")[-1], r["b"].split("/")[-1], r["gap_mm"])
                                                             for r in st if r["status"] == "designed clearance"}))
        print("static:", len(summary["static"]["interferences"]), "interferences,",
              len(summary["static"]["close_undesigned"]), "undesigned <1 mm,", summary["static"]["designed_contacts"],
              "designed contacts")
        for removed in (("LM", "RM"), ("LF",)):
            st2 = static_check(model, MC, model.instances(A.stand_pose(P), removed=removed, fasteners=False))
            summary[f"static_removed_{'_'.join(removed)}"] = [r for r in st2 if r["status"] == "INTERFERENCE"]
            print("static removed", removed, len(summary[f"static_removed_{'_'.join(removed)}"]))
        json.dump(summary, open(sp, "w"), indent=1, default=str)
    if "sweep" in parts:
        sw = sweep_check(model, MC)
        write_csv(sw, os.path.join(OUT, "checks_sweep_vs_body.csv"))
        summary["sweep_vs_body"] = sw
        print("sweep: worst", min(sw, key=lambda r: r["min_gap_mm"]))
        json.dump(summary, open(sp, "w"), indent=1, default=str)
    if "adjacent" in parts:
        adj = adjacent_map(model, MC)
        write_csv(adj, os.path.join(OUT, "checks_adjacent_legs.csv"))
        summary["adjacent"] = adjacent_rule(adj)
        print("adjacent:", {k: v["n_below_2mm"] for k, v in summary["adjacent"].items()})
        json.dump(summary, open(sp, "w"), indent=1, default=str)
    if "gait" in parts:
        gc = gait_clearance(model, MC, os.path.join(OUT, ".gait_cache.pkl"))
        summary["gait_clearance"] = gc
        print("gait clearance:", gc)
        json.dump(summary, open(sp, "w"), indent=1, default=str)
    if "print" in parts:
        pr = printability(model, list(PRINT))
        write_csv(pr, os.path.join(OUT, "checks_printability.csv"))
        summary["printability"] = pr
        for r in pr:
            print(r)
        json.dump(summary, open(sp, "w"), indent=1, default=str)


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or ("static", "sweep", "adjacent", "gait", "print"))
