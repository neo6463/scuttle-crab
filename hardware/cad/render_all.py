"""Rendered previews (Blender Cycles, headless) -> renders/*.png

    python render_all.py [view ...]      (BLENDER env var = blender binary)

Builds one GLB per scene from the assembly, writes a job file, runs
render_blender.py, then draws callout labels (exploded / pod views).
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import analysis_gait as AG
import assembly as A
import params
import parts_body as PB
from geom import T, Rz

ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "renders")
BLENDER = os.environ.get("BLENDER", shutil.which("blender") or "blender")
RES = [1600, 1100]
SAMPLES = 64


# ---------------------------------------------------------------- extras


def lens_overlays(P):
    """Render-only black lens barrels + glass fronts on both cameras."""
    import trimesh
    c = P.cam
    out = []
    for k, M in PB.cam_poses(P).items():
        barrel = trimesh.creation.cylinder(c.lens_d / 2 + 0.05, c.lens_h, sections=48)
        barrel.apply_translation((0, 0, c.holder_h + c.lens_h / 2))
        glass = trimesh.creation.cylinder(c.lens_d / 2 - 2.0, 0.3, sections=48)
        glass.apply_translation((0, 0, c.holder_h + c.lens_h + 0.1))
        for nm, m, col in ((f"{k}_barrel", barrel, "pcb_black"), (f"{k}_glass", glass, "glass")):
            m.apply_transform(M)
            out.append((nm, m, col))
    return out


def support_overlay(feet_xy, com_xy, z=0.25):
    """Render-only support polygon (thin slab) + COM marker for top views."""
    import trimesh
    from shapely.geometry import MultiPoint
    hull = MultiPoint([tuple(p) for p in feet_xy]).convex_hull
    poly = trimesh.creation.extrude_polygon(hull, 0.3)
    poly.apply_translation((0, 0, z))
    ring = trimesh.creation.extrude_polygon(hull.exterior.buffer(1.2), 0.4)
    ring.apply_translation((0, 0, z))
    com = trimesh.creation.cylinder(5.0, 0.6, sections=32)
    com.apply_translation((com_xy[0], com_xy[1], z + 0.5))
    return [("support_polygon", poly, "ghost"), ("support_outline", ring, "petg_blue"), ("com_marker", com, "red")]


def feet_B(model, pose, legs):
    """Foot contact points in B for a pose (sole centre of the TPU cap)."""
    P = model.P
    R = AG.Robot(P, np.zeros(3), 1.0)
    out = {}
    for leg in legs:
        th, al = pose[leg]
        out[leg] = R.fk(leg, th, al)
    return out


def gait_result(name_prefix):
    mp = os.path.join(ROOT, "analysis", "gait_results.json")
    if not os.path.exists(mp):
        return None
    best = json.load(open(mp))["best"]
    for k, v in best.items():
        if k.startswith(name_prefix):
            return v
    return None


def walk_snapshot(model, stroke=None, spread=None):
    """Mid-stride tripod pose computed with the same kinematics as the
    gait analysis: stance legs (RF, LM, RR) a quarter stroke behind
    neutral, swing legs (LF, RM, LR) a quarter stroke ahead, lifted."""
    P = model.P
    R = AG.Robot(P, np.zeros(3), 1.0)
    res = gait_result("6 legs - tripod") or {}
    stroke = stroke or float(res.get("stroke", 40.0))
    th0 = {k: float(v) for k, v in (res.get("neutral_yaw_offsets_deg") or {}).items()}
    if spread is not None:
        th0 = {"LF": spread, "RF": -spread, "LR": -spread, "RR": spread}
    pose = {}
    for leg in P.LEGS:
        nb = R.neutral(leg, th0.get(leg, 0.0))
        swing = leg in ("LF", "RM", "LR")
        f = nb + np.array([(1 if swing else -1) * stroke / 4, 0.0, 0.0])
        th, al, res, u, v = R.ik(leg, f)
        pose[leg] = (float(th), float(al) + (35.0 if swing else 0.0))
    return pose


# ---------------------------------------------------------------- labels


def draw_labels(png, labels, font_px=None):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.open(png).convert("RGB")
    W, H = im.size
    font_px = font_px or max(12, int(W / 62))
    dr = ImageDraw.Draw(im)
    font = None
    for f in ("/usr/share/fonts/TTF/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/dejavu/DejaVuSans.ttf"):
        if os.path.exists(f):
            font = ImageFont.truetype(f, font_px)
            break
    font = font or ImageFont.load_default()
    for side in ("left", "right"):
        grp = [l for l in labels if (l.get("side") or ("left" if l["px"] < W / 2 else "right")) == side]
        grp.sort(key=lambda l: l["py"])
        n = len(grp)
        if not n:
            continue
        top, bot = 0.05 * H, 0.95 * H
        ys = [top + (bot - top) * (i + 0.5) / n for i in range(n)]
        # keep labels near their anchors when there is room
        ys = [min(max(l["py"], y - 0.12 * H), y + 0.12 * H) for l, y in zip(grp, ys)]
        gap = font_px * 1.6
        ys[0] = max(ys[0], top)
        for i in range(1, n):
            ys[i] = max(ys[i], ys[i - 1] + gap)
        ys[-1] = min(ys[-1], bot)
        for i in range(n - 2, -1, -1):
            ys[i] = min(ys[i], ys[i + 1] - gap)
        for l, y in zip(grp, ys):
            tw = dr.textlength(l["text"], font=font)
            x_text = 0.03 * W if side == "left" else W - 0.03 * W - tw
            x_end = x_text + tw + 8 if side == "left" else x_text - 8
            dr.line([(x_end, y), (l["px"], l["py"])], fill=(25, 25, 25), width=2)
            dr.ellipse([l["px"] - 5, l["py"] - 5, l["px"] + 5, l["py"] + 5], fill=(25, 25, 25))
            dr.rectangle([x_text - 6, y - font_px * 0.7, x_text + tw + 6, y + font_px * 0.7], fill=(255, 255, 255),
                         outline=(150, 150, 150))
            dr.text((x_text, y), l["text"], fill=(25, 25, 25), font=font, anchor="lm")
    im.save(png)


def centre_of(MC, insts, name, face=None):
    """Label anchor: bbox centre of a placed part, or (face='xmin') the centre
    of its vertices within 2 mm of the min-x face (e.g. the bracket web)."""
    for it in insts:
        if it.name == name:
            m = MC.placed(it)
            if face == "xmin":
                v = m.vertices[m.vertices[:, 0] < m.bounds[0][0] + 2.0]
                return [float(c) for c in (v.min(0) + v.max(0)) / 2]
            return [float(c) for c in (m.bounds[0] + m.bounds[1]) / 2]
    raise KeyError(name)


# ---------------------------------------------------------------- scenes


def scenes(model, MC):
    P = model.P
    face = A.oled_face_meshes(P)
    lenses = lens_overlays(P)
    S = {}
    stand = model.instances(A.stand_pose(P))
    S["stand"] = (stand, face + lenses)
    walk = walk_snapshot(model)
    S["walk"] = (model.instances(walk), face + lenses)
    r4 = gait_result("4 legs - crawl")
    four = ({l: (float(v), 0.0) for l, v in r4["neutral_yaw_offsets_deg"].items()} if r4 else A.four_leg_pose(P))
    i4 = model.instances(four, removed=("LM", "RM"))
    fb = feet_B(model, four, ("LF", "RF", "LR", "RR"))
    mp = os.path.join(ROOT, "analysis", "gait_results.json")
    com4 = json.load(open(mp))["com_B_mm"]["4"] if os.path.exists(mp) else [0, 0, 0]
    S["four"] = (i4, face + lenses)
    S["four_top"] = (i4, face + lenses + support_overlay([f[:2] for f in fb.values()], com4[:2]))
    fs = feet_B(model, A.stand_pose(P), P.LEGS)
    com6 = json.load(open(mp))["com_B_mm"]["6"] if os.path.exists(mp) else [0, 0, 0]
    S["stand_top"] = (stand, face + lenses + support_overlay([f[:2] for f in fs.values()], com6[:2]))
    S["exploded"] = (model.instances(A.stand_pose(P), explode=34.0, fasteners=False), [])
    # single pod, pod frame, slight explode
    Mi = np.linalg.inv(PB.pod_M(P, "LM"))
    pod = []
    for it in model.instances({"LM": (0.0, 0.0)}, explode=14.0):
        if it.group == "LM":
            pod.append(A.Inst(it.name, it.key, Mi @ it.M, it.colour, it.cat, it.group))
    S["pod"] = (pod, [])
    return S


def label_sets(model, MC, S):
    L = {}
    ex = S["exploded"][0]
    L["exploded"] = [
        ("lid", "body/lid"), ("eye bar + 2x OV9281", "body/eye_bar"), ("Raspberry Pi 5 + cooler", "body/pi5"),
        ("electronics deck", "body/deck"), ("PCA9685", "body/pca9685"), ("chassis", "body/chassis"),
        ("2S LiPo (slides for COM trim)", "body/battery"), ("battery door", "body/battery_door"),
        ("hip C-bracket (static)", "LR/hip_bracket"), ("coxa + 2x MG90S", "LR/coxa"),
        ("femur plates (2)", "LR/femur_horn"), ("tibia", "LR/tibia"), ("TPU foot", "LR/foot_cap"),
    ]
    L["exploded"] = [dict(text=t, pos=centre_of(MC, ex, n)) for t, n in L["exploded"]]
    pod = S["pod"][0]
    names = [("C-bracket web: 4x M3 ear bolts to body", "LM/hip_bracket", "xmin"),
             ("yaw horn (screwed to bracket)", "LM/yaw_horn", None),
             ("yaw servo (turns the coxa)", "LM/yaw_servo", None), ("lift servo", "LM/lift_servo", None),
             ("coxa", "LM/coxa", None), ("blind-mate 2x3 connector", "LM/pod_connector", None),
             ("femur plate, horn side", "LM/femur_horn", None), ("femur plate, 623ZZ side", "LM/femur_pivot", None),
             ("tibia", "LM/tibia", None), ("TPU foot cap", "LM/foot_cap", None)]
    L["pod"] = [dict(text=t, pos=centre_of(MC, pod, n, f)) for t, n, f in names]
    return L


VIEWS = {
    # name: scene, az, el, ortho, zoom, extra
    "hero": ("walk", 32, 22, False, 1.15, {}),
    "front": ("stand", 0, 6, False, 1.25, {}),
    "side": ("stand", 90, 4, True, 1.15, {}),
    "top": ("stand_top", 0, 90, True, 1.1, {}),
    "rear": ("stand", 205, 25, False, 1.15, {}),
    "walking": ("walk", 125, 18, False, 1.15, {}),
    "four_leg": ("four", 55, 26, False, 1.15, {}),
    "four_leg_top": ("four_top", 0, 90, True, 1.1, {}),
    "exploded": ("exploded", 150, 30, False, 0.92, {"labels": True}),
    "pod_module": ("pod", 35, 16, False, 0.82, {"labels": True}),
    "face": ("stand", 0, 4, False, 3.2, {"target": [70, 0, 92]}),
}


def main(which=None):
    os.makedirs(OUT, exist_ok=True)
    P = params.load()
    model = A.Model(P)
    MC = A.MeshCache(model.S)
    S = scenes(model, MC)
    LAB = label_sets(model, MC, S)
    which = which or list(VIEWS)
    tmp = tempfile.mkdtemp(prefix="scuttle_render_")
    try:
        by_scene = {}
        for v in which:
            by_scene.setdefault(VIEWS[v][0], []).append(v)
        for sc, views in by_scene.items():
            insts, extra = S[sc]
            glb = os.path.join(tmp, f"{sc}.glb")
            A.export_glb(MC, insts, glb, extra)
            job = {"glb": glb, "views": []}
            for v in views:
                _, az, el, ortho, zoom, ex = VIEWS[v]
                jv = dict(out=os.path.join(OUT, f"{v}.png"), az=az, el=el, ortho=ortho, zoom=zoom,
                          engine="CYCLES", res=RES, samples=SAMPLES, ground=el < 89)
                if "target" in ex:
                    jv["target"] = ex["target"]
                if ex.get("labels"):
                    jv["labels"] = LAB[v if v in LAB else sc]
                job["views"].append(jv)
            jp = os.path.join(tmp, f"{sc}.json")
            json.dump(job, open(jp, "w"))
            r = subprocess.run([BLENDER, "-b", "--factory-startup", "-P", os.path.join(HERE, "render_blender.py"),
                                "--", jp], capture_output=True, text=True)
            ok = [l for l in r.stdout.splitlines() if l.startswith("WROTE")]
            print(sc, "->", len(ok), "images", "" if ok else r.stdout[-2000:] + r.stderr[-2000:])
            for v in views:
                lj = os.path.join(OUT, f"{v}_labels.json")
                if os.path.exists(lj):
                    draw_labels(os.path.join(OUT, f"{v}.png"), json.load(open(lj)))
                    os.remove(lj)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main(sys.argv[1:] or None)
