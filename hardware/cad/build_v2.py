"""SCUTTLE v2 (compact beetle body) build driver.

    ~/venvs/scuttle-cad/bin/python build_v2.py parts            # build + validate every v2 part
    ~/venvs/scuttle-cad/bin/python build_v2.py render [view..]  # renders_v2/*.png (Blender, Cycles)
    ~/venvs/scuttle-cad/bin/python build_v2.py export           # stl_v2/, 3mf_v2/, then step_v2/ (subprocess)
    ~/venvs/scuttle-cad/bin/python build_v2.py step             # step_v2/ only
    ~/venvs/scuttle-cad/bin/python build_v2.py check            # interference, sweeps, adjacent legs
    ~/venvs/scuttle-cad/bin/python build_v2.py gait             # stability analysis, new layout

Old outputs (step/, stl/, 3mf/, renders/) are left untouched.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import assembly as A  # noqa: E402
import assembly_v2 as AV  # noqa: E402
import body_v2 as B  # noqa: E402
from geom import T  # noqa: E402

BLENDER = os.environ.get("BLENDER", shutil.which("blender") or "blender")
OUT_R = os.path.join(ROOT, "renders_v2")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


_MODEL = {}


def model():
    if not _MODEL:
        P = B.load()
        t = time.time()
        m = AV.ModelV2(P)
        log(f"model built in {time.time() - t:.0f} s")
        _MODEL["m"] = m
        _MODEL["MC"] = AV.MeshCacheV2(m.S, P)
    return _MODEL["m"], _MODEL["MC"]


# ------------------------------------------------------------------ parts report
def parts():
    m, MC = model()
    rows = []
    for n in list(m.body_parts) + ["hanger"]:
        t = time.time()
        s = m.S[n]
        mesh = MC.mesh(n)
        bodies = len(mesh.split(only_watertight=False))
        if s is None:
            rows.append((n, "mesh", bodies, mesh.is_watertight, mesh.volume, mesh.bounds, time.time() - t))
        else:
            rows.append((n, s.isValid(), len(s.Solids()), mesh.is_watertight, s.Volume(), mesh.bounds, time.time() - t))
        r = rows[-1]
        log(f"{n:12s} valid={r[1]} solids={r[2]} watertight={r[3]} vol={r[4]:8.0f} mm3  "
            f"bb={np.round(r[5][0], 1).tolist()}..{np.round(r[5][1], 1).tolist()}  ({r[6]:.0f} s)")
    return rows


# ------------------------------------------------------------------ renders
DOME_PARTS = ("shell", "strip", "rear_bar", "vent_L", "vent_R", "rvent_L", "rvent_R")
LIFT, LID_TILT = (-8.0, 0.0, 58.0), -10.0      # lid-off view: dome parts lifted and tipped up at the front


def lid_M():
    from geom import Ry
    return T(*LIFT) @ T(0, 0, 120.0) @ Ry(LID_TILT) @ T(0, 0, -120.0)


def scenes(m, P):
    import dataclasses
    face = AV.face_overlay(P) + AV.lens_overlays(P)
    S = {}
    shell = [it for it in m.instances(AV.stand_pose(P), fasteners=False) if it.group == "body"]
    S["shell"] = (shell, face)
    S["open"] = ([dataclasses.replace(it, M=lid_M() @ it.M) if it.name.split("/")[-1] in DOME_PARTS else it
                  for it in shell], face)
    S["stand"] = (m.instances(AV.stand_pose(P), fasteners=False), face)
    S["walk"] = (m.instances(AV.walk_pose(P), fasteners=False), face)
    body = [it for it in m.instances(AV.stand_pose(P), fasteners=False)
            if it.group == "body" or it.name.endswith("/hanger")]
    S["body"] = (body, face)
    e = 30.0
    S["exploded"] = (m.instances(AV.stand_pose(P), explode=e, fasteners=False),
                     AV.face_overlay(P, 1.3 * e) + AV.lens_overlays(P, 0.9 * e))
    return S


VIEWS = {
    # name: scene, azimuth, elevation, ortho, zoom
    "hero": ("stand", 35, 20, False, 1.12),
    "front": ("stand", 0, 7, False, 1.2),
    "side": ("stand", 90, 3, True, 1.1),
    "top": ("stand", 0, 90, True, 1.05),
    "rear": ("stand", 215, 22, False, 1.12),
    "walking": ("walk", 125, 18, False, 1.12),
    "body_hero": ("body", 32, 24, False, 1.0),
    "body_rear": ("body", 210, 26, False, 1.0),
    "exploded": ("exploded", 145, 26, False, 0.95),
    # body only, for the showcase sheet (same panels as the reference image)
    "shell_hero": ("shell", 30, 16, False, 1.0),
    "shell_open": ("open", 38, 28, False, 1.0),
    "shell_front": ("shell", 0, 3, True, 1.0),
    "shell_side": ("shell", 90, 2, True, 1.0),
    "shell_rear": ("shell", 180, 14, False, 1.0),
}


def scene_bounds(MC, scene):
    insts, extra = scene
    b = np.array([MC.placed(it).bounds for it in insts] + [mm.bounds for (_, mm, _) in extra])
    return b[:, 0].min(axis=0), b[:, 1].max(axis=0)


def view_labels(v, m, MC, S):
    """Anchors (mm, B frame) that the renderer projects to pixels for the showcase sheet:
    component call-outs for the lid-off view, extreme points for the dimension lines."""
    P = m.P
    if v == "shell_open":
        top = (lid_M() @ np.append(B.surface_hit(np.array([-24.0, 0.0, 121.0]), np.array([0.0, 1.0, 0.0])), 1.0))[:3]
        lens = B.cam_M(P, 1) @ np.array([0.0, 0.0, P.cam.holder_h + P.cam.lens_h, 1.0])
        lab = [("Top shell|(lifts off)", top),
               ("Raspberry Pi 5|", (-14.0, -20.0, 112.0)),
               ("18650 cell|in its holder", (-6.0, 28.5, 116.4)),
               ('1.3" SH1106|OLED', B.oled_M(P) @ np.array([0.0, 6.0, 0.0, 1.0])),
               ("2 \u00d7 OV9281|stereo cameras", lens),
               ("3 \u00d7 VL53L1X ToF|(left, right, rear)", (0.0, 48.2, 103.0))]
        return [dict(text=t, pos=[float(c) for c in np.asarray(q)[:3]]) for t, q in lab]
    if v in ("shell_front", "shell_side"):
        lo, hi = scene_bounds(MC, S["shell"])
        xc, yc = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
        L, W, H = hi - lo
        if v == "shell_front":
            pts = {"a0": (xc, lo[1], lo[2]), "a1": (xc, hi[1], lo[2]), "h0": (xc, hi[1], lo[2]), "h1": (xc, hi[1], hi[2])}
            val = {"a": W, "h": H}
        else:
            pts = {"a0": (lo[0], yc, lo[2]), "a1": (hi[0], yc, lo[2]), "h0": (lo[0], yc, lo[2]), "h1": (lo[0], yc, hi[2])}
            val = {"a": L, "h": H}
        return [dict(text=f"{k}|{val[k[0]]:.1f}", pos=[float(c) for c in q]) for k, q in pts.items()]
    return None


def render(which=None, res=(1600, 1100), samples=96):
    m, MC = model()
    P = m.P
    os.makedirs(OUT_R, exist_ok=True)
    S = scenes(m, P)
    which = which or list(VIEWS)
    by_scene = {}
    for v in which:
        by_scene.setdefault(VIEWS[v][0], []).append(v)
    tmp = tempfile.mkdtemp(prefix="scuttle_v2_")
    try:
        for sc, views in by_scene.items():
            insts, extra = S[sc]
            glb = os.path.join(tmp, f"{sc}.glb")
            A.export_glb(MC, insts, glb, extra)
            job = {"glb": glb, "views": []}
            for v in views:
                _, az, el, ortho, zoom = VIEWS[v]
                job["views"].append(dict(out=os.path.join(OUT_R, f"{v}.png"), az=az, el=el, ortho=ortho, zoom=zoom,
                                         engine="CYCLES", res=list(res), samples=samples, ground=el < 89))
                labs = view_labels(v, m, MC, S)
                if labs:
                    job["views"][-1]["labels"] = labs
            jp = os.path.join(tmp, f"{sc}.json")
            json.dump(job, open(jp, "w"))
            t = time.time()
            r = subprocess.run(["nice", "-n", "14", BLENDER, "-b", "--factory-startup", "-P",
                                os.path.join(HERE, "render_blender_v2.py"), "--", jp],
                               capture_output=True, text=True)
            ok = [ln for ln in r.stdout.splitlines() if ln.startswith("WROTE")]
            log(sc, "->", len(ok), "images", f"{time.time() - t:.0f} s", "" if ok else r.stdout[-1500:] + r.stderr[-1500:])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------ showcase sheet
FONT = "/usr/share/fonts/noto/NotoSans-{}.ttf"
RED, INK, GREY = (206, 32, 40), (28, 28, 32), (105, 106, 112)


def _font(size, w="Regular"):
    from PIL import ImageFont
    try:
        return ImageFont.truetype(FONT.format(w), size)
    except OSError:
        return ImageFont.load_default(size)


def _labels(v):
    p = os.path.join(OUT_R, f"{v}_labels.json")
    return json.load(open(p)) if os.path.exists(p) else []


def _bg(v):
    """Median colour of a render's border (its studio background)."""
    from PIL import Image
    a = np.asarray(Image.open(os.path.join(OUT_R, f"{v}.png")).convert("RGB")).astype(int)
    edge = np.concatenate([a[:8].reshape(-1, 3), a[-8:].reshape(-1, 3), a[:, :8].reshape(-1, 3), a[:, -8:].reshape(-1, 3)])
    return np.median(edge, axis=0)


def _place(canvas, v, box, bg, pad=70, thr=24, feather=60):
    """Crop render v to its content, fit it into box (x, y, w, h) and blend it in with
    feathered edges; returns a function mapping render pixels to sheet pixels, and the
    placed rectangle."""
    from PIL import Image
    img = Image.open(os.path.join(OUT_R, f"{v}.png")).convert("RGB")
    a = np.asarray(img).astype(int)
    ys, xs = np.where(np.abs(a - _bg(v)).sum(axis=2) > thr)
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, a.shape[1])
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, a.shape[0])
    crop = img.crop((x0, y0, x1, y1))
    bx, by, bw, bh = box
    s = min(bw / crop.width, bh / crop.height)
    im = crop.resize((max(1, int(crop.width * s)), max(1, int(crop.height * s))), Image.LANCZOS)
    ox, oy = bx + (bw - im.width) // 2, by + (bh - im.height) // 2
    f = max(1, min(feather, im.width // 4, im.height // 4))
    rx = np.clip(np.minimum(np.arange(im.width), np.arange(im.width)[::-1]) / f, 0, 1)
    ry = np.clip(np.minimum(np.arange(im.height), np.arange(im.height)[::-1]) / f, 0, 1)
    mask = Image.fromarray((255 * np.outer(ry, rx) ** 1.5).astype(np.uint8))
    canvas.paste(im, (ox, oy), mask)
    return (lambda px, py: (ox + (px - x0) * s, oy + (py - y0) * s)), (ox, oy, im.width, im.height)


def _dim(draw, p0, p1, text, font, vertical=False):
    """Dimension line between sheet points p0, p1 with end ticks and a centred label."""
    (x0, y0), (x1, y1) = p0, p1
    draw.line([p0, p1], fill=GREY, width=3)
    t = 14
    for (x, y) in (p0, p1):
        draw.line([(x - t, y), (x + t, y)] if vertical else [(x, y - t), (x, y + t)], fill=GREY, width=3)
    for (x, y), sgn in ((p0, 1), (p1, -1)):                   # arrow heads pointing outwards
        if vertical:
            sgn = 1 if y < (y0 + y1) / 2 else -1
            draw.polygon([(x, y), (x - 7, y + sgn * 16), (x + 7, y + sgn * 16)], fill=GREY)
        else:
            sgn = 1 if x < (x0 + x1) / 2 else -1
            draw.polygon([(x, y), (x + sgn * 16, y - 7), (x + sgn * 16, y + 7)], fill=GREY)
    w = draw.textlength(text, font=font)
    if vertical:
        from PIL import Image, ImageDraw
        tile = Image.new("RGBA", (int(w) + 8, 52), (0, 0, 0, 0))
        ImageDraw.Draw(tile).text((4, 2), text, font=font, fill=INK)
        tile = tile.rotate(90, expand=True)
        draw._image.paste(tile, (int(x0 + 18), int((y0 + y1) / 2 - tile.height / 2)), tile)
    else:
        draw.text(((x0 + x1) / 2 - w / 2, y0 + 16), text, font=font, fill=INK)


def showcase():
    """renders_v2/showcase.png: hero, lid-off call-outs, front/side/rear with measured sizes."""
    from PIL import Image, ImageDraw
    bg = tuple(int(c) for c in np.mean([_bg(v) for v in ("shell_hero", "shell_open", "shell_front",
                                                           "shell_side", "shell_rear")], axis=0))
    W, H = 2400, 1640
    sheet = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(sheet)
    d.text((70, 44), "Scuttle v2", font=_font(96, "Bold"), fill=INK)
    d.text((74, 168), "Compact  \u2022  Smart  \u2022  Expressive", font=_font(36), fill=(60, 60, 66))
    d.rectangle((76, 228, 186, 234), fill=RED)

    _place(sheet, "shell_hero", (40, 250, 1300, 860), bg)

    f, (ox, oy, ow, oh) = _place(sheet, "shell_open", (1360, 30, 700, 920), bg)
    labs = []
    for lab in _labels("shell_open"):
        x, y = f(lab["px"], lab["py"])
        labs.append((y, x, lab["text"].split("|")))
    labs.sort()
    fb, fr = _font(30, "Medium"), _font(26)
    ty, gap, tx = [], 112, ox + ow + 30
    for (y, x, t) in labs:
        ty.append(max(y - 18, (ty[-1] + gap) if ty else 60))
    over = ty[-1] + 80 - (oy + oh + 40) if ty else 0
    if over > 0:
        ty = [max(60, y - over) for y in ty]
    for (y, x, t), yy in zip(labs, ty):
        d.line([(x, y), (tx - 40, yy + 18), (tx - 10, yy + 18)], fill=RED, width=3)
        d.ellipse((x - 8, y - 8, x + 8, y + 8), outline=RED, width=3)
        d.ellipse((x - 3, y - 3, x + 3, y + 3), fill=RED)
        d.text((tx, yy), t[0], font=fb, fill=INK)
        if t[1]:
            d.text((tx, yy + 38), t[1], font=fr, fill=GREY)

    fd, fc = _font(34, "Medium"), _font(28)
    y_row, h_row = 1130, 380
    boxes = {"shell_front": (70, y_row, 640, h_row), "shell_side": (850, y_row, 700, h_row),
             "shell_rear": (1690, y_row, 640, h_row)}
    for v, box in boxes.items():
        f, (ox, oy, ow, oh) = _place(sheet, v, box, bg)
        pts = {lab["text"].split("|")[0]: (f(lab["px"], lab["py"]), float(lab["text"].split("|")[1]))
               for lab in _labels(v)}
        if "a0" in pts:
            (pa, va), (pb, _) = pts["a0"], pts["a1"]
            yl = oy + oh + 22
            _dim(d, (min(pa[0], pb[0]), yl), (max(pa[0], pb[0]), yl), f"{va:.0f} mm", fd)
            (p0, vh), (p1, _) = pts["h0"], pts["h1"]
            xl = max(pa[0], pb[0]) + 36 if v == "shell_front" else max(pa[0], pb[0]) + 36
            _dim(d, (xl, max(p0[1], p1[1])), (xl, min(p0[1], p1[1])), f"{vh:.0f} mm", fd, vertical=True)
        cap = {"shell_front": "front", "shell_side": "side", "shell_rear": "rear"}[v]
        d.text((box[0], box[1] - 8), cap, font=fc, fill=GREY)
    out = os.path.join(OUT_R, "showcase.png")
    sheet.save(out)
    log("wrote", out)
    return out


# ------------------------------------------------------------------ printing / exports
def rot_to_z(d):
    """4x4 rotation taking unit direction d to +z."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    z = np.array([0.0, 0.0, 1.0])
    v, c = np.cross(d, z), float(d @ z)
    s = np.linalg.norm(v)
    R = np.eye(4)
    if s < 1e-9:
        if c < 0:
            R[:3, :3] = np.diag([1.0, -1.0, -1.0])
        return R
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    R[:3, :3] = np.eye(3) + vx + vx @ vx * ((1 - c) / s ** 2)
    return R


def print_table():
    vents = {sd: d for (c, d, u, v, sd) in B.shoulder_vents()}
    rvents = {sd: d for (c, d, u, v, sd) in B.rear_vents()}
    I = np.eye(4)
    return {
        "shell": dict(qty=1, mat="PETG white", rot=I, why="open side down, standing on the locating lip; "
                      "tree supports inside the dome (build plate only)"),
        "tray": dict(qty=1, mat="PETG grey", rot=I, why="floor on the bed, no supports"),
        "face": dict(qty=1, mat="PETG black", rot=I, why="feet on the bed; supports under the stadium's lower arcs"),
        "hanger": dict(qty=6, mat="PETG", rot=rot_to_z((0, 1, 0)),
                       why="on its side like the old hip_bracket (arms grow in the layer plane)"),
        "strip": dict(qty=1, mat="PETG red", rot=rot_to_z((0, -1, 0)), why="on its edge, curve in the bed plane"),
        "rear_bar": dict(qty=1, mat="PETG red", rot=I, why="standing on its flat lower edge (a 1.8 mm curved wall), "
                         "no supports"),
        "vent_L": dict(qty=1, mat="PETG red", rot=rot_to_z(vents[1]), why="outer face up; supports under the flange"),
        "vent_R": dict(qty=1, mat="PETG red", rot=rot_to_z(vents[-1]), why="outer face up; supports under the flange"),
        "rvent_L": dict(qty=1, mat="PETG red", rot=rot_to_z(rvents[1]), why="outer face up; supports under the flange"),
        "rvent_R": dict(qty=1, mat="PETG red", rot=rot_to_z(rvents[-1]), why="outer face up; supports under the flange"),
        "tof_frame_L": dict(qty=1, mat="PETG red", rot=rot_to_z((0, 1, 0)), why="flat ring, outer face up"),
        "tof_frame_R": dict(qty=1, mat="PETG red", rot=rot_to_z((0, -1, 0)), why="flat ring, outer face up"),
        "tof_frame_B": dict(qty=1, mat="PETG black", rot=rot_to_z((-1, 0, 0)), why="flat ring, outer face up"),
    }


PLATES = {                                   # one filament colour per plate
    "E_shell_white": ["shell"],
    "F_tray_grey": ["tray"],
    "G_face_black": ["face", "tof_frame_B"],
    "H_hangers": ["hanger"] * 6,
    "I_accents_red": ["strip", "rear_bar", "vent_L", "vent_R", "rvent_L", "rvent_R", "tof_frame_L", "tof_frame_R"],
}
PLATE_MATERIAL = {"E_shell_white": "PETG white", "F_tray_grey": "PETG light grey", "G_face_black": "PETG black",
                  "H_hangers": "PETG dark grey (as the legs)", "I_accents_red": "PETG red"}


def clean_for_print(mesh, name=""):
    """Weld on the 0.1 um grid the 3MF writer uses (coarser than STL's float32) and drop the
    zero-area slivers this creates. The mesh-stage vents have a few sub-micron sliver
    triangles that otherwise turn into doubly used edges when a slicer merges vertices."""
    import trimesh
    tri = np.round(np.asarray(mesh.vertices)[np.asarray(mesh.faces)], 4).reshape(-1, 3)
    V, inv = np.unique(tri, axis=0, return_inverse=True)
    F = inv.ravel().reshape(-1, 3)
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    bad = int((np.unique(e, axis=0, return_counts=True)[1] != 2).sum())
    if bad:
        log(f"WARNING {name}: {bad} edges not shared by exactly two triangles after welding")
    out = trimesh.Trimesh(V, F, process=False)
    out.remove_unreferenced_vertices()
    return out


def print_meshes(m, MC):
    from geom import place
    from meshing import shape_to_trimesh
    out = {}
    for n, row in print_table().items():
        if m.S[n] is None:                       # mesh-stage part (already at print resolution)
            mesh = MC.mesh(n).copy()
            mesh.apply_transform(row["rot"])
        else:
            mesh = shape_to_trimesh(place(m.S[n], row["rot"]), 0.015, 0.08, absolute=True)
        mesh.apply_translation(-mesh.bounds[0])
        out[n] = clean_for_print(mesh, n)
    return out


def export():
    import export_all as EA
    m, MC = model()
    P = m.P
    d_stl, d_3mf, d_step = (os.path.join(ROOT, k) for k in ("stl_v2", "3mf_v2", "step_v2"))
    for d in (d_stl, d_3mf, d_step):
        os.makedirs(d, exist_ok=True)
    meshes = print_meshes(m, MC)
    tbl = print_table()
    for n, mesh in meshes.items():
        mesh.export(os.path.join(d_stl, f"{n}.stl"))
    log("stl:", len(meshes), "files")
    W, H = P.printer.bed_x, P.printer.bed_y
    layout = {}
    for pid, names in PLATES.items():
        sizes = [tuple(meshes[n].bounds[1][:2] - meshes[n].bounds[0][:2]) for n in names]
        pos = EA.pack(sizes, W, H)
        objs, rows = [], []
        for k, (n, (x, y, rot), sz) in enumerate(zip(names, pos, sizes)):
            M = T(x + sz[1], y, 0) @ Rz90() if rot else T(x, y, 0)
            objs.append((f"{n}_{k + 1}", meshes[n], M))
            ext = (sz[1], sz[0]) if rot else sz
            rows.append(dict(part=n, x=round(x, 1), y=round(y, 1), w=round(ext[0], 1), h=round(ext[1], 1), rot90=rot,
                             height=round(float(meshes[n].bounds[1][2]), 1)))
        fn = f"plate_{pid}.3mf"
        EA.write_3mf(os.path.join(d_3mf, fn), objs, f"SCUTTLE v2 plate {pid} ({PLATE_MATERIAL[pid]})")
        layout[pid] = dict(file=fn, material=PLATE_MATERIAL[pid], parts=rows,
                           max_height=max(r["height"] for r in rows))
        log("3mf:", fn, len(rows), "parts")
    json.dump(dict(layout=layout, print={n: dict(qty=r["qty"], mat=r["mat"], why=r["why"]) for n, r in tbl.items()}),
              open(os.path.join(d_3mf, "plates_v2.json"), "w"), indent=1)
    # STEP in a fresh process: there the B-rep parts are never meshed, and a failing dome boolean
    # cannot leave edges it shares with the tray corrupted (that once segfaulted the export).
    flags = [a for a in sys.argv[2:] if a.startswith("--")]
    r = subprocess.run([sys.executable, "-X", "faulthandler", "-u", os.path.abspath(__file__), "step", *flags], cwd=HERE)
    log(f"step: subprocess exit {r.returncode}")
    return layout, meshes


def export_step():
    """step_v2/: the B-rep parts and the assembly from a fresh model. The dome goes last: its
    OCCT booleans may fail, and then it exists as STL/3MF only (as do the red dome accents)."""
    import cadquery as cq
    m, MC = model()
    P = m.P
    d_step = os.path.join(ROOT, "step_v2")
    os.makedirs(d_step, exist_ok=True)
    stale = os.path.join(d_step, "shell.step")
    if os.path.exists(stale):
        os.remove(stale)
    for n in list(m.body_parts) + ["hanger"]:
        if m.S[n] is not None:
            m.S[n] = step_safe(m.S[n])
            cq.exporters.export(m.S[n], os.path.join(d_step, f"{n}.step"))
    path = os.path.join(d_step, "scuttle_v2_assembly.step")

    def assembly():
        insts = [it for it in m.instances(AV.stand_pose(P), fasteners=False) if m.S.get(it.key) is not None]
        A.export_step(m, insts, path)
    assembly()
    log("step: parts + assembly (dome not included yet)")
    if "--no-shell-step" in sys.argv:
        return
    t = time.time()
    try:
        s = B.shell_brep(P)
        ok = s.isValid()
    except Exception as e:                       # OCCT hollow/booleans on the lofted dome: best effort
        log(f"step: dome B-rep failed ({e}); the dome is in the STL/3MF only")
        return
    log(f"step: dome B-rep valid={ok} ({time.time() - t:.0f} s)")
    if ok:
        m.S["shell"] = step_safe(s)
        cq.exporters.export(m.S["shell"], stale)
        assembly()
        log("step: shell + assembly with the dome")


def step_safe(shape):
    """The tray and the dome's parting ring are built from offset outlines, whose edges are
    Geom_OffsetCurve. STEP readers (OCCT, FreeCAD) drop the faces bounded by them, and the
    re-imported part falls apart into open shells. Shapes with such edges are converted to
    NURBS before writing (other parts keep their exact planes and cylinders)."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_NurbsConvert
    from OCP.Geom import Geom_OffsetCurve
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    import cadquery as cq
    ex = TopExp_Explorer(shape.wrapped, TopAbs_EDGE)
    while ex.More():
        if isinstance(BRep_Tool.Curve_s(TopoDS.Edge_s(ex.Current()), 0.0, 1.0), Geom_OffsetCurve):
            conv = cq.Shape.cast(BRepBuilderAPI_NurbsConvert(shape.wrapped, True).Shape())
            if conv.isValid():
                return conv
            log("WARNING: NURBS conversion for STEP gave an invalid shape; writing the original")
            return shape
        ex.Next()
    return shape


def Rz90():
    from geom import Rz
    return Rz(90)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "parts"
    if cmd == "parts":
        parts()
    elif cmd == "render":
        render(sys.argv[2:] or None)
    elif cmd == "export":
        export()
    elif cmd == "step":
        export_step()
    elif cmd == "showcase":
        showcase()
    elif cmd == "check":
        import checks_v2
        checks_v2.main(model)
    elif cmd == "gait":
        import checks_v2
        checks_v2.gait(model)
    else:
        raise SystemExit(__doc__)
