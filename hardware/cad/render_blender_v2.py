"""Blender (5.x) headless renderer for SCUTTLE v2 previews (copy of render_blender.py;
keeps the glTF roughness of v2_* materials and adds a clear coat to the shell colours).

usage: blender -b --factory-startup -P render_blender.py -- job.json

job.json = {"glb": "...", "views": [{"out": "a.png", "az": 35, "el": 25,
            "ortho": false, "engine": "CYCLES"|"WORKBENCH", "res": [1600,1100],
            "samples": 64, "zoom": 1.0, "target": [x,y,z]|null,
            "ground": true, "labels": [{"text": "...", "pos": [x,y,z] mm}]}]}
Scene units are millimetres (glTF metres * 1000 kept as-is: we scale 0.001).
"""
import json
import math
import sys

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
job = json.load(open(argv[0]))

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=job["glb"])
scene = bpy.context.scene
meshes = [o for o in scene.objects if o.type == "MESH"]

def srgb_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


# sync viewport colours with node base colours (for Workbench); emissive OLED face.
# The palette is written in sRGB but glTF base colours are linear: convert, or reds turn salmon.
for mat in bpy.data.materials:
    if mat.use_nodes:
        for n in mat.node_tree.nodes:
            if n.type == "BSDF_PRINCIPLED":
                c0 = n.inputs["Base Color"].default_value
                n.inputs["Base Color"].default_value = (srgb_to_linear(c0[0]), srgb_to_linear(c0[1]),
                                                        srgb_to_linear(c0[2]), c0[3])
                col = n.inputs["Base Color"].default_value
                mat.diffuse_color = (col[0], col[1], col[2], 1.0)
                if not mat.name.startswith(("steel", "alu", "brass", "glass", "v2_")):
                    n.inputs["Roughness"].default_value = 0.55
                if mat.name.startswith(("v2_white", "v2_black", "v2_red")):
                    try:
                        n.inputs["Coat Weight"].default_value = 0.35
                        n.inputs["Coat Roughness"].default_value = 0.08
                    except Exception:
                        pass
                try:
                    n.inputs["Specular IOR Level"].default_value = 0.35
                except Exception:
                    pass
                if mat.name.startswith("glow"):
                    n.inputs["Emission Color"].default_value = (col[0], col[1], col[2], 1.0)
                    n.inputs["Emission Strength"].default_value = 6.0

# bounding box
lo = Vector((1e9, 1e9, 1e9))
hi = Vector((-1e9, -1e9, -1e9))
for o in meshes:
    for c in o.bound_box:
        w = o.matrix_world @ Vector(c)
        lo = Vector((min(lo[i], w[i]) for i in range(3)))
        hi = Vector((max(hi[i], w[i]) for i in range(3)))
centre = (lo + hi) / 2
radius = (hi - lo).length / 2

world = bpy.data.worlds.new("w")
scene.world = world
world.color = (0.92, 0.93, 0.95)          # Workbench background
world.use_nodes = True
bg = world.node_tree.nodes["Background"]
bg.inputs[0].default_value = (0.92, 0.93, 0.95, 1)
bg.inputs[1].default_value = 0.6

cam_data = bpy.data.cameras.new("cam")
cam = bpy.data.objects.new("cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam

# lights
def add_sun(name, rot, energy):
    l = bpy.data.lights.new(name, "SUN")
    l.energy = energy
    l.angle = math.radians(8)
    o = bpy.data.objects.new(name, l)
    o.rotation_euler = [math.radians(a) for a in rot]
    scene.collection.objects.link(o)

add_sun("key", (40, 10, 35), 3.2)
add_sun("fill", (60, -20, -120), 1.0)
add_sun("rim", (-30, 0, 180), 0.8)

ground = None
if any(v.get("ground", True) for v in job["views"]):
    bpy.ops.mesh.primitive_plane_add(size=radius * 12, location=(centre.x, centre.y, lo.z - 0.0005))
    ground = bpy.context.active_object
    gm = bpy.data.materials.new("ground")
    gm.use_nodes = True
    gm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.97, 0.97, 0.98, 1)
    gm.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.9
    gm.diffuse_color = (0.97, 0.97, 0.98, 1)
    ground.data.materials.append(gm)
    try:
        ground.is_shadow_catcher = True
    except Exception:
        pass

for v in job["views"]:
    if ground is not None:
        ground.hide_render = not v.get("ground", True)
    tgt = Vector(v["target"]) / 1000.0 if v.get("target") else centre
    az, el = math.radians(v.get("az", 35)), math.radians(v.get("el", 25))
    d = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
    zoom = v.get("zoom", 1.0)
    rx, ry = v.get("res", [1600, 1100])
    scene.render.resolution_x, scene.render.resolution_y = rx, ry
    scene.render.resolution_percentage = 100
    if v.get("ortho", False):
        cam_data.type = "ORTHO"
        cam_data.ortho_scale = 2.25 * radius / zoom
        cam.location = tgt + d * radius * 6
    else:
        cam_data.type = "PERSP"
        cam_data.lens = v.get("lens", 50)
        fov = 2 * math.atan(18 / cam_data.lens)
        dist = radius / math.sin(fov / 2) / zoom * 1.05
        cam.location = tgt + d * dist
    cam_data.clip_start = 0.001
    cam_data.clip_end = 100
    look = (tgt - cam.location).normalized()
    cam.rotation_euler = look.to_track_quat("-Z", "Y").to_euler()
    # centre the model in the frame with a lens shift (keeps perspective and zoom): with elevated
    # perspective views the near legs project low, so aiming at the bbox centre leaves the robot low
    cam_data.shift_x = cam_data.shift_y = 0.0
    if not v.get("target") and v.get("autocenter", True):
        from bpy_extras.object_utils import world_to_camera_view
        bpy.context.view_layer.update()
        xs, ys = [], []
        for o in meshes:
            for c in o.bound_box:
                q = world_to_camera_view(scene, cam, o.matrix_world @ Vector(c))
                if q.z > 0:
                    xs.append(q.x)
                    ys.append(q.y)
        if xs:
            cam_data.shift_x = 0.5 * (min(xs) + max(xs)) - 0.5
            cam_data.shift_y = (0.5 * (min(ys) + max(ys)) - 0.5) * ry / rx

    eng = v.get("engine", "CYCLES")
    if eng == "WORKBENCH":
        scene.render.engine = "BLENDER_WORKBENCH"
        sh = scene.display.shading
        sh.light = "STUDIO"
        sh.color_type = "MATERIAL"
        sh.show_shadows = True
        sh.show_cavity = True
        sh.cavity_type = "BOTH"
        sh.show_object_outline = True
        scene.display.render_aa = "16"
    else:
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = v.get("samples", 64)
        scene.cycles.use_denoising = True
        scene.render.film_transparent = False
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
    scene.render.filepath = v["out"]
    bpy.ops.render.render(write_still=True)
    print("WROTE", v["out"])
    if v.get("labels"):
        from bpy_extras.object_utils import world_to_camera_view
        bpy.context.view_layer.update()
        pts = []
        for lab in v["labels"]:
            p = Vector(lab["pos"]) / 1000.0
            q = world_to_camera_view(scene, cam, p)
            pts.append(dict(text=lab["text"], px=q.x * rx, py=(1 - q.y) * ry, side=lab.get("side")))
        with open(v["out"].rsplit(".", 1)[0] + "_labels.json", "w") as fh:
            json.dump(pts, fh)
