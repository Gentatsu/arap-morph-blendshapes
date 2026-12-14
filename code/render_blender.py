"""Render rows of OBJ frames side by side, one PNG per row. blender -b --factory-startup --python render_blender.py -- spec.json"""

import json
import math
import sys

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector


def load_obj(path):
    V, F = [], []
    for line in open(path):
        if line.startswith("v "):
            V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            F.append([int(w.split("/")[0]) - 1 for w in line.split()[1:4]])
    return np.array(V), F


spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
az, el = math.radians(spec.get("azim", -60)), math.radians(spec.get("elev", 20))
view = np.array(
    [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)]
)  # camera -> scene is -view
right = np.cross([0, 0, 1], view)
right /= np.linalg.norm(right)
up = np.cross(view, right)

rows = []
for row in spec["rows"]:
    meshes = []
    for f in row["files"]:
        V, F = load_obj(f)
        if spec.get("yup"):
            V = V[:, [0, 2, 1]] * [1, -1, 1]
        V = V @ np.array(spec.get("rotate", np.eye(3))).T
        meshes.append((V, F))
    rows.append(meshes)
allV = np.vstack([V for r in rows for V, _ in r])
width = max(np.ptp(V @ right) for r in rows for V, _ in r) * spec.get("gap", 1.15)
zmin = allV[:, 2].min()

sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.samples = spec.get("samples", 64)
sc.cycles.use_denoising = True
sc.cycles.device = "CPU"
sc.render.film_transparent = True
sc.render.resolution_x, sc.render.resolution_y = spec.get("res", [2000, 600])
sc.view_settings.view_transform = "Standard"
sc.world = bpy.data.worlds.new("w")
sc.world.color = (1, 1, 1)
sc.world.use_nodes = True
sc.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.4

for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)

ncol = max(len(r) for r in rows)
centre_shift = -(ncol - 1) / 2 * width
placed = []
for r in rows:
    for c, (V, F) in enumerate(r):
        placed.append(V + (centre_shift + c * width) * right)
P = np.vstack(placed)
mid = (P.max(0) + P.min(0)) / 2
ext_r = np.ptp(P @ right)
ext_u = np.ptp(P @ up)

cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
cam.data.type = "ORTHO"
aspect = sc.render.resolution_x / sc.render.resolution_y
cam.data.ortho_scale = max(ext_r, ext_u * aspect) * 1.08
cam.location = Vector(mid + view * (np.ptp(allV, 0).max() * 4))
cam.rotation_euler = Vector(-view).to_track_quat("-Z", "Y").to_euler()
cam.data.clip_end = 1e4
sc.collection.objects.link(cam)
sc.camera = cam


def light(name, kind, energy, direction, size):
    ob = bpy.data.objects.new(name, bpy.data.lights.new(name, kind))
    ob.data.energy = energy
    if kind == "AREA":
        ob.data.size = size
    d = np.array(direction, float)
    d /= np.linalg.norm(d)
    ob.location = Vector(mid + d * ext_r * 2)
    ob.rotation_euler = Vector(-d).to_track_quat("-Z", "Y").to_euler()
    sc.collection.objects.link(ob)


scale = ext_r**2
light("key", "AREA", 28 * scale, view + right * 0.8 + [0, 0, 1.2], ext_r)
light("fill", "AREA", 9 * scale, view - right * 1.0 + [0, 0, 0.3], ext_r)
light("rim", "AREA", 12 * scale, -view + [0, 0, 1.0], ext_r)

ground = bpy.data.objects.new("ground", bpy.data.meshes.new("ground"))
g = ext_r * 4
ground.data.from_pydata(
    [
        (mid[0] - g, mid[1] - g, zmin),
        (mid[0] + g, mid[1] - g, zmin),
        (mid[0] + g, mid[1] + g, zmin),
        (mid[0] - g, mid[1] + g, zmin),
    ],
    [],
    [(0, 1, 2, 3)],
)
ground.is_shadow_catcher = True
sc.collection.objects.link(ground)

for ri, (r, row) in enumerate(zip(rows, spec["rows"])):
    mat = bpy.data.materials.new(f"m{ri}")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*row.get("color", [0.7, 0.7, 0.7]), 1)
    bsdf.inputs["Roughness"].default_value = 0.45
    if row.get("vcolors"):  # per-vertex colours (error maps) replace the flat colour
        attr = mat.node_tree.nodes.new("ShaderNodeAttribute")
        attr.attribute_name = "err"
        mat.node_tree.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
    objs = []
    for c, (V, F) in enumerate(r):
        me = bpy.data.meshes.new(f"r{ri}c{c}")
        me.from_pydata((V + (centre_shift + c * width) * right).tolist(), [], F)
        me.polygons.foreach_set("use_smooth", [spec.get("smooth", False)] * len(F))
        if row.get("vcolors"):
            col = np.load(row["vcolors"][c])  # (N, 3) linear RGB
            ca = me.color_attributes.new("err", "FLOAT_COLOR", "POINT")
            ca.data.foreach_set("color", np.c_[col, np.ones(len(col))].ravel().tolist())
        me.materials.append(mat)
        ob = bpy.data.objects.new(me.name, me)
        sc.collection.objects.link(ob)
        objs.append(ob)
    sc.render.filepath = row["out"]
    bpy.ops.render.render(write_still=True)
    for ob in objs:
        bpy.data.objects.remove(ob)

cols = [
    world_to_camera_view(sc, cam, Vector(mid + (centre_shift + c * width) * right)).x
    for c in range(ncol)
]
json.dump(
    cols, open(spec["cols_out"], "w")
)  # column centres as fractions of image width
