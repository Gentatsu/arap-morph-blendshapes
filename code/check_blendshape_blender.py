"""Import each glTF morph rig, play it at key times and between keys, compare with exact frames.
blender -b --factory-startup --python check_blendshape_blender.py -- spec.json out.csv"""

import csv
import json
import sys

import bpy
import numpy as np

spec_path, out_path = sys.argv[sys.argv.index("--") + 1 :][:2]
rows = []
for case in json.load(open(spec_path)):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=case["gltf"])
    ob = next(o for o in bpy.context.scene.objects if o.type == "MESH")
    keys = ob.data.shape_keys.key_blocks[1:]
    W = np.loadtxt(case["gltf"][:-5] + "_weights.csv", delimiter=",", skiprows=1)[:, 2:]
    sc = bpy.context.scene

    def play(frame):
        sc.frame_set(int(frame), subframe=frame - int(frame))
        dg = bpy.context.evaluated_depsgraph_get()
        me = ob.evaluated_get(dg).to_mesh()
        M = np.array(ob.matrix_world)
        P = np.array([v.co[:] for v in me.vertices]) @ M[:3, :3].T + M[:3, 3]
        vals = np.array([k.value for k in ob.data.shape_keys.key_blocks[1:]])
        return P[:, [0, 2, 1]] * [1, 1, -1], vals  # Blender Z-up -> glTF Y-up

    # importer frame offset: the frame whose key values equal the weights at t = 0.01
    off = min((0, 1), key=lambda o: np.abs(play(o + 1)[1] - W[1]).max())
    d = np.load(case["exact"])
    form = case["case"].rsplit("_", 1)[1]
    for t, Q, R, w in zip(d["ts"], d["frames"], d["poly"], d[f"w_{form}"]):
        P, vals = play(off + 100 * t)
        rows.append(
            dict(
                case=case["case"],
                k=case["k"],
                t=float(t),
                verts_blender=len(P),
                verts=len(Q),
                frame_offset=off,
                slider_min=min(k.slider_min for k in keys),
                weight_err=float(np.abs(vals - w[1:]).max()),
                max_err=float(np.linalg.norm(P - Q, axis=1).max() / d["diag"]),
                playback_err=float(np.linalg.norm(P - R, axis=1).max() / d["diag"]),
            )
        )
        print(rows[-1])

with open(out_path, "w", newline="") as fh:
    w = csv.DictWriter(fh, list(rows[0]))
    w.writeheader()
    w.writerows(rows)
