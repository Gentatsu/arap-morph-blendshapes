"""Time shape-key playback in Blender: 101 frame_set calls with and without the shape keys.
blender -b --factory-startup --python engine_blender.py -- spec.json out.csv"""

import csv
import json
import sys
import time

import bpy

spec_path, out_path = sys.argv[sys.argv.index("--") + 1 :][:2]
rows = []
for case in json.load(open(spec_path)):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=case["gltf"])
    sc = bpy.context.scene
    ob = next(o for o in sc.objects if o.type == "MESH")
    frames = range(sc.frame_start, sc.frame_start + 101)

    def per_frame():
        best = float("inf")
        for _ in range(3):
            t0 = time.perf_counter()
            for f in frames:
                sc.frame_set(f)
                ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
            best = min(best, (time.perf_counter() - t0) / len(frames))
        return best

    with_keys = per_frame()
    targets = len(ob.data.shape_keys.key_blocks) - 1
    ob.shape_key_clear()
    ob.data.animation_data_clear()
    without = per_frame()
    rows.append(
        dict(
            case=case["case"],
            targets=targets,
            blender=bpy.app.version_string,
            blender_frame_ms=1e3 * with_keys,
            blender_overhead_ms=1e3 * without,
            blender_shapekey_ms=1e3 * (with_keys - without),
        )
    )
    print(rows[-1], flush=True)

with open(out_path, "w", newline="") as fh:
    w = csv.DictWriter(fh, list(rows[0]))
    w.writeheader()
    w.writerows(rows)
