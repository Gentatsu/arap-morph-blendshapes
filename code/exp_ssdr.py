"""SSDR baseline (Dem Bones, py-dem-bones 0.13.1): linear blend skinning fitted to 101 exact ARAP frames.

Error is measured on the fitted frames (as for 'PCA, stored frames'). Writes ../results/ssdr/ssdr.csv."""

import os
import time

import numpy as np
import py_dem_bones as pdb
import shapes
from exp_blendshape import TS, Exact
from metrics import diag, write_csv
from morph import Morph

OUT = "../results/ssdr"
BONES = (4, 8, 16, 32)

os.makedirs(OUT, exist_ok=True)
rows = []
CLASSES = tuple(shapes.REAL)  # all six classes, ~1.5 h
for name, p, V, U, F in shapes.real_pairs(CLASSES):
    Q = Exact(Morph(V, U, F))(TS)
    Vh = np.c_[V, np.ones(len(V))]
    for b in BONES:
        t0 = time.perf_counter()
        r = pdb.solve_skinning(V, Q, b, faces=F, max_influences=4, iterations=30)
        sec = time.perf_counter() - t0
        P = np.einsum("bv,fbij,vj->fvi", r.weights, r.transforms, Vh)[..., :3]
        d = np.linalg.norm(P - Q, axis=2) / diag(V)
        rows.append(
            dict(
                case=f"{name}{p:02d}",
                bones=b,
                bones_out=len(r.weights),
                max_err=float(d.max()),
                mean_err=float(d.mean()),
                fit_seconds=round(sec, 2),
            )
        )
        print(rows[-1], flush=True)
write_csv(f"{OUT}/ssdr.csv", rows)
