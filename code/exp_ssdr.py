"""SSDR baseline (Dem Bones, py-dem-bones 0.13.1): linear blend skinning fitted to 101 exact ARAP frames.

Error is measured on the fitted frames. Writes ../results/ssdr/ssdr.csv; `python exp_ssdr.py camel03 ...`
refits only the named cases. If Dem Bones' own initialisation returns fewer bones than asked (one bone on camel 3
and 10 and elephant 7 and 9; one short on four other fits), the bones start from k-means clusters of the vertex trajectories instead."""

import csv
import os
import sys
import time

import numpy as np
import py_dem_bones as pdb
import shapes
from exp_blendshape import TS, Exact
from metrics import diag, write_csv
from morph import Morph
from scipy.cluster.vq import kmeans2

OUT = "../results/ssdr"
BONES = (4, 8, 16, 32)


def rigid(A, B):
    """4x4 rigid transform (column convention) taking points A to B in the least-squares sense."""
    a, b = A.mean(0), B.mean(0)
    U, _, Wt = np.linalg.svd((A - a).T @ (B - b))
    R = (U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Wt))]) @ Wt).T
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, b - R @ a
    return T


def fit(V, Q, F, b, init):
    if init == "dembones":
        return pdb.solve_skinning(V, Q, b, faces=F, max_influences=4, iterations=30)
    # Dem Bones splits its first bone on the one-ring of the worst vertex far from the centroid; on a snout or
    # trunk tip that split never takes, so seed one rigid bone per k-means cluster of trajectories instead
    traj = np.c_[(Q - V).transpose(1, 0, 2).reshape(len(V), -1), V]
    lab = np.unique(kmeans2(traj, b, seed=0, minit="++")[1], return_inverse=True)[1]
    M = np.zeros((4 * len(Q), 4 * (lab.max() + 1)))
    for j in range(lab.max() + 1):
        for f, X in enumerate(Q):
            M[4 * f : 4 * f + 4, 4 * j : 4 * j + 4] = rigid(V[lab == j], X[lab == j])
    s = pdb.portable._prepare_solver(
        V, Q, lab.max() + 1, faces=F, max_influences=4, iterations=30
    )
    s.m = M  # with transformations given, Dem Bones skips its own clustering
    s.compute()
    return pdb.portable._read_skinning_result(s)


def main(only=()):
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for name, p, V, U, F in shapes.real_pairs():  # all six classes, ~1.5 h
        case = f"{name}{p:02d}"
        if only and case not in only:
            continue
        Q = Exact(Morph(V, U, F))(TS)
        Vh = np.c_[V, np.ones(len(V))]
        for b in BONES:
            t0 = time.perf_counter()
            init = "dembones"
            r = fit(V, Q, F, b, init)
            if len(r.weights) < b:
                init = "kmeans"
                r = fit(V, Q, F, b, init)
            sec = time.perf_counter() - t0
            P = np.einsum("bv,fbij,vj->fvi", r.weights, r.transforms, Vh)[..., :3]
            d = np.linalg.norm(P - Q, axis=2) / diag(V)
            rows.append(
                dict(
                    case=case,
                    bones=b,
                    bones_out=len(r.weights),
                    max_err=float(d.max()),
                    mean_err=float(d.mean()),
                    fit_seconds=round(sec, 2),
                    init=init,
                )
            )
            print(rows[-1], flush=True)
    if only:  # replace the named cases' rows, keep the rest
        new = {(r["case"], r["bones"]): r for r in rows}
        old = list(csv.DictReader(open(f"{OUT}/ssdr.csv")))
        rows = [
            new.get(
                (r["case"], int(r["bones"])), {**r, "init": r.get("init") or "dembones"}
            )
            for r in old
        ]
    write_csv(f"{OUT}/ssdr.csv", rows)


if __name__ == "__main__":
    main(set(sys.argv[1:]))
