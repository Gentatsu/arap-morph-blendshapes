"""Engine-side cost: morph-target playback (Blender, background) against the per-frame exact solve.

Also counts multiply-adds and memory for both. Writes ../results/engine/engine.csv."""

import json
import os
import subprocess
import time

import numpy as np
import shapes
from exp_blendshape import TOL, TS, Exact, cheb_nodes, lagrange, write_gltf
from metrics import diag, write_csv
from morph import Morph

OUT = os.path.abspath("../results/engine")
CASES = [("horse", 3), ("camel", 3), ("elephant", 1)]


def k_for_tol(m, V):
    ex, dg = Exact(m), diag(V)
    Q = ex(TS)
    for k in range(2, 20):
        P = np.einsum("tk,knd->tnd", lagrange(cheb_nodes(k), TS), ex(cheb_nodes(k)))
        if (np.linalg.norm(P - Q, axis=2) / dg).max() < TOL:
            return k, ex


def main():
    os.makedirs(OUT, exist_ok=True)
    pairs = {
        (c, k): (V, U, F) for c, k, V, U, F in shapes.real_pairs([c for c, _ in CASES])
    }
    rows, spec = [], []
    for c, p in CASES:
        V, U, F = pairs[(c, p)]
        m = Morph(V, U, F)
        k, ex = k_for_tol(m, V)
        nodes = cheb_nodes(k)
        gl = f"{OUT}/{c}{p:02d}.gltf"
        write_gltf(gl, ex(nodes), F, nodes, "bernstein")
        ts = np.linspace(0.05, 0.95, 10)
        solve = []
        for t in ts:
            t0 = time.perf_counter()
            m(t)
            solve.append(time.perf_counter() - t0)
        Y = np.random.default_rng(0).standard_normal((k, len(V), 3)).astype(np.float32)
        w = np.full(k - 1, 0.1, np.float32)
        blend = []
        for _ in range(50):
            t0 = time.perf_counter()
            Y[0] + np.tensordot(w, Y[1:], 1)
            blend.append(time.perf_counter() - t0)
        N, M = len(V), len(F)
        lu = m.factor.L.nnz + m.factor.U.nnz
        rows.append(
            dict(
                case=f"{c}{p:02d}",
                N=N,
                M=M,
                k=k,
                rig_madds=(k - 1) * 3 * N,
                rig_bytes=k * 3 * N * 4,
                solve_backsub_madds=3 * lu,
                solve_rhs_madds=3 * m.W.nnz,
                solve_bytes=lu * 12 + m.W.nnz * 12 + M * 12 * 8,
                lu_nnz=lu,
                W_nnz=m.W.nnz,
                python_solve_ms=1e3 * float(np.median(solve)),
                numpy_blend_ms=1e3 * float(np.median(blend)),
            )
        )
        spec.append(dict(case=f"{c}{p:02d}", gltf=gl))
        print(rows[-1], flush=True)
    json.dump(spec, open(f"{OUT}/spec.json", "w"))
    subprocess.run(
        [
            "blender",
            "-b",
            "--factory-startup",
            "--python",
            "engine_blender.py",
            "--",
            f"{OUT}/spec.json",
            f"{OUT}/blender_timing.csv",
        ],
        check=True,
        capture_output=True,
    )
    bl = {
        r["case"]: r
        for r in __import__("csv").DictReader(open(f"{OUT}/blender_timing.csv"))
    }
    for r in rows:
        r.update({k: v for k, v in bl[r["case"]].items() if k != "case"})
    write_csv(f"{OUT}/engine.csv", rows)


if __name__ == "__main__":
    main()
