"""What an engine plays: the Bernstein rig with keyed weights (glTF LINEAR or CUBICSPLINE) and float32 storage.

Per case at its Chebyshev k: worst vertex deviation from the polynomial rig, as a fraction of the diagonal; also
collocation conditioning and control-mesh size. Writes ../results/blendshape/{playback,collocation}.csv.
`python exp_playback.py gltf` re-exports the twist and horse-3 glTF rigs and replays them in Blender;
`python exp_playback.py gltf-all` does the same for the Bernstein rigs of all 62 cases (blender_check_all.csv).
"""

import csv
import itertools
import sys

import numpy as np
import shapes
from exp_blendshape import (
    OUT,
    TS,
    Exact,
    bernstein,
    cheb_nodes,
    export_and_check,
    real,
    synthetic,
)
from metrics import diag, write_csv
from morph import Morph

SUB = 20  # samples per key interval


def dbernstein(n, ts):
    """Derivatives of the degree-n Bernstein basis, (len(ts), n + 1)."""
    b = np.c_[np.zeros(len(ts)), bernstein(n - 1, ts), np.zeros(len(ts))]
    return n * (b[:, :-1] - b[:, 1:])


def keyed(n, keys, ts, form):
    """Weights played from keys: LINEAR, or CUBICSPLINE with exact derivatives (glTF Hermite formula)."""
    W = bernstein(n, keys)
    if form == "linear":
        return np.stack([np.interp(ts, keys, w) for w in W.T], 1)
    dW = dbernstein(n, keys)
    i = np.clip(np.searchsorted(keys, ts, side="right") - 1, 0, len(keys) - 2)
    h = keys[i + 1] - keys[i]
    s = ((ts - keys[i]) / h)[:, None]
    h = h[:, None]
    return (
        (2 * s**3 - 3 * s**2 + 1) * W[i]
        + h * (s**3 - 2 * s**2 + s) * dW[i]
        + (-2 * s**3 + 3 * s**2) * W[i + 1]
        + h * (s**3 - s**2) * dW[i + 1]
    )


def max_dev(dW, D, dg, chunk=64):
    """max over t and vertices of ||sum_j dW[t, j] D[j]|| / dg."""
    return (
        max(
            float(
                np.linalg.norm(
                    np.einsum("tj,jnd->tnd", dW[a : a + chunk], D), axis=2
                ).max()
            )
            for a in range(0, len(dW), chunk)
        )
        / dg
    )


def collocation():
    rows = []
    for k in range(2, 13):
        Bn = bernstein(k - 1, cheb_nodes(k))
        rows.append(
            dict(
                k=k,
                cond2=float(np.linalg.cond(Bn)),
                inv_inf=float(np.abs(np.linalg.inv(Bn)).sum(1).max()),
            )
        )
    return rows


def need():
    return {
        r["case"]: int(r["chebyshev"])
        for r in csv.DictReader(open(f"{OUT}/k_needed.csv"))
    }


def main():
    ks, rows = need(), []
    for name, V, F, m in itertools.chain(synthetic(), real()):
        k, dg = ks[name], diag(V)
        n, nodes = k - 1, cheb_nodes(k)
        frames = Exact(m)(nodes)
        Y = np.linalg.solve(bernstein(n, nodes), frames.reshape(k, -1)).reshape(
            frames.shape
        )
        D = Y[1:] - Y[0]
        r = dict(case=name, k=k, verts=len(V))
        for keys, forms in (
            (TS, ("linear", "cubic")),
            (np.linspace(0, 1, 1001), ("linear",)),
        ):
            ts = np.linspace(0, 1, (len(keys) - 1) * SUB + 1)
            W = bernstein(n, ts)
            for form in forms:
                dW = keyed(n, keys, ts, form) - W
                r[f"{form}{len(keys)}_weight"] = float(np.abs(dW).max())
                r[f"{form}{len(keys)}_vertex"] = max_dev(dW[:, 1:], D, dg)
        # float32: base and targets stored and blended in float32, against the float64 polynomial
        W = bernstein(n, np.linspace(0, 1, 201))
        P64 = np.einsum("tj,jnd->tnd", W, Y)
        P32 = Y[0].astype(np.float32) + np.einsum(
            "tj,jnd->tnd", W[:, 1:].astype(np.float32), D.astype(np.float32)
        )
        r["float32_vertex"] = float(np.linalg.norm(P32 - P64, axis=2).max() / dg)
        # control-mesh size: largest control-mesh offset over largest frame offset from the base
        r["control_over_frame"] = float(
            np.linalg.norm(D, axis=2).max()
            / np.linalg.norm(frames[1:] - frames[0], axis=2).max()
        )
        rows.append(r)
        print(r, flush=True)
    write_csv(f"{OUT}/playback.csv", rows)
    write_csv(f"{OUT}/collocation.csv", collocation())


def gltf():
    tw = next(c for c in synthetic() if c[0] == "twist270")
    _, _, V, U, F = next(p for p in shapes.real_pairs(["horse"]) if p[1] == 3)
    export_and_check([tw, ("horse03", V, F, Morph(V, U, F))], need())


def gltf_all():
    export_and_check(
        itertools.chain(synthetic(), real()),
        need(),
        forms=("bernstein",),
        tag="_all",
        gdir=f"{OUT}/gltf_all",
    )


if __name__ == "__main__":
    dict(gltf=gltf, **{"gltf-all": gltf_all}).get(
        sys.argv[1] if sys.argv[1:] else "", main
    )()
