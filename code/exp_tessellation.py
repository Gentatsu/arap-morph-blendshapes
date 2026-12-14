"""Tessellation independence: same bar, second half refined 4x along its axis; area vs uniform weights."""

import os

import numpy as np
import shapes
from metrics import diag, rms_dev, write_csv
from morph import Morph

L, K = 4.0, 16
xc = np.linspace(0, L, 41)  # coarse: 40 segments
xf = np.concatenate([xc[:21], np.linspace(2, L, 81)[1:]])  # fine: 20 + 80 segments
Vc, Fc = shapes.bar(L, 1.0, x_breaks=xc)
Vf, Ff = shapes.bar(L, 1.0, x_breaks=xf)
ring = np.r_[np.arange(21), 20 + 4 * np.arange(1, 21)]  # coarse ring -> fine ring
shared = np.r_[(ring[:, None] * K + np.arange(K)).ravel(), len(Vf) - 2, len(Vf) - 1]
assert np.allclose(Vf[shared], Vc)


def thicken(V, t):
    """Fine half grows to 1.5x thickness (non-isometric, so per-tet targets conflict)."""
    g = 1 + 0.5 * t * (V[:, 0] > 2)
    return np.c_[V[:, 0], V[:, 1] * g, V[:, 2] * g]


deforms = {
    "bend120": lambda V, t: shapes.bend(V, t * 2 * np.pi / 3, 0, L, L),
    "bend120_twist90": lambda V, t: shapes.twist(
        shapes.bend(V, t * 2 * np.pi / 3, 0, L, L), t * np.pi / 2, L
    ),
    "knee90_thick": lambda V, t: shapes.bend(thicken(V, t), t * np.pi / 2, 1.5, 2.5, L),
}
rows = []
dg = diag(Vc)
ts = np.linspace(0.1, 0.9, 9)
for dname, deform in deforms.items():
    for weights in ("area", "uniform"):
        for tr in ("fixed", "liu"):
            mc = Morph(Vc, deform(Vc, 1), Fc, weights=weights, translation=tr)
            mf = Morph(Vf, deform(Vf, 1), Ff, weights=weights, translation=tr)
            dev = [rms_dev(mf(t)[shared], mc(t), align=True) / dg for t in ts]
            rows.append(
                dict(
                    deform=dname,
                    weights=weights,
                    translation=tr,
                    fine_vs_coarse_max=max(dev),
                    worst_t=ts[int(np.argmax(dev))],
                )
            )
            print(rows[-1])
os.makedirs("../results/tessellation", exist_ok=True)
write_csv("../results/tessellation/summary.csv", rows)
