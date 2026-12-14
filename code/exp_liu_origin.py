"""Origin dependence of the Liu et al. 2011 translation term: translate both limb inputs, compare at t=0.5.
Writes ../results/limb/liu_origin.csv."""

import numpy as np
import shapes
from baselines import liu
from metrics import diag, write_csv
from morph import Morph

L = 4.0
V, F = shapes.bar(L, 1.0, n_len=40, n_side=4)
U = shapes.bend(V, np.pi / 2, 0.5 * L, 0.75 * L, L)  # limb case: no faces near 180 deg
rows = []
for shift in (1.0, 10.0):
    s = np.array([shift * diag(V), 0, 0])
    for name, make in (
        ("liu", liu),
        ("ours_liuT", lambda a, b, f: Morph(a, b, f, translation="liu")),
    ):
        d = np.linalg.norm(
            make(V + s, U + s, F)(0.5) - s - make(V, U, F)(0.5), axis=1
        ).max() / diag(V)
        rows.append(dict(method=name, shift_diag=shift, max_diff_t05=float(d)))
        print(rows[-1])
write_csv("../results/limb/liu_origin.csv", rows)
