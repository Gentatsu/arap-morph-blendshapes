"""Rerun only the Liu-style baseline (now Liu et al. 2011, Eq. 11) on the real pairs and patch its rows into
../results/real/{summary_all,symmetry,summary_mean,summary_by_model}.csv. Per-pair files go to ../results/real_liu2011/."""

import csv

import numpy as np
import shapes
from baselines import liu
keys = ["edge_err_mid", "edge_err_worst", "area_ratio_worst", "vol_ratio_worst", "arap_mid", "arap_worst", "rms_accel"]
from metrics import diag, evaluate, write_csv

OUT = "../results/real"
rd = lambda p: list(csv.DictReader(open(p)))
num = lambda r: {
    k: (float(v) if k not in ("model", "method", "pose") and v != "" else v)
    for k, v in r.items()
}

allrows = [num(r) for r in rd(f"{OUT}/summary_all.csv") if r["method"] != "liu"]
symrows = [num(r) for r in rd(f"{OUT}/symmetry.csv") if r["method"] != "liu"]
for name, k, V, U, F in shapes.real_pairs():
    for r in evaluate(
        dict(liu=liu(V, U, F)),
        V,
        U,
        F,
        f"../results/real_liu2011/{name}{k:02d}",
        save_ts=(),
    ):
        allrows.append(dict(model=name, pose=k, **r))
    ab, ba = liu(V, U, F), liu(U, V, F)
    dg = diag(V)
    se = (
        max(
            np.linalg.norm(ab(t) - ba(1 - t), axis=1).max()
            for t in np.linspace(0.1, 0.9, 9)
        )
        / dg
    )
    symrows.append(dict(model=name, pose=k, method="liu", sym_err=se))
    print(name, k, flush=True)


def mean_rows(models):
    agg = []
    for m in dict.fromkeys(r["method"] for r in allrows):
        rs = [r for r in allrows if r["method"] == m and r["model"] in models]
        sy = [
            r["sym_err"] for r in symrows if r["method"] == m and r["model"] in models
        ]
        agg.append(
            dict(
                method=m,
                pairs=len(rs),
                **{c: float(np.mean([r[c] for r in rs])) for c in keys},
                sym_err_max=float(max(sy)) if sy else "",
            )
        )
    return agg


write_csv(f"{OUT}/summary_all.csv", allrows)
write_csv(f"{OUT}/symmetry.csv", symrows)
write_csv(f"{OUT}/summary_mean.csv", mean_rows(shapes.REAL))
write_csv(
    f"{OUT}/summary_by_model.csv",
    [dict(model=c, **r) for c in shapes.REAL for r in mean_rows([c])],
)
