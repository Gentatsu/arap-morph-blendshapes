"""Real meshes: Sumner & Popovic pose sets, reference -> pose k (shapes.REAL)."""

import numpy as np
import shapes
from baselines import Linear, alexa, liu
from metrics import diag, evaluate, write_csv
from morph import Morph

OUT = "../results/real"
SAVE = {("horse", 3), ("camel", 3)}  # pairs whose OBJ frames are kept for rendering


def methods(V, U, F):
    return dict(
        linear=Linear(V, U, F),
        alexa=alexa(V, U, F),
        liu=liu(V, U, F),
        ours=Morph(V, U, F),
        ours_liuT=Morph(V, U, F, translation="liu"),
        ours_sym=Morph(V, U, F, symmetric=True),
        ours_lift=Morph(V, U, F, lift=True),
    )


def symmetry_error(make, V, U, F, ts=np.linspace(0.1, 0.9, 9)):
    ab, ba = make(V, U, F), make(U, V, F)
    return max(np.linalg.norm(ab(t) - ba(1 - t), axis=1).max() for t in ts) / diag(V)


SYM = dict(
    alexa=alexa,
    liu=liu,
    ours=lambda V, U, F: Morph(V, U, F),
    ours_liuT=lambda V, U, F: Morph(V, U, F, translation="liu"),
    ours_sym=lambda V, U, F: Morph(V, U, F, symmetric=True),
    ours_sym_liuT=lambda V, U, F: Morph(V, U, F, symmetric=True, translation="liu"),
)

allrows, symrows = [], []
for name, k, V, U, F in shapes.real_pairs():
    out = f"{OUT}/{name}{k:02d}"
    save = (0, 0.25, 0.5, 0.75, 1) if (name, k) in SAVE else ()
    for r in evaluate(methods(V, U, F), V, U, F, out, save_ts=save):
        allrows.append(dict(model=name, pose=k, **r))
    symrows += [
        dict(model=name, pose=k, method=m, sym_err=symmetry_error(f, V, U, F))
        for m, f in SYM.items()
    ]
    print(name, k, flush=True)
write_csv(f"{OUT}/summary_all.csv", allrows)
write_csv(f"{OUT}/symmetry.csv", symrows)

# mean over all pairs (and per class), per method
keys = [
    "edge_err_mid",
    "edge_err_worst",
    "area_ratio_worst",
    "vol_ratio_worst",
    "arap_mid",
    "arap_worst",
    "rms_accel",
]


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
                **{k: float(np.mean([r[k] for r in rs])) for k in keys},
                sym_err_max=float(max(sy)) if sy else "",
            )
        )
    return agg


agg = mean_rows(shapes.REAL)
write_csv(f"{OUT}/summary_mean.csv", agg)
write_csv(
    f"{OUT}/summary_by_model.csv",
    [dict(model=c, **r) for c in shapes.REAL for r in mean_rows([c])],
)
for r in agg:
    print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
