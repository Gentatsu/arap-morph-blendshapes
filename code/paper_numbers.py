"""Print every derived number quoted in the paper from the result CSVs (medians, ranges, counts)."""

import csv
from collections import defaultdict

import numpy as np

R = "../results"
rd = lambda p: list(csv.DictReader(open(f"{R}/{p}")))
SYN = ("bend180", "twist270", "rot200", "limb")
cls = lambda c: c.rstrip("0123456789")

err = rd("blendshape/errors.csv")
E = defaultdict(dict)  # (method, k) -> case -> max_err
for r in err:
    E[(r["method"], int(r["k"]))][r["case"]] = float(r["max_err"])
cases = list(E[("chebyshev", 2)])
real = [c for c in cases if c not in SYN]
print("cases", len(cases), "real", len(real))

print("\nmedian max error over all cases (Table errk)")
for k in (3, 4, 6, 8, 12):
    print(
        k,
        *(
            f"{np.median(list(E[(m, k)].values())):.2g}"
            for m in ("chebyshev", "piecewise_linear", "pca", "pca_midpoints")
        ),
    )

print("\nChebyshev vs piecewise linear / PCA")
for k in (3, 4, 6, 8, 12):
    ratio = [E[("piecewise_linear", k)][c] / E[("chebyshev", k)][c] for c in cases]
    win_pl = sum(E[("chebyshev", k)][c] < E[("piecewise_linear", k)][c] for c in cases)
    pca_win = sum(E[("pca_midpoints", k)][c] < E[("chebyshev", k)][c] for c in cases)
    pca_win_s = sum(E[("pca", k)][c] < E[("chebyshev", k)][c] for c in cases)
    print(
        f"k={k}: cheb beats PL in {win_pl}/{len(cases)}, median PL/cheb {np.median(ratio):.3g};"
        f" PCA-between beats cheb {pca_win}, PCA-stored beats cheb {pca_win_s}"
    )
fl = defaultdict(int)
for r in err:
    if r["method"] == "chebyshev":
        fl[int(r["k"])] = max(fl[int(r["k"])], int(r["flipped"]))
print("max flipped faces, Chebyshev, per k:", dict(fl))

print("\nk needed (<1e-3), ranges per class")
need = rd("blendshape/k_needed.csv")
by = defaultdict(list)
for r in need:
    by[r["case"] if r["case"] in SYN else cls(r["case"])].append(r)
for g, rs in by.items():
    rng = lambda key: (
        lambda v: f"{min(v)}-{max(v)}" if min(v) != max(v) else f"{v[0]}"
    )(sorted(int(str(r[key]).lstrip(">")) for r in rs))
    th = sorted(float(r["theta_max_deg"]) for r in rs)
    print(
        g,
        len(rs),
        f"theta {th[0]:.0f}-{th[-1]:.0f}",
        *(
            f"{k}={rng(k)}"
            for k in (
                "chebyshev",
                "bound_sharp",
                "bound_simple",
                "piecewise_linear",
                "pca",
            )
        ),
    )
d = [int(r["bound_sharp"]) - int(r["chebyshev"]) for r in need]
print(
    "bound_sharp - measured k: min",
    min(d),
    "max",
    max(d),
    "counts",
    np.bincount(np.array(d) - min(d)),
)
d2 = [int(r["bound_simple"]) - int(r["chebyshev"]) for r in need]
print("bound_simple - measured k: min", min(d2), "max", max(d2))

print("\nbound vs measured")
b = rd("blendshape/bound.csv")
ok = [r for r in b if r["measured"] and float(r["measured"]) > 1e-12]
ratio = np.array([float(r["bound_sharp"]) / float(r["measured"]) for r in ok])
rs = np.array([float(r["bound_simple"]) / float(r["measured"]) for r in ok])
viol = [
    r for r in b if r["measured"] and float(r["measured"]) > float(r["bound_sharp"])
]
print(
    len(ok),
    "pairs >1e-12: sharp/measured min %.3g median %.3g max %.3g"
    % (ratio.min(), np.median(ratio), ratio.max()),
)
print("simple/measured median %.3g max %.3g" % (np.median(rs), rs.max()))
print(
    "violations (all, incl <1e-12):",
    [(r["case"], r["k"], r["measured"], r["bound_sharp"]) for r in viol],
)
C = defaultdict(set)
sec = defaultdict(list)
for r in b:
    C[r["case"] if r["case"] in SYN else cls(r["case"])].add(
        round(float(r["C_over_diag"]), 2)
    )
    sec[r["case"] if r["case"] in SYN else cls(r["case"])].append(
        float(r["bound_seconds"])
    )
for g in C:
    print(
        g,
        "kappa/diag",
        min(C[g]),
        "-",
        max(C[g]),
        "bound s",
        min(sec[g]),
        "-",
        max(sec[g]),
    )
sw = rd("blendshape/twist_sweep.csv")
v = [r for r in sw if r["measured"] and float(r["measured"]) > float(r["bound_sharp"])]
print(
    "sweep violations",
    [(r["case"], r["k"], r["measured"], r["bound_sharp"]) for r in v],
)
print("sweep theta", sorted({(r["case"], r["theta_max_deg"]) for r in sw}))
print(
    "zeta max (real)", max(float(r["sigma_max"]) for r in need if r["case"] not in SYN)
)

print("\nmesh size")
for r in rd("blendshape/mesh_size.csv"):
    if r["k"] == "6":
        print(r["case"], r["verts"], r["max_err"], r["bound_sharp"])

print("\nreal summary")
for r in rd("real/summary_mean.csv"):
    print(
        r["method"],
        r["pairs"],
        *(
            f"{float(r[k]):.3g}"
            for k in ("edge_err_mid", "area_ratio_worst", "vol_ratio_worst", "arap_mid")
        ),
        r["sym_err_max"],
    )

print("\nSSDR, all 58 pairs: bones, median / min / max of max error, median fit s, refits")
ss = rd("ssdr/ssdr.csv")
for b in sorted({int(r["bones"]) for r in ss}):
    rs = [r for r in ss if int(r["bones"]) == b]
    e = [float(r["max_err"]) for r in rs]
    print(
        b,
        len(rs),
        f"{np.median(e):.2g} {min(e):.2g} {max(e):.2g}",
        f"{np.median([float(r['fit_seconds']) for r in rs]):.3g}",
        sum(r.get("init") == "kmeans" for r in rs),
        all(int(r["bones_out"]) == b for r in rs),
    )

print("\nBlender playback, all cases (Bernstein rigs)")
bl = rd("blendshape/blender_check_all.csv")
for on_key in (True, False):
    rs = [r for r in bl if (round(float(r["t"]) * 100, 6) % 1 == 0) == on_key]
    print(
        "on keys" if on_key else "between keys",
        len({r["case"] for r in rs}),
        *(f"{k} {max(float(r[k]) for r in rs):.2g}" for k in ("weight_err", "playback_err", "max_err")),
    )
