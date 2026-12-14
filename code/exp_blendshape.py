"""ARAP morph compiled to k morph targets (exact frames at Chebyshev-Lobatto nodes, Lagrange weights).

Compared at equal k against piecewise-linear keyframes, PCA of 101 exact frames and the linear blend; plus the
a-priori error bound (paper, Section 4.1) and a glTF export. `python exp_blendshape.py [plot]` (plot: replot from CSVs).
"""

import csv
import itertools
import json
import os
import subprocess
import sys
import time
from math import comb, factorial

import numpy as np
import shapes
from metrics import diag, edges, flipped, write_csv
from morph import Morph

OUT, FIG = "../results/blendshape", "../figures"
KS = tuple(range(2, 13))
TS = np.linspace(0, 1, 101)
TOL = 1e-3
NS = np.arange(1, 24)  # polynomial degrees for the bound (k = n + 1)
L = 4.0
SYN = ("bend180", "twist270", "rot200", "limb")


def cheb_nodes(k):
    return (1 - np.cos(np.pi * np.arange(k) / (k - 1))) / 2


def lagrange(nodes, ts):
    """(len(ts), k) Lagrange weights: the morph-target weight curves."""
    W = np.ones((len(ts), len(nodes)))
    for j, tj in enumerate(nodes):
        for m, tm in enumerate(nodes):
            if m != j:
                W[:, j] *= (ts - tm) / (tj - tm)
    return W


def hats(nodes, ts):
    return np.stack([np.interp(ts, nodes, e) for e in np.eye(len(nodes))], 1)


class Exact:
    """Exact frames with a cache (keyframe scans reuse t values)."""

    def __init__(self, m):
        self.m, self.c = m, {}

    def __call__(self, ts):
        for t in map(float, ts):
            if t not in self.c:
                self.c[t] = self.m(t)
        return np.array([self.c[float(t)] for t in ts])


def errors(P, Q, F, E, dg):
    d = np.linalg.norm(P - Q, axis=2) / dg
    ln = lambda X: np.linalg.norm(X[:, E[:, 1]] - X[:, E[:, 0]], axis=2)
    lq = ln(Q)
    return dict(
        max_err=float(d.max()),
        mean_err=float(d.mean()),
        edge_err=float((np.abs(ln(P) - lq) / lq).mean(1).max()),
        flipped=max(flipped(p, q, F) for p, q in zip(P, Q)),
    )


def face_eps(m):
    """(faces*terms, len(NS)) bound on sup_t ||A_T(t) - interpolant||_2 at n+1 Lobatto nodes (paper, eps_T(d))."""
    out = []
    for _, _, rv, S, _ in m.terms:
        th = np.linalg.norm(rv, axis=1)
        s = np.maximum(1, np.linalg.norm(S, 2, axis=(1, 2)))
        sig = np.linalg.norm(S - np.eye(3), 2, axis=(1, 2))
        out.append(
            np.stack(
                [
                    4.0**-n
                    / factorial(n + 1)
                    * (th ** (n + 1) * s + (n + 1) * th**n * sig)
                    for n in NS
                ],
                1,
            )
        )
    return np.concatenate(out)


def bound(m, dg, chunk=256):
    """A-priori bounds over NS, as bbox fractions: sharp = max_i sum_T c_iT eps_T, simple = C max_T eps_T.

    c_iT = sum over T's 3 columns of |(H_ff^-1 W_f)_i,.|; costs one solve per free vertex (chunked)."""
    eps = face_eps(m)
    Wt = m.W[m.free].T.tocsr()
    nf, G = len(m.free), Wt.shape[0] // 3
    sharp, rowsum = np.zeros((nf, len(NS))), np.zeros(nf)
    for a in range(0, nf, chunk):
        idx = np.arange(a, min(a + chunk, nf))
        E = np.zeros((nf, len(idx)))
        E[idx, np.arange(len(idx))] = 1
        C = np.abs(Wt @ m.solve(E)).reshape(G, 3, len(idx)).sum(1)
        sharp[idx], rowsum[idx] = C.T @ eps, C.sum(0)
    C = rowsum.max()
    return sharp.max(0) / dg, C * eps.max(0) / dg, C / dg


def theta_sigma(m):
    th = max(np.linalg.norm(rv, axis=1).max() for _, _, rv, _, _ in m.terms)
    sig = max(
        np.linalg.norm(S - np.eye(3), 2, axis=(1, 2)).max() for *_, S, _ in m.terms
    )
    return float(np.degrees(th)), float(sig)


def k_needed(err, kmax):
    for k in range(2, kmax + 1):
        if err(k) < TOL:
            return k
    return f">{kmax}"


def run_case(name, V, F, m, full=True):
    """Error rows per (method, k), bound rows per k, and k needed (full=False: Chebyshev + bound only)."""
    dg, E, ex = diag(V), edges(F), Exact(m)
    Q = ex(TS)
    th, sig = theta_sigma(m)
    cheb = lambda k: np.einsum(
        "tk,knd->tnd", lagrange(cheb_nodes(k), TS), ex(cheb_nodes(k))
    )
    pl = lambda k: np.einsum(
        "tk,knd->tnd", hats(np.linspace(0, 1, k), TS), ex(np.linspace(0, 1, k))
    )
    X = Q.reshape(len(TS), -1)
    mu = X.mean(0)
    Uc, s, Vt = np.linalg.svd(X - mu, full_matrices=False)
    pca = lambda k: (mu + (Uc[:, : k - 1] * s[: k - 1]) @ Vt[: k - 1]).reshape(Q.shape)
    maxerr = lambda f: lambda k: float((np.linalg.norm(f(k) - Q, axis=2) / dg).max())

    methods = (
        dict(chebyshev=cheb, piecewise_linear=pl, pca=pca)
        if full
        else dict(chebyshev=cheb)
    )
    base = dict(
        case=name, theta_max_deg=round(th, 2), sigma_max=round(sig, 4), verts=len(V)
    )
    rows = [
        dict(base, method=mn, k=k, **errors(f(k), Q, F, E, dg))
        for mn, f in methods.items()
        for k in KS
    ]
    if full:  # PCA between its stored frames: coefficients linearly interpolated, checked at the 100 midpoints
        mid = (TS[1:] + TS[:-1]) / 2
        Qm = ex(mid)
        for k in KS:
            c = Uc[:, : k - 1] * s[: k - 1]
            c = (c[1:] + c[:-1]) / 2
            rows.append(
                dict(
                    base,
                    method="pca_midpoints",
                    k=k,
                    **errors((mu + c @ Vt[: k - 1]).reshape(Qm.shape), Qm, F, E, dg),
                )
            )
        rows.append(
            dict(
                base,
                method="linear",
                k=2,
                **errors(
                    np.einsum("t,nd->tnd", 1 - TS, V)
                    + np.einsum("t,nd->tnd", TS, Q[-1]),
                    Q,
                    F,
                    E,
                    dg,
                ),
            )
        )
    t0 = time.perf_counter()
    sharp, simple, C = bound(m, dg)
    tb = time.perf_counter() - t0
    meas = {r["k"]: r["max_err"] for r in rows if r["method"] == "chebyshev"}
    brows = [
        dict(
            base,
            k=n + 1,
            measured=meas.get(n + 1, ""),
            bound_sharp=b1,
            bound_simple=b2,
            C_over_diag=C,
            bound_seconds=round(tb, 2),
        )
        for n, b1, b2 in zip(NS, sharp, simple)
    ]
    first = lambda b: next((n + 1 for n, x in zip(NS, b) if x < TOL), f">{NS[-1] + 1}")
    need = dict(
        base,
        chebyshev=k_needed(maxerr(cheb), 30),
        bound_sharp=first(sharp),
        bound_simple=first(simple),
    )
    if full:
        need.update(
            piecewise_linear=k_needed(maxerr(pl), 101), pca=k_needed(maxerr(pca), 101)
        )
    return rows, brows, need


def synthetic():
    V, F = shapes.bar(L, 1.0, n_len=40, n_side=4)
    th = np.radians(200)
    yield "bend180", V, F, Morph(V, shapes.bend(V, np.pi, 0, L, L), F, lift=True)
    yield "twist270", V, F, Morph(V, shapes.twist(V, 1.5 * np.pi, L), F, lift=True)
    yield (
        "rot200",
        V,
        F,
        Morph(
            V,
            shapes.rotate_z(V, th, V.mean(0)),
            F,
            translation="liu",
            lift=True,
            root_hint=[0, 0, th],
        ),
    )
    yield (
        "limb",
        V,
        F,
        Morph(V, shapes.bend(V, np.pi / 2, 0.5 * L, 0.75 * L, L), F, lift=True),
    )


def real():
    for name, k, V, U, F in shapes.real_pairs():
        yield f"{name}{k:02d}", V, F, Morph(V, U, F)


def bernstein(n, ts):
    return np.stack([comb(n, j) * ts**j * (1 - ts) ** (n - j) for j in range(n + 1)], 1)


KEYS = np.linspace(
    0, 1, 1001
)  # glTF weight keys; LINEAR playback adds < 1e-6 of the diagonal (exp_playback.py)
FPS = 24.0  # t = TS[i] plays at frame i, so the animation lasts (len(TS) - 1) / FPS seconds


def write_gltf(path, B, F, nodes, form):
    """Base mesh + targets (mesh_j - mesh_0); weight animation with LINEAR keys at KEYS.

    form lagrange: meshes = exact frames B at the nodes, weights = Lagrange (some negative).
    form bernstein: same polynomial, meshes = Bernstein control meshes, weights in [0, 1]."""
    n = len(nodes) - 1
    if form == "bernstein":
        B = np.linalg.solve(bernstein(n, nodes), B.reshape(n + 1, -1)).reshape(B.shape)
        weights = lambda ts: bernstein(n, ts)
        rule = f"w_j(t) = C({n},j) t^j (1-t)^({n}-j)"
    else:
        weights = lambda ts: lagrange(nodes, ts)
        rule = "w_j(t) = prod_{m!=j} (t - t_m)/(t_j - t_m)"
    Wall, W = weights(TS), weights(KEYS)[:, 1:].astype(np.float32)
    blobs = [F.astype(np.uint32).ravel(), B[0].astype(np.float32)]
    blobs += [(b - B[0]).astype(np.float32) for b in B[1:]]
    blobs += [(KEYS * (len(TS) - 1) / FPS).astype(np.float32), W.ravel()]
    views, acc, off = [], [], 0
    for i, b in enumerate(blobs):
        views.append(dict(buffer=0, byteOffset=off, byteLength=b.nbytes))
        off += b.nbytes
        a = dict(bufferView=i, componentType=5125 if i == 0 else 5126)
        if b.ndim == 2:
            a.update(
                count=len(b), type="VEC3", min=b.min(0).tolist(), max=b.max(0).tolist()
            )
        else:
            a.update(count=b.size, type="SCALAR")
        if i == len(blobs) - 2:
            a.update(min=[float(b.min())], max=[float(b.max())])
        acc.append(a)
    nt = len(B) - 1
    gl = dict(
        asset=dict(version="2.0", generator="rigid/exp_blendshape.py"),
        scene=0,
        scenes=[dict(nodes=[0])],
        nodes=[dict(mesh=0, name="morph")],
        meshes=[
            dict(
                primitives=[
                    dict(
                        attributes=dict(POSITION=1),
                        indices=0,
                        mode=4,
                        targets=[dict(POSITION=2 + j) for j in range(nt)],
                    )
                ],
                weights=[0.0] * nt,
                extras=dict(targetNames=[f"node{j + 1}" for j in range(nt)]),
            )
        ],
        animations=[
            dict(
                name="morph",
                samplers=[
                    dict(input=nt + 2, output=nt + 3, interpolation="LINEAR")
                ],
                channels=[dict(sampler=0, target=dict(node=0, path="weights"))],
            )
        ],
        buffers=[dict(uri=os.path.basename(path)[:-5] + ".bin", byteLength=off)],
        bufferViews=views,
        accessors=acc,
    )
    with open(path[:-5] + ".bin", "wb") as fh:
        for b in blobs:
            fh.write(b.tobytes())
    with open(path, "w") as fh:
        json.dump(gl, fh)
    with open(path[:-5] + "_weights.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t"] + [f"w{j}" for j in range(len(nodes))])
        w.writerows([[round(t, 4)] + list(r) for t, r in zip(TS, Wall)])
    with open(path[:-5] + "_nodes.json", "w") as fh:
        json.dump(
            dict(
                form=form,
                nodes=nodes.tolist(),
                weights=rule + "; glTF target j = mesh_j - mesh_0",
            ),
            fh,
        )


def export_and_check(cases, need):
    """glTF per case at its Chebyshev k for < 1e-3; Blender (background) plays it back at 5 t values."""
    gdir = f"{OUT}/gltf"
    os.makedirs(gdir, exist_ok=True)
    spec = []
    for name, V, F, m in cases:
        k = int(need[name])
        nodes = cheb_nodes(k)
        ex = Exact(m)
        ts = np.array(
            [0.13, 0.1305, 0.37, 0.3705, 0.5, 0.5005, 0.71, 0.7105, 0.94, 0.9405]
        )  # 101-grid times and midpoints between glTF keys
        poly = np.einsum("tk,knd->tnd", lagrange(nodes, ts), ex(nodes))
        np.savez(
            f"{gdir}/{name}_exact.npz",
            ts=ts,
            frames=ex(ts),
            poly=poly,
            diag=diag(V),
            w_bernstein=bernstein(k - 1, ts),
            w_lagrange=lagrange(nodes, ts),
        )
        for form in ("bernstein", "lagrange"):
            write_gltf(f"{gdir}/{name}_{form}.gltf", ex(nodes), F, nodes, form)
            spec.append(
                dict(
                    case=f"{name}_{form}",
                    k=k,
                    gltf=os.path.abspath(f"{gdir}/{name}_{form}.gltf"),
                    exact=os.path.abspath(f"{gdir}/{name}_exact.npz"),
                )
            )
    json.dump(spec, open(f"{gdir}/spec.json", "w"))
    out = subprocess.run(
        [
            "blender",
            "-b",
            "--factory-startup",
            "--python",
            "check_blendshape_blender.py",
            "--",
            os.path.abspath(f"{gdir}/spec.json"),
            os.path.abspath(f"{OUT}/blender_check.csv"),
        ],
        capture_output=True,
        text=True,
    )
    print(out.stdout[-3000:], out.stderr[-2000:])


def read(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def plot():
    """Error vs k (median and range over the real pairs) and bound-vs-measured scatter."""
    import matplotlib.pyplot as plt
    from figures import INK, PAL, save, setup

    setup()
    rows, brows = read(f"{OUT}/errors.csv"), read(f"{OUT}/bound.csv")
    real = sorted({r["case"] for r in rows} - set(SYN))
    style = dict(
        chebyshev=(PAL[0], "o", "Chebyshev (ours)"),
        piecewise_linear=(PAL[1], "s", "piecewise linear"),
        pca=(PAL[2], "^", "PCA, stored frames"),
        pca_midpoints=(PAL[3], "v", "PCA, between frames"),
    )
    grid = lambda key, rs, cs: np.array(
        [
            [float(r[key]) for r in rs if r["case"] == c and int(r["k"]) in KS]
            for c in cs
        ]
    )
    fig, ax = plt.subplots(figsize=(3.0, 2.4))
    for mn, (c, mk, lab) in style.items():
        Y = np.maximum(
            grid("max_err", [r for r in rows if r["method"] == mn], real), 1e-16
        )
        ax.fill_between(KS, Y.min(0), Y.max(0), color=c, alpha=0.15, lw=0)
        ax.plot(KS, np.median(Y, 0), color=c, marker=mk, ms=4, label=lab)
    ax.plot(
        KS,
        np.median(grid("bound_sharp", brows, real), 0),
        color=INK,
        ls="--",
        lw=1.2,
        label="bound (ours, median)",
    )
    ax.axhline(TOL, color="#999999", lw=0.8, ls=":")
    ax.set(
        yscale="log",
        ylim=(1e-13, 1),
        xticks=KS,
        xlabel="stored meshes $k$",
        ylabel="max vertex error / diagonal",
    )
    ax.legend(fontsize=7, loc="lower left", frameon=False)
    save(fig, "blendshape_error_vs_k")

    sw = read(f"{OUT}/twist_sweep.csv")
    fig, ax = plt.subplots(figsize=(2.1, 2.4))
    groups = [
        ("real pairs", PAL[0], "o", [r for r in brows if r["case"] in real]),
        ("synthetic", PAL[1], "s", [r for r in brows if r["case"] in SYN]),
        ("twist sweep", PAL[2], "^", sw),
    ]
    for lab, c, mk, rs in groups:
        rs = [r for r in rs if r["measured"] and float(r["measured"]) > 1e-12]
        ax.scatter(
            [float(r["measured"]) for r in rs],
            [float(r["bound_sharp"]) for r in rs],
            s=10,
            marker=mk,
            color=c,
            label=lab,
            lw=0,
            alpha=0.8,
        )
    lim = (1e-12, 3)
    ax.plot(lim, lim, color=INK, lw=0.8, label="$y = x$")
    ax.set(
        xscale="log",
        yscale="log",
        xlim=lim,
        ylim=lim,
        xlabel="measured error",
        ylabel="sharp bound",
        aspect="equal",
    )
    ax.legend(fontsize=7, loc="lower right", frameon=False)
    save(fig, "bound_vs_measured")


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, brows, need, keep = [], [], [], []
    for name, V, F, m in itertools.chain(synthetic(), real()):
        r, b, n = run_case(name, V, F, m)
        rows += r
        brows += b
        need.append(n)
        if name in ("twist270", "horse03"):
            keep.append((name, V, F, m))
        print(name, n, flush=True)
    write_csv(f"{OUT}/errors.csv", rows)
    write_csv(f"{OUT}/bound.csv", brows)
    write_csv(f"{OUT}/k_needed.csv", need)

    sweep = []  # bound and error against theta_max on the bar
    V, F = shapes.bar(L, 1.0, n_len=40, n_side=4)
    for deg in (45, 90, 135, 180, 270, 360, 450, 540, 720):
        _, b, _ = run_case(
            f"twist{deg}",
            V,
            F,
            Morph(V, shapes.twist(V, np.radians(deg), L), F, lift=True),
            full=False,
        )
        sweep += [x for x in b if x["k"] in KS]
    write_csv(f"{OUT}/twist_sweep.csv", sweep)

    mesh = []  # same morph, finer meshes
    for sub in (0, 1, 2):
        (Vs, Us), Fs = shapes.subdivide_pair(
            [V, shapes.twist(V, 1.5 * np.pi, L)], F, sub
        )
        r, b, n = run_case(
            f"twist270_sub{sub}", Vs, Fs, Morph(Vs, Us, Fs, lift=True), full=False
        )
        mesh += [
            dict(x, bound_sharp=y["bound_sharp"])
            for x in r
            for y in b
            if y["k"] == x["k"]
        ]
    write_csv(f"{OUT}/mesh_size.csv", mesh)

    export_and_check(keep, {n["case"]: n["chebyshev"] for n in need})
    plot()


if __name__ == "__main__":
    plot() if sys.argv[1:] == ["plot"] else main()
