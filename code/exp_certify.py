"""No-inversion certificate on compiled rigs: 2D strips, tet bars, tetrahedralised horse/camel, surface variants.

`uv run --with tetgen python exp_certify.py [plot]` -> results/certify/*.csv, figures/certify_rate.pdf.
"""

import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import shapes
from certify import (
    CERTIFIED,
    INCONCLUSIVE,
    INVERTED,
    area_poly,
    certify_poly,
    normal_dot_poly,
    oriented,
    sampled_min,
    to_bernstein,
    volume_poly,
)
from exp_blendshape import cheb_nodes
from metrics import write_csv
from morph import Morph, face_adjacency, interp_A, lift_rotations, polar, vstar
from scipy.spatial.transform import Rotation

OUT = "../results/certify"
KS = tuple(range(2, 13))
TS = np.linspace(0, 1, 101)
DEPTH = 12
L = 4.0


def strip(n_len=40, n_side=4):
    """Planar 4 x 1 rectangle, z = 0, triangulated grid."""
    xs, ys = np.meshgrid(
        np.linspace(0, L, n_len + 1), np.linspace(-0.5, 0.5, n_side + 1)
    )
    V = np.c_[xs.ravel(), ys.ravel(), np.zeros(xs.size)]
    i = (np.arange(n_len)[None] + (n_len + 1) * np.arange(n_side)[:, None]).ravel()
    return V, np.r_[
        np.c_[i, i + 1, i + n_len + 2], np.c_[i, i + n_len + 2, i + n_len + 1]
    ]


def box_tets(n_len=40, n_side=4):
    """Solid 4 x 1 x 1 bar, each cube split into 6 tets (Kuhn), positively oriented."""
    g = np.stack(
        np.meshgrid(
            np.linspace(0, L, n_len + 1),
            *[np.linspace(-0.5, 0.5, n_side + 1)] * 2,
            indexing="ij",
        ),
        -1,
    )
    V = g.reshape(-1, 3)
    idx = np.arange(len(V)).reshape(g.shape[:3])
    c = np.stack(
        [
            idx[a : a + n_len, b : b + n_side, d : d + n_side].ravel()
            for a in (0, 1)
            for b in (0, 1)
            for d in (0, 1)
        ],
        1,
    )  # corner (a,b,d) -> column 4a+2b+d
    paths = [(1, 2, 4), (1, 4, 2), (2, 1, 4), (2, 4, 1), (4, 1, 2), (4, 2, 1)]
    T = np.concatenate([c[:, [0, p[0], p[0] + p[1], 7]] for p in paths])
    return V, fix_orientation(V, T)


def fix_orientation(V, T):
    T = T.copy()
    neg = signed_vol(V, T) < 0
    T[neg, :2] = T[neg, 1::-1]
    return T


def signed_vol(X, T):
    a, b, c, d = (X[T[:, i]] for i in range(4))
    return np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a))


def tet_adjacency(T):
    Fc = np.sort(
        np.concatenate(
            [T[:, [0, 1, 2]], T[:, [0, 1, 3]], T[:, [0, 2, 3]], T[:, [1, 2, 3]]]
        ),
        1,
    )
    tid = np.tile(np.arange(len(T)), 4)
    o = np.lexsort(Fc.T[::-1])
    Fc, tid = Fc[o], tid[o]
    same = np.all(Fc[1:] == Fc[:-1], 1)
    i, j = tid[:-1][same], tid[1:][same]
    A = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(len(T),) * 2).tocsr()
    return (A + A.T).tocsr()


def assemble(V, T):
    Vs = vstar(V[T])
    w = np.abs(signed_vol(V, T)) / 6
    K = w[:, None, None] * np.swapaxes(Vs, 1, 2) @ Vs
    H = sp.csc_matrix(
        (K.ravel(), (np.repeat(T, 4, 1).ravel(), np.tile(T, (1, 4)).ravel())),
        shape=(len(V),) * 2,
    )
    return Vs, w, H


def scatter(T, G, n):
    out = np.zeros((n, 3))
    np.add.at(out, T.ravel(), G.reshape(-1, 3))
    return out


class TetMorph:
    """Volumetric version of morph.Morph: same energy on real tets (no auxiliary vertex), one fixed vertex."""

    def __init__(self, V, U, T, lift=False, fixed=0, root_hint=None):
        self.V, self.U, self.T, self.fixed = V, U, T, fixed
        self.Vs, self.w, H = assemble(V, T)
        self.rv, self.S = polar(self.Vs @ U[T])
        if lift:
            self.rv = lift_rotations(
                self.rv, T, root=0, root_hint=root_hint, adj=tet_adjacency(T)
            )
        self.free = np.setdiff1d(np.arange(len(V)), [fixed])
        self.Hfc = H[self.free][:, [fixed]]
        self.solve = spla.factorized(H[self.free][:, self.free].tocsc())

    def __call__(self, t):
        A = interp_A(self.rv, self.S, t)
        G = scatter(
            self.T, self.w[:, None, None] * np.swapaxes(self.Vs, 1, 2) @ A, len(self.V)
        )
        Lp = (1 - t) * self.V[self.fixed] + t * self.U[self.fixed]
        X = np.empty_like(self.V)
        X[self.free] = np.column_stack(
            [self.solve(c) for c in (G[self.free] - self.Hfc @ Lp[None]).T]
        )
        X[self.fixed] = Lp
        return X


def close_surface(F):
    """Drop duplicated faces and faces on non-manifold edges; return faces and boundary loops (to fan-fill)."""
    from collections import Counter

    s = np.sort(F, 1)
    _, inv, cnt = np.unique(s, axis=0, return_inverse=True, return_counts=True)
    F = F[cnt[inv] == 1]
    und = lambda F: np.sort(
        np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1
    )
    while True:
        c = Counter(map(tuple, und(F)))
        bad = np.array([c[tuple(e)] > 2 for e in und(F)]).reshape(3, -1).any(0)
        if not bad.any():
            break
        F = F[~bad]
    D = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    nxt = {}
    for a, b in D:
        if c[tuple(sorted((a, b)))] == 1:
            nxt.setdefault(a, []).append(b)
    loops = []
    while nxt:
        lp = [next(iter(nxt))]
        while True:
            b = nxt[lp[-1]].pop()
            if not nxt[lp[-1]]:
                del nxt[lp[-1]]
            if b == lp[0]:
                break
            lp.append(b)
        loops.append(lp)
    return F, loops


def tet_animal(name, poses):
    """Tetrahedralise the reference (TetGen, surface kept) and place interior nodes in each pose by
    volumetric ARAP with the surface fixed (harmonic start, 30 local/global iterations)."""
    import tetgen

    pairs = [p for p in shapes.real_pairs([name]) if p[1] in poses]
    V, F = pairs[0][2], pairs[0][4]
    F2, loops = close_surface(F)
    fill = lambda X: np.vstack([X] + [X[lp].mean(0) for lp in loops])
    fan = [
        [lp[(j + 1) % len(lp)], lp[j], len(V) + i]
        for i, lp in enumerate(loops)
        for j in range(len(lp))
    ]
    Vf = fill(V)
    out = tetgen.TetGen(Vf, np.vstack([F2, fan])).tetrahedralize(switches="pq2.0YQ")
    X0, T = out[0], fix_orientation(out[0], out[1].astype(np.int64))
    assert np.abs(X0[: len(Vf)] - Vf).max() == 0
    nb = len(Vf)
    Vs, w, H = assemble(X0, T)
    inner = np.arange(nb, len(X0))
    solve = spla.factorized(H[inner][:, inner].tocsc())
    Hib = H[inner][:, :nb]
    info = dict(
        surface_faces_dropped=len(F) - len(F2),
        holes=len(loops),
        nodes=len(X0),
        tets=len(T),
    )
    for _, k, _, U, _ in pairs:
        X = X0.copy()
        X[:nb] = fill(U)
        rhs = lambda G: np.column_stack([solve(c) for c in (G[inner] - Hib @ X[:nb]).T])
        X[inner] = rhs(np.zeros_like(X))
        for _ in range(30):
            rv, _ = polar(Vs @ X[T])
            R = np.swapaxes(
                Rotation.from_rotvec(rv).as_matrix(), 1, 2
            )  # row convention
            X[inner] = rhs(
                scatter(T, w[:, None, None] * np.swapaxes(Vs, 1, 2) @ R, len(X))
            )
        yield f"{name}{k:02d}", X0, X, T, info


def cases2d():
    V, F = strip()
    c = V.mean(0)
    th = np.radians(200)
    fixc = int(np.argmin(np.linalg.norm(V - c, axis=1)))
    yield "bend180", V, F, Morph(V, shapes.bend(V, np.pi, 0, L, L), F, lift=True)
    yield "curl360", V, F, Morph(V, shapes.bend(V, 2 * np.pi, 0, L, L), F, lift=True)
    yield (
        "limb",
        V,
        F,
        Morph(V, shapes.bend(V, np.pi / 2, 0.5 * L, 0.75 * L, L), F, lift=True),
    )
    yield (
        "rot200",
        V,
        F,
        Morph(
            V, shapes.rotate_z(V, th, c), F, lift=True, fixed=fixc, root_hint=[0, 0, th]
        ),
    )


def cases_tet():
    V, T = box_tets()
    c = V.mean(0)
    th = np.radians(200)
    fixc = int(np.argmin(np.linalg.norm(V - c, axis=1)))
    yield "bend180", V, T, TetMorph(V, shapes.bend(V, np.pi, 0, L, L), T, lift=True)
    yield "twist270", V, T, TetMorph(V, shapes.twist(V, 1.5 * np.pi, L), T, lift=True)
    yield (
        "limb",
        V,
        T,
        TetMorph(V, shapes.bend(V, np.pi / 2, 0.5 * L, 0.75 * L, L), T, lift=True),
    )
    yield (
        "rot200",
        V,
        T,
        TetMorph(
            V, shapes.rotate_z(V, th, c), T, lift=True, fixed=fixc, root_hint=[0, 0, th]
        ),
    )


POSES = range(1, 11)


def cases_animal():
    for name in ("horse", "camel"):
        for case, X0, X, T, info in tet_animal(name, POSES):
            yield case, X0, T, TetMorph(X0, X, T), info


def frames(m, ts, cache):
    return np.array([cache.setdefault(float(t), m(float(t))) for t in ts])


def run(dim, case, V, E, m, extra=None):
    """Certificate vs 101-frame sampling for each k; elements already inverted in the target are excluded."""
    cache, rows = {}, []
    end = frames(m, [0.0, 1.0], cache)
    if dim == 2:
        assert np.abs(end[:, :, 2]).max() < 1e-9
    poly = area_poly if dim == 2 else volume_poly
    a = lambda X: poly(X[None, :, :dim], E)[:, 0]
    target_bad = a(end[0]) * a(end[1]) <= 0
    sign = np.sign(a(end[0]))[~target_bad]
    exact_flip = np.min([sign * a(X)[~target_bad] for X in frames(m, TS, cache)], 0) < 0
    for k in KS:
        nodes = cheb_nodes(k)
        P = to_bernstein(nodes, frames(m, nodes, cache)[..., :dim])
        t0 = time.perf_counter()
        c = oriented(poly(P, E))
        st, ts = certify_poly(c, DEPTH)
        dt = time.perf_counter() - t0
        st, c, ts = st[~target_bad], c[~target_bad], ts[~target_bad]
        t0 = time.perf_counter()
        smp = sampled_min(c, TS) < 0
        ds = time.perf_counter() - t0
        inv = st == INVERTED
        rows.append(
            dict(
                dim=dim,
                case=case,
                k=k,
                degree=c.shape[1] - 1,
                elements=len(st),
                target_inverted=int(target_bad.sum()),
                certified=int((st == CERTIFIED).sum()),
                inverted=int(inv.sum()),
                inconclusive=int((st == INCONCLUSIVE).sum()),
                sampled_flips=int(smp.sum()),
                missed_by_sampling=int((inv & ~smp).sum()),
                exact_morph_flips=int(exact_flip.sum()),
                first_tstar=float(np.nanmin(ts)) if inv.any() else "",
                us_per_element=round(1e6 * dt / len(E), 3),
                sample101_us_per_element=round(1e6 * ds / len(st), 3),
                **(extra or {}),
            )
        )
        print(rows[-1], flush=True)
    return rows


def run_surface(case, V, F, m):
    """Normal-consistency variants on a 3D surface rig: n_i.n_j for adjacent faces, n_i(t).n_i(0)."""
    cache, rows = {}, []
    adj = sp.triu(face_adjacency(F)).tocoo()
    pairs = np.c_[adj.row, adj.col]
    for k in KS:
        nodes = cheb_nodes(k)
        P = to_bernstein(nodes, frames(m, nodes, cache))
        for variant, pr in (("adjacent", pairs), ("rest_normal", None)):
            t0 = time.perf_counter()
            c = normal_dot_poly(P, F, pr)
            ok = c[:, 0] > 1e-12 * np.abs(c).max(1)  # needs n_i . n_j > 0 at rest
            st, _ = certify_poly(c[ok], DEPTH)
            dt = time.perf_counter() - t0
            smp = sampled_min(c[ok], TS) < 0
            rows.append(
                dict(
                    case=case,
                    variant=variant,
                    k=k,
                    degree=c.shape[1] - 1,
                    tested=int(ok.sum()),
                    skipped_rest_nonpositive=int((~ok).sum()),
                    certified=int((st == CERTIFIED).sum()),
                    violated=int((st == INVERTED).sum()),
                    violated_in_target=int(
                        ((st == INVERTED) & (c[ok][:, -1] <= 0)).sum()
                    ),
                    inconclusive=int((st == INCONCLUSIVE).sum()),
                    sampled_violations=int(smp.sum()),
                    us_per_element=round(1e6 * dt / len(c), 3),
                )
            )
            print(rows[-1], flush=True)
    return rows


def main(parts):
    import os

    os.makedirs(OUT, exist_ok=True)
    if "synthetic" in parts:
        rows = []
        for case, V, F, m in cases2d():
            rows += run(2, case, V, F, m)
        for case, V, T, m in cases_tet():
            rows += run(3, case, V, T, m)
        write_csv(f"{OUT}/certify_synthetic.csv", rows)
    if "surface" in parts:
        from exp_blendshape import synthetic

        srows = []
        for case, V, F, m in synthetic():
            srows += run_surface(case, V, F, m)
        for name, k, V, U, F in shapes.real_pairs(["horse", "camel"]):
            if k in (1, 2, 3):
                srows += run_surface(f"{name}{k:02d}", V, F, Morph(V, U, F))
        write_csv(f"{OUT}/certify_surface.csv", srows)
    if "animals" in parts:
        arows = []
        for case, X0, T, m, info in cases_animal():
            arows += run(3, case, X0, T, m, info)
        write_csv(f"{OUT}/certify_animals.csv", arows)


def plot():
    import csv

    import matplotlib.pyplot as plt
    from figures import GREY, PAL, save, setup

    setup()
    read = lambda f: list(csv.DictReader(open(f"{OUT}/{f}")))
    syn, ani = read("certify_synthetic.csv"), read("certify_animals.csv")
    fig, axs = plt.subplots(1, 3, figsize=(7, 2.1))
    pct = lambda r: 100 * int(r["certified"]) / int(r["elements"])
    for ax, dim, title in ((axs[0], "2", "2D triangles"), (axs[1], "3", "tet bar")):
        for i, case in enumerate(
            dict.fromkeys(r["case"] for r in syn if r["dim"] == dim)
        ):
            rs = [r for r in syn if r["dim"] == dim and r["case"] == case]
            ax.plot(
                [int(r["k"]) for r in rs],
                [pct(r) for r in rs],
                "o-",
                ms=2.5,
                lw=1,
                color=PAL[i],
                label=case,
            )
        ax.set_title(title)
        ax.legend(fontsize=6, frameon=False, loc="lower right")
    for name, col in (("horse", PAL[0]), ("camel", PAL[1])):
        cs = sorted({r["case"] for r in ani if r["case"].startswith(name)})
        for j, case in enumerate(cs):
            rs = [r for r in ani if r["case"] == case]
            axs[2].plot(
                [int(r["k"]) for r in rs],
                [int(r["inverted"]) for r in rs],
                "-",
                lw=0.7,
                color=col,
                label=name if not j else None,
            )
    axs[2].set_title("horse / camel: inverted tets")
    axs[2].legend(fontsize=6, frameon=False, loc="upper right")
    axs[2].set_yscale("symlog", linthresh=1)
    axs[2].set_yticks([0, 1, 10], ["0", "1", "10"])
    for ax in axs:
        ax.set_xticks(range(2, 13, 2))
    for ax in axs[:2]:
        ax.set_xlabel("morph targets $k$")
        ax.axhline(100, color=GREY, lw=0.5, ls=":")
    axs[2].set_xlabel("morph targets $k$")
    axs[0].set_ylabel("elements certified (%)")
    save(fig, "certify_rate")


if __name__ == "__main__":
    args = sys.argv[1:] or ["synthetic", "surface", "animals", "plot"]
    main(args)
    if "plot" in args:
        plot()
