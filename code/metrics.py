"""Distortion, symmetry, smoothness and shape-deviation metrics."""

import numpy as np


def edges(F):
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    return np.unique(E, axis=0)


def diag(V):
    return float(np.linalg.norm(V.max(0) - V.min(0)))


def edge_error(P, V, U, E, t):
    """Mean |l(P) - l*(t)| / l*(t), l* blending source and target edge lengths."""
    ln = lambda X: np.linalg.norm(X[E[:, 1]] - X[E[:, 0]], axis=1)
    ref = (1 - t) * ln(V) + t * ln(U)
    return float(np.mean(np.abs(ln(P) - ref) / ref))


def area(P, F):
    return (
        0.5
        * np.linalg.norm(
            np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]), axis=1
        ).sum()
    )


def volume(P, F):
    return np.einsum("ij,ij->i", P[F[:, 0]], np.cross(P[F[:, 1]], P[F[:, 2]])).sum() / 6


def arap_energy(P, V, E):
    """Uniform-weight ARAP energy of P w.r.t. V with best per-vertex rotations, / sum |e_V|^2."""
    eV = V[E[:, 1]] - V[E[:, 0]]
    eP = P[E[:, 1]] - P[E[:, 0]]
    C = np.zeros((len(V), 3, 3))
    outer = eV[:, :, None] * eP[:, None, :]
    np.add.at(C, E[:, 0], outer)
    np.add.at(C, E[:, 1], outer)
    U, _, Wt = np.linalg.svd(C)
    d = np.sign(np.linalg.det(np.swapaxes(Wt, 1, 2) @ np.swapaxes(U, 1, 2)))
    U[:, :, 2] *= d[:, None]
    R = np.swapaxes(Wt, 1, 2) @ np.swapaxes(U, 1, 2)  # R_i eV ~ eP
    err = sum(
        np.sum((eP - np.einsum("nij,nj->ni", R[E[:, s]], eV)) ** 2) for s in (0, 1)
    )
    return float(err / (2 * np.sum(eV**2)))


def kabsch(P, Q):
    """P rigidly aligned to Q."""
    p, q = P.mean(0), Q.mean(0)
    U, _, Wt = np.linalg.svd((P - p).T @ (Q - q))
    d = np.sign(np.linalg.det(U @ Wt))
    R = U @ np.diag([1, 1, d]) @ Wt
    return (P - p) @ R + q


def rms_dev(P, Q, align=False):
    if align:
        P = kabsch(P, Q)
    return float(np.sqrt(np.mean(np.sum((P - Q) ** 2, axis=1))))


def max_dev(P, Q):
    return float(np.linalg.norm(P - Q, axis=1).max())


def rms_accel(frames, ts):
    """RMS vertex acceleration over uniformly spaced frames (units of frames' length / t^2)."""
    h = ts[1] - ts[0]
    a = (frames[2:] - 2 * frames[1:-1] + frames[:-2]) / h**2
    return float(np.sqrt(np.mean(np.sum(a**2, axis=2))))


def flipped(P, Q, F):
    """Faces of P whose normal points away from the same face of reference Q."""
    n = lambda X: np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
    return int(np.sum(np.einsum("ij,ij->i", n(P), n(Q)) < 0))


def row(P, V, U, F, E, t):
    """Standard per-frame metrics."""
    return dict(
        edge_err=edge_error(P, V, U, E, t),
        area_ratio=area(P, F) / area(V, F),
        vol_ratio=volume(P, F) / volume(V, F),
        arap=arap_energy(P, V, E),
    )


def write_csv(path, rows):
    import csv
    import os

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)


def evaluate(
    methods,
    V,
    U,
    F,
    out,
    ideal=None,
    ts=np.linspace(0, 1, 21),
    save_ts=(0, 0.25, 0.5, 0.75, 1),
    extra=None,
):
    """Run methods over ts; write <out>/metrics.csv (per t), summary.csv (per method), OBJ frames."""
    import os

    from shapes import save_obj

    os.makedirs(out, exist_ok=True)
    E, dg, rows, summary = edges(F), diag(V), [], []
    for name, m in methods.items():
        frames = np.array([m(t) for t in ts])
        mine = []
        for t, P in zip(ts, frames):
            r = dict(method=name, t=round(float(t), 4), **row(P, V, U, F, E, t))
            if ideal is not None:
                Q = ideal(t)
                r.update(
                    dev_ideal=rms_dev(P, Q) / dg,
                    dev_ideal_aligned=rms_dev(P, Q, align=True) / dg,
                    flipped=flipped(P, Q, F),
                )
            if extra:
                r.update(extra(P, t))
            mine.append(r)
        s = dict(method=name, rms_accel=rms_accel(frames / dg, ts))
        mid = min(mine, key=lambda r: abs(r["t"] - 0.5))
        for k in mine[0]:
            if k in ("method", "t"):
                continue
            v = np.array([r[k] for r in mine], float)
            s[k + "_mid"] = mid[k]
            s[k + "_worst"] = float(
                v[np.argmax(np.abs(v - 1))] if "ratio" in k else v.max()
            )
        summary.append(s)
        rows += mine
        for t in save_ts:
            k = int(np.argmin(np.abs(ts - t)))
            save_obj(f"{out}/{name}_t{t:.2f}.obj", frames[k], F)
    write_csv(f"{out}/metrics.csv", rows)
    write_csv(f"{out}/summary.csv", summary)
    return summary
