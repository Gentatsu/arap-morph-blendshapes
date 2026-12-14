"""No-inversion certificate for compiled rigs V(t) = sum_j b_j^n(t) P_j, t in [0, 1].

A triangle's signed area (2D) or a tet's signed volume is a polynomial of degree 2n or 3n in t. Its
Bernstein coefficients bound it (convex hull property): all > 0 proves it never inverts; a negative
value at a de Casteljau split point is a witness t*. Ambiguous pieces are halved up to `depth` times.
"""

from math import comb

import numpy as np

CERTIFIED, INCONCLUSIVE, INVERTED = 1, 0, -1


def bernstein(n, ts):
    """(len(ts), n+1) Bernstein basis of degree n."""
    ts = np.asarray(ts, float)
    return np.stack([comb(n, j) * ts**j * (1 - ts) ** (n - j) for j in range(n + 1)], 1)


def to_bernstein(nodes, frames):
    """Control meshes of the degree-(k-1) polynomial through k frames (k, N, d) at the times `nodes`."""
    k = len(nodes)
    B = np.linalg.solve(bernstein(k - 1, nodes), frames.reshape(k, -1))
    return B.reshape(frames.shape)


def bern_mul(p, q):
    """Product of Bernstein polynomials, coefficients on the last axis: degrees m, n -> m + n."""
    m, n = p.shape[-1] - 1, q.shape[-1] - 1
    out = np.zeros(np.broadcast_shapes(p.shape[:-1], q.shape[:-1]) + (m + n + 1,))
    for i in range(m + 1):
        out[..., i : i + n + 1] += (comb(m, i) * p[..., i : i + 1]) * (
            np.array([comb(n, j) for j in range(n + 1)]) * q
        )
    return out / np.array([comb(m + n, k) for k in range(m + n + 1)])


def edge_polys(P, E):
    """(M, d, n+1) Bernstein coefficients of the edge vectors x_i - x_0 of elements E."""
    C = np.moveaxis(P, 0, -1)  # (N, d, n+1)
    return [C[E[:, i]] - C[E[:, 0]] for i in range(1, E.shape[1])]


def area_poly(P, F):
    """Twice the signed area of 2D triangles F: (M, 2n+1)."""
    a, b = edge_polys(P[..., :2], F)
    return bern_mul(a[:, 0], b[:, 1]) - bern_mul(a[:, 1], b[:, 0])


def cross_poly(a, b):
    """Cross product of (M, 3, m+1) and (M, 3, n+1) polynomial vectors."""
    return np.stack(
        [
            bern_mul(a[:, i], b[:, j]) - bern_mul(a[:, j], b[:, i])
            for i, j in ((1, 2), (2, 0), (0, 1))
        ],
        1,
    )


def volume_poly(P, T):
    """Six times the signed volume of tets T: (M, 3n+1)."""
    a, b, c = edge_polys(P, T)
    return np.einsum("mdk->mk", bern_mul(a, cross_poly(b, c)))


def normal_poly(P, F):
    """Unnormalised normals of 3D triangles F: (M, 3, 2n+1)."""
    return cross_poly(*edge_polys(P, F))


def split(c):
    """de Casteljau at 1/2: coefficients of the left and right halves."""
    left, right = [c[:, 0]], [c[:, -1]]
    while c.shape[1] > 1:
        c = 0.5 * (c[:, :-1] + c[:, 1:])
        left.append(c[:, 0])
        right.append(c[:, -1])
    return np.stack(left, 1), np.stack(right[::-1], 1)


def certify_poly(c, depth=12, rtol=1e-12):
    """Is c(t) > 0 on [0, 1]? Per row: status (CERTIFIED / INVERTED / INCONCLUSIVE) and a witness t* (nan if none).

    Values within rtol * max|c| of zero count as neither sign, so floating-point round-off cannot certify a
    zero crossing or invent a witness."""
    M = len(c)
    status = np.full(M, CERTIFIED)
    tstar = np.full(M, np.nan)
    tol = rtol * np.abs(c).max(1)
    idx, lo, w = np.arange(M), np.zeros(M), 1.0
    for level in range(depth + 1):
        neg = np.minimum(c[:, 0], c[:, -1]) < -tol[idx]
        if neg.any():  # endpoint value of a piece is negative: a witness
            t = np.where(c[:, 0] < -tol[idx], lo, lo + w)[neg]
            e = idx[neg]
            first = np.full(M, np.inf)
            np.minimum.at(first, e, t)
            hit = np.isfinite(first) & (status != INVERTED)
            status[hit], tstar[hit] = INVERTED, first[hit]
        open_ = (c.min(1) <= tol[idx]) & (status[idx] != INVERTED)  # not yet positive
        idx, lo, c = idx[open_], lo[open_], c[open_]
        if not len(idx):
            break
        if level == depth:
            status[idx] = INCONCLUSIVE
            break
        L, R = split(c)
        w /= 2
        idx, lo, c = np.r_[idx, idx], np.r_[lo, lo + w], np.vstack([L, R])
    return status, tstar


def oriented(c):
    """Flip each row so the polynomial is positive at t = 0 (the rest orientation)."""
    return c * np.where(c[:, :1] < 0, -1.0, 1.0)


def certify(P, E, depth=12):
    """Certificate for a compiled rig with control meshes P (n+1, N, d): 2D triangles (d = 2) or tets (E has 4 columns).

    Returns (status, tstar) per element; orientation is taken from t = 0."""
    c = volume_poly(P, E) if E.shape[1] == 4 else area_poly(P, E)
    return certify_poly(oriented(c), depth)


def normal_dot_poly(P, F, pairs=None):
    """Surface variant, polynomial in t: n_i(t) . n_j(t) for adjacent faces (pairs (K, 2), degree 4n), or
    n_i(t) . n_i(0) against the rest normal (pairs None, degree 2n)."""
    N = normal_poly(P, F)
    if pairs is None:
        return np.einsum("mdk,md->mk", N, N[:, :, 0])
    return np.einsum("mdk->mk", bern_mul(N[pairs[:, 0]], N[pairs[:, 1]]))


def sampled_min(c, ts):
    """Polynomial values at the times ts, min over ts, per row (dense-sampling baseline)."""
    return np.einsum("mk,tk->mt", c, bernstein(c.shape[1] - 1, ts)).min(1)
