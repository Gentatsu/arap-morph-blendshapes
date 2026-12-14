"""Rigid surface morphing with normal equations: H V(t) = G(t), aux vertices Schur-eliminated.

Row vectors; tet T = triangle + Liu's 4th vertex; V*_T = (D V_T)^{-1} D, A_T = V*_T U_T.
E = sum w_T ||V*_T V_T(t) - A_T(t)||_F^2 => H = sum w_T V*_T^T V*_T, G(t) = sum w_T V*_T^T A_T(t).
"""

import time
from collections import deque

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph  # noqa: F401  (makes sp.csgraph available)
import scipy.sparse.linalg as spla
from scipy.spatial.transform import Rotation

try:  # CHOLMOD if installed (needs SuiteSparse); SuperLU otherwise
    from sksparse.cholmod import cholesky as _cholmod
except ImportError:
    _cholmod = None

D_EDGE = np.array([[1.0, 0, 0, -1], [0, 1, 0, -1], [0, 0, 1, -1]])


def fourth_vertex(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(b - a, c - b)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return (a + b + c) / 3 + n / np.sqrt(np.maximum(ln, 1e-300))


def tets(V, F):
    """(M,4,3) tet vertex matrices V_T."""
    return np.concatenate([V[F], fourth_vertex(V, F)[:, None]], axis=1)


def vstar(VT):
    """(M,3,4) V*_T = (D V_T)^{-1} D."""
    return np.linalg.solve(D_EDGE @ VT, np.broadcast_to(D_EDGE, (len(VT), 3, 4)))


def areas(V, F):
    return 0.5 * np.linalg.norm(
        np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1
    )


def polar(A):
    """Rotation vectors and S of A^T = R S with det R = +1 (A in row convention)."""
    M = np.swapaxes(A, 1, 2)  # column convention: e_u = M e_v
    U, s, Wt = np.linalg.svd(M)
    neg = (
        np.linalg.det(U @ Wt) < 0
    )  # reflection: flip the weakest axis, S keeps the sign
    U[neg, :, 2] *= -1
    s[neg, 2] *= -1
    R = U @ Wt
    S = np.swapaxes(Wt, 1, 2) @ (s[:, :, None] * Wt)
    return Rotation.from_matrix(R).as_rotvec(), S


def face_adjacency(F):
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    fid = np.tile(np.arange(len(F)), 3)
    order = np.lexsort((E[:, 1], E[:, 0]))
    E, fid = E[order], fid[order]
    same = np.all(E[1:] == E[:-1], axis=1)
    i, j = fid[:-1][same], fid[1:][same]
    adj = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(len(F), len(F))).tocsr()
    return (adj + adj.T).tocsr()


def lift_rotations(rv, F, root=0, root_hint=None, adj=None):
    """BFS from `root`: each face takes the 2*pi-equivalent rotation vector nearest its parent's (adj: element adjacency)."""
    adj = face_adjacency(F) if adj is None else adj
    out = rv.copy()
    seen = np.zeros(len(rv), bool)

    def nearest(r, ref):
        ang = np.linalg.norm(r)
        if ang > 1e-6:
            axis = r / ang
        elif (
            np.linalg.norm(ref) > 1e-6
        ):  # ~identity: axis is noise, borrow the parent's
            axis = ref / np.linalg.norm(ref)
        else:
            return r
        cands = r[None] + 2 * np.pi * np.arange(-3, 4)[:, None] * axis[None]
        return cands[np.argmin(np.linalg.norm(cands - ref, axis=1))]

    for start in [root] + list(range(len(rv))):  # one BFS per connected component
        if seen[start]:
            continue
        if root_hint is not None and start == root:
            out[root] = nearest(rv[root], np.asarray(root_hint, float))
        seen[start] = True
        q = deque([start])
        while q:
            f = q.popleft()
            for g in adj.indices[adj.indptr[f] : adj.indptr[f + 1]]:
                if not seen[g]:
                    out[g] = nearest(rv[g], out[f])
                    seen[g] = True
                    q.append(g)
    return out


def lift_acap(rv, F, root=0, root_hint=None, adj=None, eps1=1e-6, eps2=1e-3):
    """ACAP lifting (Gao et al. 2021, Eqs. 4-6) over element adjacency: axis signs o, then 2*pi offsets t.

    Eq. 4 (max sum o_i o_j s_ij) starts from their BFS initialisation and is improved by single sign flips;
    Eq. 6 (integer least squares) uses greedy rounding of the relaxed solution, as CoMISo does."""
    adj = face_adjacency(F) if adj is None else adj
    n = len(rv)
    th = np.linalg.norm(rv, axis=1)
    w = np.where(th[:, None] > 0, rv / np.maximum(th, 1e-300)[:, None], [1.0, 0, 0])
    A = sp.triu(adj, 1).tocoo()
    i, j = A.row, A.col
    dot = np.einsum("ij,ij->i", w[i], w[j])
    s = np.where(
        (np.abs(dot) <= eps1) | (th[i] < eps2) | (th[j] < eps2), 0.0, np.sign(dot)
    )
    S = sp.coo_matrix((np.r_[s, s], (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
    o, t = np.ones(n), np.zeros(n)
    if root_hint is not None:  # root takes the 2*pi-equivalent nearest the hint
        k = np.arange(-3, 4)[:, None]
        cands = rv[root] + 2 * np.pi * k * w[root]
        r = cands[np.argmin(np.linalg.norm(cands - root_hint, axis=1))]
        o[root] = 1.0 if r @ w[root] >= 0 else -1.0
        t[root] = np.round((r @ (o[root] * w[root]) - o[root] * th[root]) / (2 * np.pi))
    ncomp, comp = sp.csgraph.connected_components(adj, directed=False)
    roots = [root] + [
        int(np.flatnonzero(comp == c)[0]) for c in range(ncomp) if c != comp[root]
    ]
    fixed = np.zeros(n, bool)
    fixed[roots] = True
    q = deque(roots)
    while q:
        f = q.popleft()
        for g in adj.indices[adj.indptr[f] : adj.indptr[f + 1]]:
            if not fixed[g]:
                lo, hi = S.indptr[g], S.indptr[g + 1]
                nb = S.indices[lo:hi]
                o[g] = -1.0 if np.sum(S.data[lo:hi] * o[nb] * fixed[nb]) < 0 else 1.0
                fixed[g] = True
                q.append(g)
    fixed[:] = False
    fixed[roots] = True
    while True:
        bad = np.flatnonzero((o * (S @ o) < 0) & ~fixed)
        if not len(bad):
            break
        for g in bad:
            lo, hi = S.indptr[g], S.indptr[g + 1]
            if o[g] * (S.data[lo:hi] @ o[S.indices[lo:hi]]) < 0:
                o[g] = -o[g]
    a = o * th
    L = sp.csgraph.laplacian(adj.astype(float)).tocsr()
    b = -(L @ a) / (2 * np.pi)
    while not fixed.all():
        fr = np.flatnonzero(~fixed)
        x = np.atleast_1d(
            spla.spsolve(L[fr][:, fr].tocsc(), b[fr] - L[fr][:, fixed] @ t[fixed])
        )
        dist = np.abs(x - np.round(x))
        pick = dist <= max(0.05, np.sort(dist)[len(dist) // 10])
        t[fr[pick]] = np.round(x[pick])
        fixed[fr[pick]] = True
    return ((a + 2 * np.pi * t) * o)[:, None] * w


def interp_A(rv, S, t):
    """A(t) with A(t)^T = exp(t [rv]) ((1-t) I + t S)."""
    R = Rotation.from_rotvec(t * rv).as_matrix()
    return np.swapaxes(R @ ((1 - t) * np.eye(3) + t * S), 1, 2)


class Morph:
    """Morph V -> U; options: weights area|uniform, translation fixed|liu, symmetric, lift, reduce."""

    def __init__(
        self,
        V,
        U,
        F,
        weights="area",
        translation="fixed",
        fixed=0,
        symmetric=False,
        lift=False,
        root=0,
        root_hint=None,
        beta=None,
        reduce=True,
    ):
        t0 = time.perf_counter()
        self.V, self.U, self.F = V, U, F
        self.N, self.M = len(V), len(F)
        self.translation, self.fixed = translation, fixed
        if beta is None:  # 1 / (scene bbox diagonal)^2, scene = source and target
            P = np.vstack([V, U])
            beta = 1.0 / np.sum((P.max(0) - P.min(0)) ** 2)
        self.beta = beta

        terms = []  # per direction: [weights, V*, rotation vectors, S, time map]
        dirs = [(V, U, lambda t: t)] + ([(U, V, lambda t: 1 - t)] if symmetric else [])
        for src, dst, tmap in dirs:
            Vs = vstar(tets(src, F))
            rv, S = polar(Vs @ tets(dst, F))
            w = areas(src, F) if weights == "area" else np.ones(self.M)
            terms.append([w, Vs, rv, S, tmap])
        if lift:  # True or "bfs": breadth-first lifting; "acap": lift_acap
            fn = lift_acap if lift == "acap" else lift_rotations
            terms[0][2] = fn(terms[0][2], F, root, root_hint)
            if (
                symmetric
            ):  # backward rotation is R^T: lift it to minus the forward branch
                terms[1][2] = fn(terms[1][2], F, root, -terms[0][2][root])
        self.terms = terms

        K = sum(w[:, None, None] * np.swapaxes(Vs, 1, 2) @ Vs for w, Vs, *_ in terms)
        Gops = [
            w[:, None, None] * np.swapaxes(Vs, 1, 2) for w, Vs, *_ in terms
        ]  # G_T = Gop A_T
        wt = sum(w for w, *_ in terms)
        tau = np.array([1 / 3, 1 / 3, 1 / 3, 0.0])  # triangle centroid
        if translation == "liu":
            K = K + (beta * wt)[:, None, None] * np.outer(tau, tau)[None]
        if (
            translation == "liu2011"
        ):  # Liu et al. 2011, Eq. 11: affine-map translation y_T -> t y_T
            assert not symmetric
            w0, Vs0 = terms[0][0], terms[0][1]
            PT, QT = tets(V, F), tets(U, F)
            wy = 0.25 - np.einsum(
                "mi,mij->mj", PT.mean(1), Vs0
            )  # y*_T(X) = wy Pi_T X; origin-dependent
            yT = QT.mean(1) - np.einsum("mi,mij->mj", PT.mean(1), Vs0 @ QT)
            K = K + (beta * w0)[:, None, None] * wy[:, :, None] * wy[:, None, :]
            gy = (
                (beta * w0)[:, None, None] * wy[:, :, None] * yT[:, None, :]
            )  # (M,4,3), times t
        rows = np.c_[F, self.N + np.arange(self.M)]
        n = self.N + self.M
        if reduce:  # Schur complement of the diagonal aux block, tet by tet
            d, k = K[:, 3, 3], K[:, :3, 3]
            K = K[:, :3, :3] - k[:, :, None] * k[:, None, :] / d[:, None, None]
            Gops = [g[:, :3] - (k / d[:, None])[:, :, None] * g[:, 3:4] for g in Gops]
            if translation == "liu2011":
                gy = gy[:, :3] - (k / d[:, None])[:, :, None] * gy[:, 3:4]
            rows, n = F, self.N
        r = K.shape[1]
        self.n = n
        self.H = sp.csc_matrix(
            (K.ravel(), (np.repeat(rows, r, 1).ravel(), np.tile(rows, (1, r)).ravel())),
            shape=(n, n),
        )
        cols = np.broadcast_to(
            3 * np.arange(self.M)[:, None, None] + np.arange(3), (self.M, r, 3)
        )
        Ri = np.repeat(rows, 3, 1).ravel()
        self.W = sp.hstack(
            [
                sp.csr_matrix((g.ravel(), (Ri, cols.ravel())), shape=(n, 3 * self.M))
                for g in Gops
            ]
        ).tocsr()  # G(t) = W @ stack_T A_T(t)
        if translation == "liu":
            Tm = sp.csr_matrix(
                (
                    np.repeat(beta * wt / 3, 3),
                    (F.ravel(), np.repeat(np.arange(self.M), 3)),
                ),
                shape=(n, self.M),
            )
            self.Gc0, self.Gc1 = Tm @ V[F].mean(1), Tm @ U[F].mean(1)
            self.free = np.arange(n)
        elif translation == "liu2011":
            self.Gy = np.zeros((n, 3))
            np.add.at(self.Gy, rows.ravel(), gy.reshape(-1, 3))
            self.free = np.arange(n)
        else:
            self.free = np.setdiff1d(np.arange(n), [fixed])
            self.Hfc = self.H[self.free][:, [fixed]]
        Hff = self.H[self.free][:, self.free].tocsc()
        self.t_assemble = time.perf_counter() - t0
        t1 = time.perf_counter()
        if _cholmod is not None:
            self.factor = _cholmod(Hff)
            self.solve = self.factor
        else:  # symmetric ordering, no pivoting: SuperLU acts as LDL^T on this SPD matrix
            self.factor = spla.splu(
                Hff,
                permc_spec="MMD_AT_PLUS_A",
                diag_pivot_thresh=0.0,
                options=dict(SymmetricMode=True),
            )
            self.solve = self.factor.solve
        self.t_factor = time.perf_counter() - t1
        self.t_prefactor = time.perf_counter() - t0

    def A_stack(self, t):
        return np.concatenate(
            [interp_A(rv, S, tm(t)).reshape(-1, 3) for _, _, rv, S, tm in self.terms]
        )

    def __call__(self, t):
        G = self.W @ self.A_stack(t)
        X = np.empty((self.n, 3))
        if self.translation == "liu":
            X[:] = self.solve(G + (1 - t) * self.Gc0 + t * self.Gc1)
        elif self.translation == "liu2011":
            X[:] = self.solve(G + t * self.Gy)
        else:
            L = (1 - t) * self.V[self.fixed] + t * self.U[self.fixed]
            X[self.free] = self.solve(G[self.free] - self.Hfc @ L[None])
            X[self.fixed] = L
        return X[: self.N]

    def solve_lagrange(self, t):
        """Fixed vertex via the KKT system [H C^T; C 0][V; lam] = [G; L] (reference)."""
        C = sp.csr_matrix(([1.0], ([0], [self.fixed])), shape=(1, self.n))
        KKT = sp.bmat([[self.H, C.T], [C, None]]).tocsc()
        L = (1 - t) * self.V[self.fixed] + t * self.U[self.fixed]
        return spla.spsolve(KKT, np.vstack([self.W @ self.A_stack(t), L[None]]))[
            : self.N
        ]
