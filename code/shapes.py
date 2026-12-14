"""Mesh I/O, synthetic bars and midpoint subdivision."""

import numpy as np


def load_obj(path):
    V, F = [], []
    with open(path) as fh:
        for line in fh:
            if line.startswith("v "):
                V.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                F.append([int(w.split("/")[0]) - 1 for w in line.split()[1:4]])
    return np.array(V), np.array(F, dtype=np.int64)


def save_obj(path, V, F):
    with open(path, "w") as fh:
        np.savetxt(fh, V, fmt="v %.6f %.6f %.6f")
        np.savetxt(fh, F + 1, fmt="f %d %d %d")


def bar(length=4.0, width=1.0, n_len=40, n_side=4, x_breaks=None):
    """Closed square tube along x, centred on the x axis, with fan caps.

    x_breaks: optional sorted ring positions (overrides uniform n_len spacing)."""
    xs = np.linspace(0, length, n_len + 1) if x_breaks is None else np.asarray(x_breaks)
    h = width / 2
    s = np.linspace(-h, h, n_side + 1)[:-1]
    ring = np.concatenate(
        [
            np.c_[s, -h + 0 * s],
            np.c_[h + 0 * s, s],
            np.c_[-s, h + 0 * s],
            np.c_[-h + 0 * s, -s],
        ]
    )  # (K,2) y,z
    K = len(ring)
    V = np.concatenate([np.c_[np.full(K, x), ring] for x in xs])
    F = []
    for r in range(len(xs) - 1):
        for k in range(K):
            a, b = r * K + k, r * K + (k + 1) % K
            c, d = a + K, b + K
            F += [[a, b, d], [a, d, c]]
    c0, c1 = len(V), len(V) + 1
    V = np.vstack([V, [xs[0], 0, 0], [xs[-1], 0, 0]])
    last = (len(xs) - 1) * K
    for k in range(K):
        F.append([c0, (k + 1) % K, k])
        F.append([c1, last + k, last + (k + 1) % K])
    return V, np.array(F, dtype=np.int64)


def bend(V, theta, s0, s1, length):
    """Bend a bar (axis x) in the x-y plane; bend angle ramps from 0 at s0 to theta at s1."""
    s, y, z = V[:, 0], V[:, 1], V[:, 2]
    if theta == 0:
        return V.copy()
    k = theta / (s1 - s0)  # curvature in the bent part
    phi = theta * np.clip((s - s0) / (s1 - s0), 0, 1)
    # centre line: straight to s0, arc of radius 1/k, straight after s1
    sa = np.clip(s, None, s0)
    cx = sa + np.sin(phi) / k
    cy = (1 - np.cos(phi)) / k
    after = np.clip(s - s1, 0, None)
    cx += after * np.cos(phi)
    cy += after * np.sin(phi)
    return np.c_[cx - y * np.sin(phi), cy + y * np.cos(phi), z]


def twist(V, theta, length):
    """Twist about the x axis, angle growing linearly to theta at x=length."""
    a = theta * V[:, 0] / length
    c, s = np.cos(a), np.sin(a)
    return np.c_[V[:, 0], c * V[:, 1] - s * V[:, 2], s * V[:, 1] + c * V[:, 2]]


def rotate_z(V, theta, centre):
    c, s = np.cos(theta), np.sin(theta)
    P = V - centre
    return np.c_[c * P[:, 0] - s * P[:, 1], s * P[:, 0] + c * P[:, 1], P[:, 2]] + centre


DATA = "../data/sumner/x"
REAL = {  # class: (reference, pose pattern, poses); Sumner & Popovic 2004
    "horse": ("horse-poses/horse-reference.pose", "horse-poses/horse-{:02d}.obj", 10),
    "camel": ("camel-poses/camel-reference.obj", "camel-poses/camel-{:02d}.obj", 10),
    "cat": ("cat-poses/cat-reference.obj", "cat-poses/cat-{:02d}.obj", 9),
    "lion": ("lion-poses/lion-reference.obj", "lion-poses/lion-{:02d}.obj", 9),
    "flamingo": (
        "flamingo-poses/flam-reference.obj",
        "flamingo-poses/flam-{:02d}.obj",
        10,
    ),
    "elephant": (
        "elephant-poses/elephant-reference.obj",
        "elephant-poses/elephant-{:02d}.obj",
        10,
    ),
}


def real_pairs(classes=REAL):
    """Yield (class, pose, V, U, F): reference -> pose, shared connectivity."""
    for name in classes:
        ref, pose, n = REAL[name]
        V, F = load_obj(f"{DATA}/{ref}")
        used = np.unique(F)  # the flamingo has 513 unreferenced vertices
        F0, F = F, np.searchsorted(used, F)
        for k in range(1, n + 1):
            U, F2 = load_obj(f"{DATA}/{pose.format(k)}")
            assert (F0 == F2).all()
            yield name, k, V[used], U[used], F


def subdivide(V, F):
    """1-to-4 midpoint subdivision. Original vertices keep their indices."""
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    uE, inv = np.unique(E, axis=0, return_inverse=True)
    m = len(F)
    mid = len(V) + inv.reshape(3, m).T  # midpoints of edges 01,12,20
    a, b, c = F.T
    ab, bc, ca = mid.T
    F2 = np.concatenate(
        [np.c_[a, ab, ca], np.c_[ab, b, bc], np.c_[ca, bc, c], np.c_[ab, bc, ca]]
    )
    return uE, F2


def subdivide_pair(Vs, F, n=1):
    """Subdivide several meshes sharing connectivity F n times; returns (list of V, F)."""
    Vs = list(Vs)
    for _ in range(n):
        uE, F2 = subdivide(Vs[0], F)
        Vs = [np.vstack([V, 0.5 * (V[uE[:, 0]] + V[uE[:, 1]])]) for V in Vs]
        F = F2
    return Vs, F
