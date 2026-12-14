"""Certificate checks. Run: uv run --project code python tests/test_certify.py"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from certify import CERTIFIED, INVERTED, bern_mul, bernstein, certify, certify_poly, sampled_min, to_bernstein

TRI = np.array([[0, 1, 2]])
TET = np.array([[0, 1, 2, 3]])


def rig(frames):
    """Compile frames at Chebyshev-Lobatto nodes, as the paper's rigs are."""
    k = len(frames)
    nodes = (1 - np.cos(np.pi * np.arange(k) / (k - 1))) / 2
    return to_bernstein(nodes, np.asarray(frames, float))


def test_bern_mul():
    rng = np.random.default_rng(0)
    p, q = rng.normal(size=(1, 4)), rng.normal(size=(1, 6))
    ts = np.linspace(0, 1, 7)
    assert np.allclose(
        bern_mul(p, q) @ bernstein(8, ts).T,
        (p @ bernstein(3, ts).T) * (q @ bernstein(5, ts).T),
    )


def test_triangle_flip_between_frames():
    """The apex dips below the base between samples: every stored frame is fine, the rig inverts."""
    up = [[0, 0], [1, 0], [0.5, 1]]
    # quadratic rig: apex height 1 - 2.2 t (1 - t) * 2 -> negative near t = 0.5, positive at both nodes' ends
    P = np.array([up, [[0, 0], [1, 0], [0.5, -1.2]], up], float)
    s, t = certify(P, TRI)
    assert s[0] == INVERTED and 0.25 <= t[0] <= 0.75


def test_flip_between_101_samples():
    """(t - 0.505)^2 - 1e-6 < 0 only on (0.504, 0.506): 101 uniform samples miss it, the certificate does not."""
    ts = np.linspace(0, 1, 3)
    c = to_bernstein(ts, (ts - 0.505) ** 2 - 1e-6)[None]
    assert sampled_min(c, np.linspace(0, 1, 101))[0] > 0
    s, t = certify_poly(c, depth=12)
    assert s[0] == INVERTED and 0.504 < t[0] < 0.506


def test_rotating_triangle_and_tet_certified():
    R = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    tri = np.array([[0, 0], [1, 0], [0.3, 0.8]])
    nodes = (1 - np.cos(np.pi * np.arange(6) / 5)) / 2
    s, _ = certify(rig([tri @ R(np.pi * x).T for x in nodes]), TRI)
    assert s[0] == CERTIFIED
    tet = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    Rz = lambda a: np.block(
        [[R(a), np.zeros((2, 1))], [np.zeros((1, 2)), np.ones((1, 1))]]
    )
    s, _ = certify(rig([tet @ Rz(np.pi * x).T for x in nodes]), TET)
    assert s[0] == CERTIFIED


def test_tet_flip():
    """Apex pushed through the base and back: a degree-1 rig would miss it, the degree-2 rig inverts."""
    tet = lambda z: [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.2, 0.2, z]]
    s, t = certify(np.array([tet(1), tet(-1.5), tet(1)], float), TET)
    assert s[0] == INVERTED and 0 < t[0] < 1
    s, _ = certify(np.array([tet(1), tet(2)], float), TET)
    assert s[0] == CERTIFIED


def test_compiled_morph():
    """A real compiled ARAP rig: the k = 2 linear blend of a 180 degree planar bend inverts, k = 8 is certified."""
    import shapes
    from morph import Morph

    xs, ys = np.meshgrid(np.linspace(0, 4, 21), np.linspace(-0.5, 0.5, 3))
    V = np.c_[xs.ravel(), ys.ravel(), np.zeros(xs.size)]
    i = np.arange(20)[None] + 21 * np.arange(2)[:, None]
    i = i.ravel()
    F = np.r_[np.c_[i, i + 1, i + 22], np.c_[i, i + 22, i + 21]]
    m = Morph(V, shapes.bend(V, np.pi, 0, 4, 4), F, lift=True)
    for k, want in ((2, INVERTED), (8, CERTIFIED)):
        nodes = (1 - np.cos(np.pi * np.arange(k) / (k - 1))) / 2
        s, _ = certify(to_bernstein(nodes, np.array([m(t)[:, :2] for t in nodes])), F)
        assert (s == want).any() if want == INVERTED else (s == want).all(), k


if __name__ == "__main__":
    test_bern_mul()
    test_triangle_flip_between_frames()
    test_flip_between_101_samples()
    test_rotating_triangle_and_tet_certified()
    test_tet_flip()
    test_compiled_morph()
    print("ok")
