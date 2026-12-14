"""Core checks: Schur == full solve == Lagrange, symmetry, identity. Run: uv run --project code python tests/test_core.py"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import shapes
from morph import Morph

V, F = shapes.bar(n_len=16)
U = shapes.twist(shapes.bend(V, 2.0, 0, 4, 4), 1.0, 4)


def test_schur_equals_full():
    for tr in ("fixed", "liu", "liu2011"):
        a, b = (
            Morph(V, U, F, translation=tr),
            Morph(V, U, F, translation=tr, reduce=False),
        )
        for t in (0.0, 0.37, 1.0):
            assert np.abs(a(t) - b(t)).max() < 1e-9, tr
    f = Morph(V, U, F)
    assert (
        np.abs(f(0.5) - Morph(V, U, F, reduce=False).solve_lagrange(0.5)).max() < 1e-9
    )


def test_symmetric():
    for tr in ("fixed", "liu"):
        ab, ba = (
            Morph(V, U, F, symmetric=True, translation=tr),
            Morph(U, V, F, symmetric=True, translation=tr),
        )
        for t in (0.2, 0.5, 0.9):
            assert np.abs(ab(t) - ba(1 - t)).max() < 1e-9, tr


def test_identity_and_endpoints():
    for kw in (
        {},
        {"translation": "liu"},
        {"translation": "liu2011"},
        {"symmetric": True},
        {"lift": True},
        {"lift": "acap"},
    ):
        assert np.abs(Morph(V, V, F, **kw)(0.5) - V).max() < 1e-9, kw
        m = Morph(V, U, F, **kw)
        assert np.abs(m(0) - V).max() < 1e-9 and np.abs(m(1) - U).max() < 1e-9, kw


def test_acap_lifts_twist():
    Ut = shapes.twist(V, 1.5 * np.pi, 4)
    th = [
        np.linalg.norm(Morph(V, Ut, F, lift=lift).terms[0][2], axis=1).max()
        for lift in (True, "acap")
    ]
    assert np.allclose(th, 1.5 * np.pi), th


def test_real_pairs_compacts():
    """The flamingo's unreferenced vertices are dropped and the faces reindexed."""
    import os

    os.chdir(Path(__file__).resolve().parents[1] / "code")
    if not os.path.exists(f"{shapes.DATA}/{shapes.REAL['flamingo'][0]}"):
        print("skipped: no Sumner-Popovic meshes in data/ (see README)")
        return
    _, _, V, U, F = next(shapes.real_pairs(["flamingo"]))
    raw, _ = shapes.load_obj(f"{shapes.DATA}/{shapes.REAL['flamingo'][0]}")
    assert (
        len(V) == len(U) == len(np.unique(F)) == len(raw) - 513
        and F.max() == len(V) - 1
    )


if __name__ == "__main__":
    test_schur_equals_full()
    test_symmetric()
    test_identity_and_endpoints()
    test_acap_lifts_twist()
    test_real_pairs_compacts()
    print("ok")
