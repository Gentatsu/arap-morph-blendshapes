"""Baselines: linear vertex blending, Alexa et al. 2000 style, Liu et al. 2011 style."""

from morph import Morph


class Linear:
    def __init__(self, V, U, F, **_):
        self.V, self.U = V, U

    def __call__(self, t):
        return (1 - t) * self.V + t * self.U


def alexa(V, U, F, fixed=0, **kw):
    """Alexa 2000 on Liu's surface tets: unweighted energy, one vertex on a linear path."""
    return Morph(V, U, F, weights="uniform", translation="fixed", fixed=fixed, **kw)


def liu(V, U, F, **kw):
    """Liu et al. 2011, Eq. 11: area weights, affine-map translation interpolated as t*T (origin-dependent),
    short-path rotations."""
    return Morph(V, U, F, weights="area", translation="liu2011", **kw)
