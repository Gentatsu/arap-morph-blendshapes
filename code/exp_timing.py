"""Timings vs mesh size: prefactor and per-frame cost, Schur-reduced N x N vs full (N+M) system."""

import os
import platform
import time

import numpy as np
import shapes
from metrics import write_csv
from morph import Morph

OUT = "../results/timing"
os.makedirs(OUT, exist_ok=True)


def cases():
    for s in (8, 16, 32, 64, 112):  # bars, ~16 s^2 vertices
        V, F = shapes.bar(4.0, 1.0, n_len=4 * s, n_side=s)
        yield (
            f"bar_s{s}",
            V,
            shapes.twist(shapes.bend(V, np.pi / 2, 0, 4, 4), np.pi / 2, 4),
            F,
        )
    V, F = shapes.load_obj("../data/sumner/x/horse-poses/horse-reference.pose")
    U, _ = shapes.load_obj("../data/sumner/x/horse-poses/horse-03.obj")
    for n in (0, 1, 2):
        (Vs, Us), Fs = shapes.subdivide_pair([V, U], F, n)
        yield f"horse_sub{n}", Vs, Us, Fs


def clock(f):
    t0 = time.perf_counter()
    f()
    return time.perf_counter() - t0


def timed(V, U, F, frames=10, repeats=3, **kw):
    """Best-of-`repeats` prefactor, median per-frame times (the machine is not idle)."""
    ms = [Morph(V, U, F, **kw) for _ in range(repeats)]
    m = min(ms, key=lambda m: m.t_prefactor)
    ts = np.linspace(0.05, 0.95, frames)
    local = float(np.median([clock(lambda: m.A_stack(t)) for t in ts]))
    frame = float(np.median([clock(lambda: m(t)) for t in ts]))
    nnz = m.factor.L.nnz + m.factor.U.nnz if hasattr(m.factor, "L") else ""
    return dict(
        prefactor_s=m.t_prefactor,
        assemble_s=m.t_assemble,
        factor_s=min(x.t_factor for x in ms),
        frame_s=frame,
        local_s=local,
        solve_s=frame - local,
        system_n=m.n,
        factor_nnz=nnz,
    )


rows = []
for name, V, U, F in cases():
    for variant, kw in [
        ("schur", {}),
        ("full", dict(reduce=False)),
        ("schur_sym", dict(symmetric=True)),
        ("schur_liuT", dict(translation="liu")),
    ]:
        if variant == "full" and len(V) > 70000:
            continue  # ponytail: full (N+M) SuperLU factor gets slow/large past ~70k; Schur rows cover it
        r = dict(mesh=name, N=len(V), M=len(F), variant=variant, **timed(V, U, F, **kw))
        rows.append(r)
        print(
            {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()},
            flush=True,
        )
rows.append(
    dict(
        mesh="machine",
        variant=f"{platform.platform()} {platform.processor()} numpy {np.__version__}",
    )
)
write_csv(f"{OUT}/timing.csv", rows)
