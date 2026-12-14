"""Synthetic bars: 270/360 twist, 180 bend, 200 global rotation, local limb motion."""

import numpy as np
import shapes
from baselines import Linear, alexa, liu
from metrics import diag, evaluate, write_csv
from morph import Morph

L = 4.0
V, F = shapes.bar(L, 1.0, n_len=40, n_side=4)
OUT = "../results"


def suite(U, extra_ours=None, **kw):
    m = dict(
        linear=Linear(V, U, F),
        alexa=alexa(V, U, F),
        liu=liu(V, U, F),
        ours=Morph(V, U, F, **kw),
        ours_lift=Morph(V, U, F, lift=True, **kw),
    )
    m.update(extra_ours or {})
    return m


def short(rows, keys):
    return [{k: r[k] for k in ["method"] + keys} for r in rows]


headline = []
for deg in (270, 360):
    th = np.radians(deg)
    U = shapes.twist(V, th, L)
    s = evaluate(
        suite(U),
        V,
        U,
        F,
        f"{OUT}/twist{deg}",
        ideal=lambda t: shapes.twist(V, t * th, L),
    )
    headline += [
        dict(exp=f"twist{deg}", **r)
        for r in short(s, ["dev_ideal_worst", "flipped_worst", "edge_err_worst"])
    ]

# slim bar: 4x less shear per unit twist, isolates the 2*pi singularity of the rotation-vector lift
Vs, Fs = shapes.bar(L, 0.25, n_len=40, n_side=4)
Us = shapes.twist(Vs, 2 * np.pi, L)
s = evaluate(
    dict(ours=Morph(Vs, Us, Fs), ours_lift=Morph(Vs, Us, Fs, lift=True)),
    Vs,
    Us,
    Fs,
    f"{OUT}/twist360_slim",
    ideal=lambda t: shapes.twist(Vs, t * 2 * np.pi, L),
)
headline += [
    dict(exp="twist360_slim", **r)
    for r in short(s, ["dev_ideal_worst", "flipped_worst", "edge_err_worst"])
]

U = shapes.bend(V, np.pi, 0, L, L)
s = evaluate(
    suite(U),
    V,
    U,
    F,
    f"{OUT}/bend180",
    ideal=lambda t: shapes.bend(V, t * np.pi, 0, L, L),
)
headline += [
    dict(exp="bend180", **r)
    for r in short(s, ["dev_ideal_worst", "flipped_worst", "edge_err_worst"])
]

# global rotation by 200 degrees about z through the bar's centre
c = V.mean(0)
th = np.radians(200)
U = shapes.rotate_z(V, th, c)
end0, end1 = V[:, 0] < 1e-9, V[:, 0] > L - 1e-9


def heading(P, t):
    d = P[end1].mean(0) - P[end0].mean(0)
    return dict(heading_deg=float(np.degrees(np.arctan2(d[1], d[0]))))


m = suite(
    U,
    translation="liu",
    extra_ours=dict(
        ours_lift_hint=Morph(
            V, U, F, translation="liu", lift=True, root_hint=[0, 0, th]
        )
    ),
)
s = evaluate(
    m,
    V,
    U,
    F,
    f"{OUT}/rot200",
    ideal=lambda t: shapes.rotate_z(V, t * th, c),
    extra=heading,
)
headline += [
    dict(exp="rot200", **r)
    for r in short(s, ["heading_deg_mid", "dev_ideal_worst", "edge_err_worst"])
]

# local translation: the last 25% (limb) swings 90 degrees about a knee at 0.5-0.75 L (bend radius > half width)
U = shapes.bend(V, np.pi / 2, 0.5 * L, 0.75 * L, L)
tip = int(np.argmax(V[:, 0]))
body = V[:, 0] < 0.5 * L - 1e-9
dg = diag(V)


def body_drift(P, t):
    return dict(body_drift=float(np.linalg.norm(P[body] - V[body], axis=1).max() / dg))


m = dict(
    linear=Linear(V, U, F),
    alexa_fix_tip=alexa(V, U, F, fixed=tip),
    liu=liu(V, U, F),
    ours_fix_body=Morph(V, U, F, fixed=0),
    ours_fix_tip=Morph(V, U, F, fixed=tip),
    ours_liuT=Morph(V, U, F, translation="liu"),
)
s = evaluate(
    m,
    V,
    U,
    F,
    f"{OUT}/limb",
    ideal=lambda t: shapes.bend(V, t * np.pi / 2, 0.5 * L, 0.75 * L, L),
    extra=body_drift,
)
headline += [
    dict(exp="limb", **r)
    for r in short(s, ["body_drift_worst", "dev_ideal_worst", "edge_err_worst"])
]
write_csv(f"{OUT}/synthetic_headline.csv", headline)
for r in headline:
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
