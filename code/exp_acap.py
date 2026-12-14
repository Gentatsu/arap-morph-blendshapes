"""Breadth-first lifting against ACAP lifting (Gao et al. 2021) on the bars and the 58 real pairs.

Writes ../results/acap/{synthetic,real}.csv; real pairs reuse 'ours' and 'ours_lift' from results/real."""

import csv
import time

import numpy as np
import shapes
from metrics import evaluate, write_csv
from morph import Morph, face_adjacency, lift_acap, lift_rotations

OUT = "../results/acap"
L = 4.0


def lift_stats(rv, F, **kw):
    adj = face_adjacency(F)
    i, j = adj.nonzero()
    out = {}
    for name, fn in (("bfs", lift_rotations), ("acap", lift_acap)):
        t0 = time.perf_counter()
        r = fn(rv, F, adj=adj, **kw)
        out[f"{name}_lift_s"] = time.perf_counter() - t0
        th = np.linalg.norm(r, axis=1)
        out[f"{name}_past_pi"] = int((th > np.pi + 1e-9).sum())
        out[f"{name}_max_deg"] = float(np.degrees(th.max()))
        # adjacent faces whose lifted rotation vectors differ by more than pi: an unwrapping jump
        out[f"{name}_jumps"] = int(
            (np.linalg.norm(r[i] - r[j], axis=1) > np.pi).sum() // 2
        )
    return out


def synthetic():
    V, F = shapes.bar(L, 1.0, n_len=40, n_side=4)
    Vs, Fs = shapes.bar(L, 0.25, n_len=40, n_side=4)
    c, th = V.mean(0), np.radians(200)
    cases = [
        ("twist270", V, F, lambda t: shapes.twist(V, t * 1.5 * np.pi, L), {}),
        ("twist360", V, F, lambda t: shapes.twist(V, t * 2 * np.pi, L), {}),
        ("twist360_slim", Vs, Fs, lambda t: shapes.twist(Vs, t * 2 * np.pi, L), {}),
        ("bend180", V, F, lambda t: shapes.bend(V, t * np.pi, 0, L, L), {}),
        (
            "rot200",
            V,
            F,
            lambda t: shapes.rotate_z(V, t * th, c),
            dict(translation="liu", root_hint=[0, 0, th]),
        ),
        (
            "limb",
            V,
            F,
            lambda t: shapes.bend(V, t * np.pi / 2, 0.5 * L, 0.75 * L, L),
            {},
        ),
    ]
    rows = []
    for name, V0, F0, ideal, kw in cases:
        U = ideal(1.0)
        ms = {
            m: Morph(V0, U, F0, lift=lift, **kw)
            for m, lift in (("bfs", True), ("acap", "acap"))
        }
        s = evaluate(ms, V0, U, F0, f"{OUT}/{name}", ideal=ideal, save_ts=())
        st = lift_stats(
            Morph(V0, U, F0, **kw).terms[0][2], F0, root_hint=kw.get("root_hint")
        )
        for r in s:
            m = r["method"]
            rows.append(
                dict(
                    case=name,
                    method=m,
                    dev_ideal_worst=r["dev_ideal_worst"],
                    flipped_worst=r["flipped_worst"],
                    edge_err_worst=r["edge_err_worst"],
                    **{
                        k[len(m) + 1 :]: v
                        for k, v in st.items()
                        if k.startswith(m + "_")
                    },
                )
            )
            print(rows[-1], flush=True)
    write_csv(f"{OUT}/synthetic.csv", rows)


def real():
    prev = {
        (r["model"], int(r["pose"]), r["method"]): r
        for r in csv.DictReader(open("../results/real/summary_all.csv"))
    }
    rows = []
    for name, p, V, U, F in shapes.real_pairs():
        m = Morph(V, U, F, lift="acap")
        s = evaluate(
            dict(ours_acap=m), V, U, F, f"{OUT}/real/{name}{p:02d}", save_ts=()
        )[0]
        st = lift_stats(Morph(V, U, F).terms[0][2], F)
        rows.append(
            dict(
                model=name,
                pose=p,
                faces=len(F),
                edge_err_ours=float(prev[(name, p, "ours")]["edge_err_mid"]),
                edge_err_bfs=float(prev[(name, p, "ours_lift")]["edge_err_mid"]),
                edge_err_acap=s["edge_err_mid"],
                **st,
            )
        )
        print(rows[-1], flush=True)
    write_csv(f"{OUT}/real.csv", rows)
    by = {}
    for r in rows:
        by.setdefault(r["model"], []).append(r)
    keys = [k for k in rows[0] if k not in ("model", "pose", "faces")]
    write_csv(
        f"{OUT}/real_by_model.csv",
        [
            dict(
                model=c,
                pairs=len(rs),
                **{k: float(np.mean([r[k] for r in rs])) for k in keys},
            )
            for c, rs in by.items()
        ]
        + [
            dict(
                model="all",
                pairs=len(rows),
                **{k: float(np.mean([r[k] for r in rows])) for k in keys},
            )
        ],
    )


if __name__ == "__main__":
    synthetic()
    real()
