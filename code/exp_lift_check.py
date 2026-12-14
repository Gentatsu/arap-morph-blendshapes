"""How far lifting moves per-face rotations on the real pairs. Writes ../results/real/lift_check.csv."""

import numpy as np
import shapes
from metrics import write_csv
from morph import Morph

rows = []
for c, p, V, U, F in shapes.real_pairs():
    th0 = np.linalg.norm(Morph(V, U, F).terms[0][2], axis=1)
    th1 = np.linalg.norm(Morph(V, U, F, lift=True).terms[0][2], axis=1)
    rows.append(
        dict(
            model=c,
            pose=p,
            faces=len(F),
            near_pi=int((th0 > np.radians(170)).sum()),
            lifted_past_pi=int((th1 > np.pi + 1e-9).sum()),
            max_lifted_deg=float(np.degrees(th1.max())),
        )
    )
    print(rows[-1], flush=True)
write_csv("../results/real/lift_check.csv", rows)
