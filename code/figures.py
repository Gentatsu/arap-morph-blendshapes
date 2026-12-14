"""All figures: Blender (background) renders of result frames + matplotlib plots, into ../figures."""

import csv
import json
import os
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RES, FIG = "../results", "../figures"
TS = ("0.00", "0.25", "0.50", "0.75", "1.00")
# dataviz reference categorical order (blue, orange, aqua, yellow, magenta, green); validated light mode
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, GREY = "#191919", "#666666"
HEX = {  # colour follows the method in every plot and render
    "linear": GREY,
    "alexa": PAL[1],
    "liu": PAL[2],
    "ours": PAL[0],
    "ours_liuT": PAL[3],
    "ours_lift": PAL[5],
    "ours_lift_hint": PAL[5],
    "ours_fix_tip": PAL[1],
    "ours_fix_body": PAL[0],
    "rig": PAL[4],
}


def rgb(h, mix=0.25):
    """Hex -> linear RGB for Blender, mixed toward white so shading stays readable."""
    c = np.array([int(h[i : i + 2], 16) / 255 for i in (1, 3, 5)])
    return [float(x) for x in ((1 - mix) * c + mix) ** 2.2]


COLOURS = {m: rgb(h) for m, h in HEX.items()}


def setup():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["TeX Gyre Termes", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.edgecolor": GREY,
            "axes.labelcolor": INK,
            "xtick.color": GREY,
            "ytick.color": GREY,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#e6e6e6",
            "grid.linewidth": 0.5,
            "lines.linewidth": 1.5,
            "legend.frameon": False,
            "pdf.fonttype": 42,
        }
    )


def save(fig, name):
    fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(f"{FIG}/{name}.pdf")
    fig.savefig(f"{FIG}/{name}.png", dpi=200)
    plt.close(fig)


LABELS = {
    "linear": "linear",
    "alexa": "Alexa-style",
    "liu": "Liu-style",
    "ours": "ours",
    "ours_lift": "ours + lifting",
    "ours_lift_hint": "ours + lifting (root hint 200°)",
    "ours_fix_tip": "ours, tip vertex fixed",
    "ours_fix_body": "ours, body vertex fixed",
    "ours_liuT": "ours, translation term",
}
BAR_UP = [[0, 1, 0], [0, 0, 1], [1, 0, 0]]  # bar axis x -> z
RENDERS = {
    "twist360": dict(
        methods=["linear", "ours", "ours_lift"],
        rotate=BAR_UP,
        azim=-70,
        elev=15,
        res=[2000, 700],
    ),
    "twist270": dict(
        methods=["linear", "ours", "ours_lift"],
        rotate=BAR_UP,
        azim=-70,
        elev=15,
        res=[2000, 700],
    ),
    "bend180": dict(
        methods=["linear", "liu", "ours", "ours_lift"],
        rotate=BAR_UP,
        azim=-80,
        elev=15,
        res=[2400, 600],
    ),
    "rot200": dict(
        methods=["linear", "ours_lift", "ours_lift_hint"],
        azim=-90,
        elev=60,
        res=[2400, 600],
    ),
    "limb": dict(
        methods=["ours_fix_tip", "ours_fix_body", "ours_liuT", "liu"],
        rotate=BAR_UP,
        azim=-90,
        elev=10,
        res=[2400, 650],
    ),
    "real/horse03": dict(
        methods=["linear", "alexa", "liu", "ours"],
        yup=True,
        azim=0,
        elev=10,
        smooth=True,
        res=[2400, 520],
    ),
    "real/camel03": dict(
        methods=["linear", "alexa", "liu", "ours"],
        yup=True,
        azim=0,
        elev=10,
        smooth=True,
        res=[2400, 520],
    ),
}


def render(name, cfg):
    tmp = f"{FIG}/rows/{name.replace('/', '_')}"
    os.makedirs(os.path.dirname(tmp), exist_ok=True)
    spec = {k: v for k, v in cfg.items() if k != "methods"}
    spec["cols_out"] = os.path.abspath(f"{tmp}_cols.json")
    spec["rows"] = [
        dict(
            files=[os.path.abspath(f"{RES}/{name}/{m}_t{t}.obj") for t in TS],
            color=COLOURS[m],
            out=os.path.abspath(f"{tmp}_{m}.png"),
        )
        for m in cfg["methods"]
    ]
    with open(f"{tmp}.json", "w") as fh:
        json.dump(spec, fh)
    subprocess.run(
        [
            "blender",
            "-b",
            "--factory-startup",
            "--python",
            "render_blender.py",
            "--",
            os.path.abspath(f"{tmp}.json"),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    return [r["out"] for r in spec["rows"]], json.load(open(spec["cols_out"]))


def compose(name, cfg, rendered):
    pngs, cols = rendered
    imgs = [plt.imread(p) for p in pngs]
    used = np.where(np.max([im[..., 3].max(0) for im in imgs], axis=0) > 0.05)[
        0
    ]  # crop empty margins
    x0, x1 = used.min(), used.max() + 1
    cols = [(c * imgs[0].shape[1] - x0) / (x1 - x0) for c in cols]
    imgs = [im[:, x0:x1] for im in imgs]
    h, w = imgs[0].shape[:2]
    fig, axes = plt.subplots(len(imgs), 1, figsize=(10, 10 * h / w * len(imgs) + 0.3))
    for ax, img, m in zip(np.atleast_1d(axes), imgs, cfg["methods"]):
        ax.imshow(img)
        ax.set_axis_off()
        ax.set_title(LABELS[m], loc="left", fontsize=10)
    for i, t in enumerate(TS):
        np.atleast_1d(axes)[-1].text(
            cols[i],
            -0.02,
            f"t = {float(t):g}",
            ha="center",
            va="top",
            transform=np.atleast_1d(axes)[-1].transAxes,
            fontsize=9,
        )
    fig.tight_layout()
    out = f"{FIG}/{name.replace('real/', '')}"
    fig.savefig(out + ".png", dpi=200)
    fig.savefig(out + ".pdf")
    plt.close(fig)


BLUE_RAMP = [
    "#cce3fd",
    "#9dc8f7",
    "#6aabf1",
    "#338ced",
    "#2370cd",
    "#1757ac",
    "#0e3d7e",
]


def teaser(k=5):
    """Fig. 1: horse reference -> pose 3 (linear, ours, k-mesh rig) + rig error inset; 270 deg twist."""
    import shapes
    from exp_blendshape import Exact, cheb_nodes, lagrange
    from matplotlib.colors import LinearSegmentedColormap
    from metrics import diag
    from morph import Morph

    V, U, F = next(
        (V, U, F) for c, p, V, U, F in shapes.real_pairs(["horse"]) if p == 3
    )
    ex, dg, nodes = Exact(Morph(V, U, F)), diag(V), cheb_nodes(k)
    rig = lambda ts: np.einsum(
        "tk,knd->tnd", lagrange(nodes, np.atleast_1d(ts)), ex(nodes)
    )
    for t in TS:
        shapes.save_obj(f"{RES}/real/horse03/rig_t{t}.obj", rig(float(t))[0], F)
    ts = np.linspace(0, 1, 101)
    err = np.linalg.norm(rig(ts) - ex(ts), axis=2) / dg
    w = int(err.max(1).argmax())
    out = f"{RES}/teaser"
    os.makedirs(out, exist_ok=True)
    shapes.save_obj(f"{out}/rig_worst.obj", rig(ts[w])[0], F)
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    np.save(f"{out}/rig_err_rgb.npy", cmap(err[w] / err[w].max())[:, :3] ** 2.2)
    with open(f"{out}/teaser.csv", "w") as fh:
        fh.write(
            f"case,k,t_worst,max_err,mean_err\nhorse03,{k},{ts[w]},{err[w].max()},{err[w].mean()}\n"
        )

    horse = dict(
        methods=["linear", "ours", "rig"],
        yup=True,
        azim=0,
        elev=10,
        smooth=True,
        res=[2400, 520],
    )
    twist = dict(
        methods=["ours", "ours_lift"], rotate=BAR_UP, azim=-70, elev=15, res=[2400, 560]
    )
    hp, hc = render("real/horse03", horse)
    tp, tc = render("twist270", twist)
    spec = dict(
        yup=True,
        azim=0,
        elev=10,
        smooth=True,
        res=[900, 900],
        cols_out=os.path.abspath(f"{FIG}/rows/inset_cols.json"),
        rows=[
            dict(
                files=[os.path.abspath(f"{out}/rig_worst.obj")],
                vcolors=[os.path.abspath(f"{out}/rig_err_rgb.npy")],
                out=os.path.abspath(f"{FIG}/rows/inset.png"),
            )
        ],
    )
    json.dump(spec, open(f"{FIG}/rows/inset.json", "w"))
    subprocess.run(
        [
            "blender",
            "-b",
            "--factory-startup",
            "--python",
            "render_blender.py",
            "--",
            os.path.abspath(f"{FIG}/rows/inset.json"),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )

    def crop(pngs, cols):
        imgs = [plt.imread(p) for p in pngs]
        used = np.where(np.max([im[..., 3].max(0) for im in imgs], 0) > 0.05)[0]
        x0, x1 = used.min(), used.max() + 1
        rows_used = [np.where(im[..., 3].max(1) > 0.05)[0] for im in imgs]
        y0, y1 = min(r.min() for r in rows_used), max(r.max() for r in rows_used) + 1
        cols = [(c * imgs[0].shape[1] - x0) / (x1 - x0) for c in cols]
        return [im[y0:y1, x0:x1] for im in imgs], cols

    himg, hc = crop(hp, hc)
    timg, tc = crop(tp, tc)
    inset = crop([f"{FIG}/rows/inset.png"], [0.5])[0][0]
    rows = [
        (im, lab) for im, lab in zip(himg, ["linear", "exact ARAP", f"{k}-mesh rig"])
    ]
    rows += [(im, lab) for im, lab in zip(timg, ["no lifting", "lifting"])]
    W, left, main_w = 5.16, 0.13, 0.67  # inches (JCGT text width); fractions of W
    heights = [W * main_w * im.shape[0] / im.shape[1] for im, _ in rows]
    gap = 0.22
    H = sum(heights) + 2 * gap
    fig = plt.figure(figsize=(W, H))
    y = H
    axes = []
    for i, ((im, lab), h) in enumerate(zip(rows, heights)):
        if i == 3:
            y -= gap
        y -= h
        ax = fig.add_axes([left, y / H, main_w, h / H])
        ax.imshow(im)
        ax.set_axis_off()
        fig.text(
            left - 0.005, (y + h / 2) / H, lab, ha="right", va="center", fontsize=8
        )
        axes.append(ax)
    for ax, cols in ((axes[2], hc), (axes[4], tc)):
        for c, t in zip(cols, TS):
            ax.text(
                c,
                -0.04,
                f"$t={float(t):g}$",
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=7,
                color=GREY,
            )
    iw = 1 - left - main_w - 0.02  # inset width, fraction of W
    ih = iw * W * inset.shape[0] / inset.shape[1]  # inches
    x0 = left + main_w + 0.015
    ybot = H - heights[0] - heights[1] - heights[2]  # bottom of the horse block
    ax = fig.add_axes([x0, (ybot + 0.45) / H, iw, ih / H])
    ax.imshow(inset)
    ax.set_axis_off()
    e = int(np.floor(np.log10(err[w].max())))
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, err[w].max() / 10.0**e))
    cax = fig.add_axes([x0 + 0.1 * iw, (ybot + 0.25) / H, 0.8 * iw, 0.05 / H])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=5, length=2)
    cb.outline.set_visible(False)
    cb.set_label(f"rig error at $t={ts[w]:.2f}$ ($10^{{{e}}}$ diag.)", fontsize=5)
    fig.savefig(f"{FIG}/teaser.pdf")
    fig.savefig(f"{FIG}/teaser.png", dpi=200)
    plt.close(fig)


def read(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def plot_timing():
    rows = [r for r in read(f"{RES}/timing/timing.csv") if r["mesh"] != "machine"]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6))
    variants = [
        ("schur", "Schur"),
        ("full", "full"),
        ("schur_sym", "symmetric"),
        ("schur_liuT", "translation term"),
    ]
    for ax, key, title in zip(
        axes, ["prefactor_s", "frame_s"], ["prefactor", "per frame"]
    ):
        for (variant, lab), c in zip(variants, PAL):
            for kind, mk in (("bar", "o"), ("horse", "s")):
                rs = sorted(
                    [
                        r
                        for r in rows
                        if r["variant"] == variant and r["mesh"].startswith(kind)
                    ],
                    key=lambda r: int(r["N"]),
                )
                if rs:
                    ax.loglog(
                        [int(r["N"]) for r in rs],
                        [float(r[key]) for r in rs],
                        marker=mk,
                        ms=4,
                        color=c,
                        ls="-" if kind == "bar" else ":",
                        label=f"{lab} ({kind})",
                    )
        ax.set(xlabel="vertices $N$", ylabel="seconds", title=title)
    axes[1].legend(fontsize=6)
    save(fig, "timing")


def plot_over_t(path, keys, methods, out, title):
    rows = read(path)
    fig, axes = plt.subplots(1, len(keys), figsize=(2.2 * len(keys), 2.2))
    for ax, key in zip(np.atleast_1d(axes), keys):
        for m in methods:
            rs = [r for r in rows if r["method"] == m]
            ax.plot(
                [float(r["t"]) for r in rs],
                [float(r[key]) for r in rs],
                label=LABELS.get(m, m),
                color=HEX[m],
            )
        ax.set(xlabel="$t$", title=key)
    np.atleast_1d(axes)[0].legend(fontsize=6)
    fig.suptitle(title)
    save(fig, out)


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    only = sys.argv[1:]
    setup()
    plot_timing()
    plot_over_t(
        f"{RES}/real/horse03/metrics.csv",
        ["edge_err", "area_ratio", "vol_ratio", "arap"],
        ["linear", "alexa", "liu", "ours", "ours_liuT"],
        "horse03_metrics",
        "horse reference → pose 3",
    )
    plot_over_t(
        f"{RES}/twist360/metrics.csv",
        ["dev_ideal", "edge_err", "flipped"],
        ["linear", "alexa", "liu", "ours", "ours_lift"],
        "twist360_metrics",
        "bar twisted 360°",
    )
    plot_over_t(
        f"{RES}/bend180/metrics.csv",
        ["dev_ideal", "edge_err", "flipped"],
        ["linear", "alexa", "liu", "ours", "ours_lift"],
        "bend180_metrics",
        "bar bent 180°",
    )
    for name, cfg in RENDERS.items():
        if not only or name in only:
            compose(name, cfg, render(name, cfg))
            print("rendered", name, flush=True)
    if not only or "teaser" in only:
        teaser()
