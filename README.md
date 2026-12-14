# ARAP morphs as game-engine blendshapes

Code for "Exact As-Rigid-As-Possible Morphs as Game-Engine Blendshapes" (Naval Bhandari).

Given two poses of a triangle mesh with shared connectivity, `code/morph.py` solves surface ARAP
interpolation with a constant, prefactored system matrix, with optional rotation lifting for turns past 180°
(breadth-first, `lift=True`, or the ACAP consistency step of Gao et al., `lift="acap"`).
`code/exp_blendshape.py` compiles the morph into k morph targets: exact frames at Chebyshev–Lobatto times,
rewritten as Bernstein control meshes so the weights stay in [0, 1], with an a-priori bound that picks k and a
glTF 2.0 export. `code/certify.py` uses Bernstein coefficients to check that no triangle (2D) or tetrahedron
inverts at any time in a compiled rig.

## Install

Needs [uv](https://docs.astral.sh/uv/). Blender (on `PATH` as `blender`) is used only for the glTF playback
check, the engine timing and the rendered figures.

```sh
cd code
uv sync
uv run python ../tests/test_core.py
uv run python ../tests/test_certify.py
```

## Data

The real meshes are the pose sets of Sumner and Popović, "Deformation Transfer for Triangle Meshes"
(SIGGRAPH 2004). They are not redistributed here. Download them from the original page,
<https://people.csail.mit.edu/sumner/research/deftransfer/data.html>, into `data/sumner/x/`:

```sh
mkdir -p data/sumner/x && cd data/sumner/x
for c in horse camel cat lion flamingo elephant; do
  curl -LO https://people.csail.mit.edu/sumner/research/deftransfer/data/$c-poses.zip
  unzip -q $c-poses.zip
done
```

This gives `data/sumner/x/horse-poses/horse-reference.pose`, `data/sumner/x/camel-poses/camel-01.obj` and so
on. Please acknowledge Robert Sumner and Jovan Popović (MIT) when you use the meshes.

## Reproducing the paper

Run each command from `code/`. Outputs go to `results/` and `figures/` at the repository root.

| output | command |
|---|---|
| synthetic bars: `results/synthetic_headline.csv`, `results/{bend180,twist270,rot200,limb,...}/` | `uv run python exp_synthetic.py` |
| origin dependence of Liu's translation term: `results/limb/liu_origin.csv` | `uv run python exp_liu_origin.py` |
| real pairs (Table 1): `results/real/*.csv` | `uv run python exp_real.py && uv run python exp_liu_real.py` |
| faces moved by lifting: `results/real/lift_check.csv` | `uv run python exp_lift_check.py` |
| breadth-first against ACAP lifting: `results/acap/*.csv` (run after `exp_real.py`) | `uv run python exp_acap.py` |
| tessellation: `results/tessellation/summary.csv` | `uv run python exp_tessellation.py` |
| timings: `results/timing/timing.csv` | `uv run python exp_timing.py` |
| blendshapes against keyframes and PCA, the bound, glTF export and Blender check: `results/blendshape/*.csv` (about an hour) | `uv run python exp_blendshape.py` |
| glTF playback, float32 and collocation numbers: `results/blendshape/{playback,collocation}.csv` | `uv run python exp_playback.py` |
| re-export the twist and horse rigs and replay them in Blender: `results/blendshape/blender_check.csv` | `uv run python exp_playback.py gltf` |
| the same for the Bernstein rigs of all 62 cases: `results/blendshape/blender_check_all.csv` | `uv run python exp_playback.py gltf-all` |
| engine cost: `results/engine/engine.csv` | `uv run python exp_engine.py` |
| SSDR baseline: `results/ssdr/ssdr.csv` (about 1.5 hours; add case names, e.g. `camel03`, to refit only those) | `uv run --extra ssdr python exp_ssdr.py` |
| no-inversion certificate: `results/certify/*.csv`, `figures/certify_rate.pdf` | `uv run --with tetgen python exp_certify.py` |
| figures | `uv run python figures.py` |
| every derived number quoted in the paper | `uv run python paper_numbers.py` |

`exp_playback.py`, `exp_engine.py` and `paper_numbers.py` read CSVs written by the other scripts, so run them last.

## Licence

MIT, see `LICENSE`. The meshes keep their original terms.

## Citing

If you use this code or the method in your work, please cite:

```bibtex
@article{bhandari2026arapblendshapes,
  author  = {Naval Bhandari},
  title   = {Exact As-Rigid-As-Possible Morphs as Game-Engine Blendshapes},
  journal = {Journal of Computer Graphics Techniques},
  note    = {Submitted},
  year    = {2026}
}
```

GitHub's "Cite this repository" button uses `CITATION.cff`.
